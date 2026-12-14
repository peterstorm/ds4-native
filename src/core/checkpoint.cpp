#include "core/checkpoint.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <set>

namespace ds4n::checkpoint {
namespace {

constexpr uint64_t kBlock = 32;
constexpr uint8_t kNanScale = 0xFF;

std::string shape_text(std::span<const uint64_t> shape) {
  std::string s = "[";
  for (size_t i = 0; i < shape.size(); i++) s += (i ? ", " : "") + std::to_string(shape[i]);
  return s + "]";
}

}  // namespace

Result<Config, Error> parse_config(std::string_view json) {
  using R = Result<Config, Error>;
  const auto j = nlohmann::json::parse(json, nullptr, false);
  if (j.is_discarded() || !j.is_object()) return R::err({"config.json is not a JSON object"});
  if (j.value("model_type", "") != "deepseek_v41") return R::err({"config.json: not a DeepSeek-V4.1 checkpoint (model_type)"});
  const auto eos = j.find("eos_token_id");
  if (eos == j.end() || !eos->is_number_integer() || eos->get<int64_t>() < 0 ||
      eos->get<int64_t>() > std::numeric_limits<int32_t>::max())
    return R::err({"config.json: eos_token_id is not a token id"});
  return R::ok(Config{static_cast<int32_t>(eos->get<int64_t>())});
}

Result<WeightMap, Error> parse_weight_map(std::string_view json) {
  using R = Result<WeightMap, Error>;
  const auto j = nlohmann::json::parse(json, nullptr, false);
  if (j.is_discarded() || !j.is_object() || !j.contains("weight_map") || !j["weight_map"].is_object())
    return R::err({"model.safetensors.index.json has no weight_map object"});
  WeightMap map;
  for (const auto& [name, file] : j["weight_map"].items()) {
    if (!file.is_string()) return R::err({"weight_map: " + name + " names no file"});
    const auto f = file.get<std::string>();
    if (f.empty() || f.find('/') != std::string::npos || f == "." || f == "..")
      return R::err({"weight_map: " + name + " names a file outside the checkpoint: " + f});
    map.emplace(name, f);
  }
  if (map.empty()) return R::err({"weight_map is empty"});
  return R::ok(std::move(map));
}

std::vector<std::string> shard_files(const WeightMap& map) {
  std::set<std::string> files;
  for (const auto& [_, f] : map) files.insert(f);
  return {files.begin(), files.end()};
}

Result<TensorIndex, Error> index_tensors(const WeightMap& map, std::span<const std::string> names,
                                         std::span<const safetensors::Header> headers) {
  using R = Result<TensorIndex, Error>;
  if (names.size() != headers.size()) return R::err({"one name per shard header"});
  if (names.size() > std::numeric_limits<uint32_t>::max()) return R::err({"too many shards"});
  TensorIndex index;
  for (uint32_t s = 0; s < names.size(); s++)
    for (const auto& [name, tensor] : headers[s].tensors) {
      const auto placed = map.find(name);
      if (placed == map.end()) return R::err({names[s] + " holds " + name + ", which the weight map does not name"});
      if (placed->second != names[s])
        return R::err({names[s] + " holds " + name + ", which the weight map places in " + placed->second});
      if (!index.emplace(name, Located{s, tensor}).second) return R::err({name + " is in two shards"});
    }
  return R::ok(std::move(index));
}

Result<Extent, Error> locate(const TensorIndex& index, std::string_view name, safetensors::Dtype dtype,
                             std::span<const uint64_t> shape) {
  using R = Result<Extent, Error>;
  const auto it = index.find(name);
  if (it == index.end()) return R::err({"missing tensor " + std::string(name)});
  const auto& t = it->second.tensor;
  if (t.dtype != dtype) return R::err({std::string(name) + ": unexpected dtype"});
  if (!std::equal(t.shape.begin(), t.shape.end(), shape.begin(), shape.end()))
    return R::err({std::string(name) + ": shape " + shape_text(t.shape) + ", expected " + shape_text(shape)});
  return R::ok(Extent{it->second.shard, t.offset, t.bytes});
}

Result<std::vector<std::byte>, Error> mxfp4_blocks(std::span<const std::byte> codes, std::span<const std::byte> scales,
                                                   uint64_t rows, uint64_t k) {
  using R = Result<std::vector<std::byte>, Error>;
  if (k == 0 || k % kBlock != 0) return R::err({"MXFP4: k is not a positive multiple of 32"});
  const uint64_t blocks = rows * (k / kBlock);
  if (codes.size() != rows * k / 2 || scales.size() != blocks) return R::err({"MXFP4: codes or scales of the wrong size"});
  std::vector<std::byte> out(blocks * kGgmlBlockBytes);
  for (uint64_t b = 0; b < blocks; b++) {
    const auto scale = static_cast<uint8_t>(scales[b]);
    if (scale == kNanScale) return R::err({"MXFP4: NaN scale in block " + std::to_string(b)});
    // Released: byte j holds values 2j (low nibble) and 2j + 1 (high).
    uint8_t v[kBlock];
    for (uint64_t j = 0; j < kBlock / 2; j++) {
      const auto c = static_cast<uint8_t>(codes[b * (kBlock / 2) + j]);
      v[2 * j] = c & 0x0F;
      v[2 * j + 1] = c >> 4;
    }
    // GGML: the scale, then byte i holds values i (low nibble) and i + 16 (high).
    std::byte* block = out.data() + b * kGgmlBlockBytes;
    block[0] = std::byte{scale};
    for (uint64_t i = 0; i < kBlock / 2; i++) block[1 + i] = std::byte(static_cast<uint8_t>(v[i] | (v[i + 16] << 4)));
  }
  return R::ok(std::move(out));
}

Result<std::vector<std::byte>, Error> engram_rows(std::span<const std::byte> weights, std::span<const std::byte> scales) {
  using R = Result<std::vector<std::byte>, Error>;
  constexpr uint64_t kValues = 256, kScales = kValues / kBlock;
  const uint64_t rows = scales.size() / kScales;
  if (scales.size() % kScales != 0 || weights.size() != rows * kValues) return R::err({"Engram rows: weights and scales disagree on the rows"});
  std::vector<std::byte> out(rows * kEngramRowBytes);
  for (uint64_t r = 0; r < rows; r++) {
    const auto w = weights.subspan(r * kValues, kValues);
    const auto s = scales.subspan(r * kScales, kScales);
    if (std::any_of(w.begin(), w.end(), [](std::byte b) { return (static_cast<uint8_t>(b) & 0x7F) == 0x7F; }) ||
        std::any_of(s.begin(), s.end(), [](std::byte b) { return static_cast<uint8_t>(b) == kNanScale; }))
      return R::err({"Engram rows: NaN in row " + std::to_string(r)});
    std::memcpy(out.data() + r * kEngramRowBytes, w.data(), kValues);
    std::memcpy(out.data() + r * kEngramRowBytes + kValues, s.data(), kScales);
  }
  return R::ok(std::move(out));
}

Result<EngramTable, Error> engram_table(const TensorIndex& index, int table) {
  using R = Result<EngramTable, Error>;
  if (table < 0 || table >= static_cast<int>(kEngramLayers.size())) return R::err({"no Engram table " + std::to_string(table)});
  const std::string base = "layers." + std::to_string(kEngramLayers[static_cast<size_t>(table)]) + ".engram.embed.";
  const auto weights = index.find(base + "weight");
  if (weights == index.end()) return R::err({"missing tensor " + base + "weight"});
  const auto& shape = weights->second.tensor.shape;
  if (shape.size() != 2 || shape[1] != 256 || shape[0] == 0) return R::err({base + "weight: not rows of 256 values"});
  const uint64_t rows = shape[0];
  const uint64_t w_shape[2] = {rows, 256}, s_shape[2] = {rows, 8};
  auto w = locate(index, base + "weight", safetensors::Dtype::F8_E4M3, w_shape);
  if (!w) return R::err(w.error());
  auto s = locate(index, base + "scale", safetensors::Dtype::F8_E8M0, s_shape);
  if (!s) return R::err(s.error());
  return R::ok(EngramTable{w.value(), s.value(), rows});
}

}  // namespace ds4n::checkpoint
