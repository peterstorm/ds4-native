#pragma once
// Engram layout fixtures shared by the core and io tests: a small valid Layout, and the Engram layout
// file tools/engram-layout writes, built from parts a test can change one at a time.
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "core/engram.hpp"

namespace ds4n::engram::fixture {

/** A small valid layout: 3 distinct primes per (layer, column), multipliers odd and bounded. */
inline Layout small_layout(uint32_t vocab, uint32_t compressed) {
  std::vector<uint32_t> map(vocab);
  for (uint32_t i = 0; i < vocab; i++) map[i] = (i * 7 + 3) % compressed;
  std::vector<uint32_t> primes;
  std::vector<uint64_t> rows(2, 0), mult = {1000003, 999983, 7777777, 31, 4242425, 17, 999999937, 3};
  const uint32_t pool[] = {101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179,
                           181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269,
                           271, 277, 281, 283, 293, 307, 311, 313, 317, 331, 337, 347, 349, 353, 359, 367};
  for (int layer = 0; layer < kLayers; layer++)
    for (int c = 0; c < kCols; c++) {
      primes.push_back(pool[layer * kCols + c]);
      rows[layer] += primes.back();
    }
  return make_layout(map, compressed, 2, primes, mult, rows).value();
}

/** An Engram layout file's parts, as tools/engram-layout writes them; tests change one and write it. */
struct LayoutParts {
  std::map<std::string, std::string> meta;
  std::vector<int32_t> token_map, layer_ids{1, 14}, primes;
  std::vector<int64_t> multipliers, rows;
  std::string token_map_dtype = "I32";
};

inline LayoutParts parts_of(const Layout& l, const std::string& source = "deepseek-ai/DeepSeek-V4.1-Flash@test") {
  LayoutParts p;
  p.meta = {{"format", "ds4n-engram-layout-1"},
            {"encoding", "e4m3_e8m0_32_row264"},
            {"compressed_vocab_size", std::to_string(l.compressed_vocab)},
            {"pad_id", std::to_string(l.pad_id)},
            {"source", source}};
  for (uint32_t id : l.token_map) p.token_map.push_back(static_cast<int32_t>(id));
  for (int layer = 0; layer < kLayers; layer++) {
    for (uint32_t prime : l.primes[layer]) p.primes.push_back(static_cast<int32_t>(prime));
    for (uint64_t m : l.multipliers[layer]) p.multipliers.push_back(static_cast<int64_t>(m));
    p.rows.push_back(static_cast<int64_t>(l.rows[layer]));
  }
  return p;
}

/** The safetensors file of `p`: tensors in the tool's order, the header padded to 8 bytes. */
inline std::vector<std::byte> file_of(const LayoutParts& p) {
  std::string json = "{\"__metadata__\":{";
  bool first = true;
  for (const auto& [k, v] : p.meta) {
    json += (first ? "\"" : ",\"") + k + "\":\"" + v + "\"";
    first = false;
  }
  json += "}";
  std::vector<std::byte> data;
  const auto add = [&](const std::string& name, const std::string& dtype, const std::string& shape, const auto& values) {
    const uint64_t at = data.size(), n = values.size() * sizeof(values[0]);
    const auto* b = reinterpret_cast<const std::byte*>(values.data());
    data.insert(data.end(), b, b + n);
    json += ",\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":" + shape + ",\"data_offsets\":[" + std::to_string(at) +
            "," + std::to_string(at + n) + "]}";
  };
  add("token_map", p.token_map_dtype, "[" + std::to_string(p.token_map.size()) + "]", p.token_map);
  add("layer_ids", "I32", "[" + std::to_string(p.layer_ids.size()) + "]", p.layer_ids);
  add("primes", "I32", "[2,24]", p.primes);
  add("multipliers", "I64", "[2,4]", p.multipliers);
  add("rows", "I64", "[2]", p.rows);
  json += "}";
  while (json.size() % 8 != 0) json += ' ';
  std::vector<std::byte> out(8);
  const uint64_t n = json.size();
  std::memcpy(out.data(), &n, 8);
  const auto* j = reinterpret_cast<const std::byte*>(json.data());
  out.insert(out.end(), j, j + json.size());
  out.insert(out.end(), data.begin(), data.end());
  return out;
}

inline bool same_layout(const Layout& a, const Layout& b) {
  return a.token_map == b.token_map && a.compressed_vocab == b.compressed_vocab && a.pad_id == b.pad_id &&
         a.primes == b.primes && a.multipliers == b.multipliers && a.rows == b.rows;
}

}  // namespace ds4n::engram::fixture
