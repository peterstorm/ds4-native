#include <doctest/doctest.h>

#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "core/checkpoint.hpp"
#include "core/mx_reference.hpp"

using namespace ds4n;
using namespace ds4n::checkpoint;

namespace {

/** Random bytes, none of them `nan` (a NaN code is a refusal, not a value). */
std::vector<std::byte> random_bytes(std::mt19937& rng, size_t n, auto is_nan) {
  std::vector<std::byte> out(n);
  for (auto& b : out) {
    uint8_t v;
    do v = static_cast<uint8_t>(rng());
    while (is_nan(v));
    b = std::byte{v};
  }
  return out;
}
const auto kNoNan = [](uint8_t) { return false; };
const auto kE8m0Nan = [](uint8_t v) { return v == 0xFF; };
const auto kE4m3Nan = [](uint8_t v) { return (v & 0x7F) == 0x7F; };

safetensors::Tensor tensor(safetensors::Dtype d, std::vector<uint64_t> shape, uint64_t offset) {
  uint64_t n = safetensors::dtype_bytes(d);
  for (uint64_t s : shape) n *= s;
  return {d, std::move(shape), offset, n};
}

/** A one-shard index of `tensors` (shard 0, file "a.safetensors"). */
TensorIndex one_shard(std::map<std::string, safetensors::Tensor> tensors) {
  WeightMap map;
  for (const auto& [name, _] : tensors) map.emplace(name, "a.safetensors");
  const std::vector<std::string> names{"a.safetensors"};
  const std::vector<safetensors::Header> headers{{std::move(tensors), {}, 0}};
  return index_tensors(map, names, headers).value();
}

}  // namespace

TEST_CASE("parse_config takes a DeepSeek-V4.1 config's end-of-sequence token and refuses anything else") {
  const auto ok = parse_config(R"({"model_type":"deepseek_v41","eos_token_id":1,"bos_token_id":0})");
  REQUIRE(ok.is_ok());
  CHECK(ok.value().eos_token_id == 1);
  CHECK_FALSE(parse_config(R"({"model_type":"glm_moe_dsa","eos_token_id":1})").is_ok());
  CHECK_FALSE(parse_config(R"({"model_type":"deepseek_v41"})").is_ok());
  CHECK_FALSE(parse_config(R"({"model_type":"deepseek_v41","eos_token_id":-1})").is_ok());
  CHECK_FALSE(parse_config(R"({"model_type":"deepseek_v41","eos_token_id":[1,2]})").is_ok());
  CHECK_FALSE(parse_config(R"({"model_type":"deepseek_v41","eos_token_id":4294967296})").is_ok());
  CHECK_FALSE(parse_config("{not json").is_ok());
  CHECK_FALSE(parse_config("[]").is_ok());
}

TEST_CASE("parse_weight_map reads the index's weight_map; shard_files lists each file once, sorted") {
  const auto m = parse_weight_map(
      R"({"metadata":{"total_size":1},"weight_map":{"b":"model-00002-of-00002.safetensors","a":"model-00001-of-00002.safetensors",)"
      R"("c":"model-00001-of-00002.safetensors"}})");
  REQUIRE(m.is_ok());
  CHECK(m.value().at("a") == "model-00001-of-00002.safetensors");
  CHECK(shard_files(m.value()) == std::vector<std::string>{"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"});
  CHECK_FALSE(parse_weight_map(R"({"metadata":{}})").is_ok());
  CHECK_FALSE(parse_weight_map(R"({"weight_map":{}})").is_ok());
  CHECK_FALSE(parse_weight_map(R"({"weight_map":{"a":3}})").is_ok());
  CHECK_FALSE(parse_weight_map(R"({"weight_map":{"a":"../elsewhere.safetensors"}})").is_ok());
  CHECK_FALSE(parse_weight_map(R"({"weight_map":{"a":"sub/dir.safetensors"}})").is_ok());
  CHECK_FALSE(parse_weight_map(R"({"weight_map":{"a":".."}})").is_ok());
}

TEST_CASE("index_tensors places each tensor in its shard, leaves out shards not opened, refuses disagreement") {
  using D = safetensors::Dtype;
  const WeightMap map{{"x", "a.safetensors"}, {"y", "b.safetensors"}, {"z", "c.safetensors"}};
  const std::vector<std::string> names{"a.safetensors", "b.safetensors"};  // c not opened
  const std::vector<safetensors::Header> headers{{{{"x", tensor(D::I8, {4}, 100)}}, {}, 0},
                                                 {{{"y", tensor(D::F32, {2}, 200)}}, {}, 0}};
  const auto idx = index_tensors(map, names, headers);
  REQUIRE(idx.is_ok());
  CHECK(idx.value().size() == 2);
  CHECK(idx.value().at("y").shard == 1);
  CHECK(idx.value().at("y").tensor.offset == 200);
  CHECK_FALSE(idx.value().contains("z"));

  // A shard holding a tensor the map does not name, or places elsewhere.
  const std::vector<safetensors::Header> stray{{{{"x", tensor(D::I8, {4}, 100)}, {"w", tensor(D::I8, {1}, 104)}}, {}, 0},
                                               {{{"y", tensor(D::F32, {2}, 200)}}, {}, 0}};
  CHECK_FALSE(index_tensors(map, names, stray).is_ok());
  const std::vector<safetensors::Header> swapped{{{{"y", tensor(D::F32, {2}, 200)}}, {}, 0},
                                                 {{{"x", tensor(D::I8, {4}, 100)}}, {}, 0}};
  CHECK_FALSE(index_tensors(map, names, swapped).is_ok());
  CHECK_FALSE(index_tensors(map, names, std::span(headers).first(1)).is_ok());  // a name without its header
}

TEST_CASE("locate returns a tensor's extent only at its dtype and shape") {
  using D = safetensors::Dtype;
  const auto idx = one_shard({{"w", tensor(D::I8, {3, 8}, 4096)}});
  const uint64_t shape[2] = {3, 8}, transposed[2] = {8, 3}, flat[1] = {24};
  const auto e = locate(idx, "w", D::I8, shape);
  REQUIRE(e.is_ok());
  CHECK(e.value().shard == 0);
  CHECK(e.value().offset == 4096);
  CHECK(e.value().bytes == 24);
  CHECK_FALSE(locate(idx, "w", D::U8, shape).is_ok());
  CHECK_FALSE(locate(idx, "w", D::I8, transposed).is_ok());
  CHECK_FALSE(locate(idx, "w", D::I8, flat).is_ok());
  CHECK_FALSE(locate(idx, "v", D::I8, shape).is_ok());
}

TEST_CASE("mxfp4_blocks: a released block's nibble order becomes GGML's, its scale first") {
  // Value i of the block is i % 16: released byte j holds values 2j (low) and 2j + 1 (high).
  std::vector<std::byte> codes(16), scales{std::byte{0x7A}};
  for (int j = 0; j < 16; j++) codes[j] = std::byte(static_cast<uint8_t>(((2 * j) % 16) | (((2 * j + 1) % 16) << 4)));
  const auto b = mxfp4_blocks(codes, scales, 1, 32);
  REQUIRE(b.is_ok());
  REQUIRE(b.value().size() == kGgmlBlockBytes);
  CHECK(b.value()[0] == std::byte{0x7A});
  // GGML byte 1 + i holds values i (low) and i + 16 (high): both i % 16 here.
  for (int i = 0; i < 16; i++) CHECK(b.value()[1 + i] == std::byte(static_cast<uint8_t>(i | (i << 4))));
}

TEST_CASE("property: a repacked matrix decodes, block by block, to the released values and scales") {
  std::mt19937 rng(41);
  for (int trial = 0; trial < 50; trial++) {
    const uint64_t rows = 1 + rng() % 5, k = 32 * (1 + rng() % 6), blocks = rows * k / 32;
    const auto codes = random_bytes(rng, rows * k / 2, kNoNan);
    const auto scales = random_bytes(rng, blocks, kE8m0Nan);
    const auto out = mxfp4_blocks(codes, scales, rows, k);
    REQUIRE(out.is_ok());
    REQUIRE(out.value().size() == blocks * kGgmlBlockBytes);
    for (uint64_t b = 0; b < blocks; b++) {
      const std::span<const std::byte, kGgmlBlockBytes> block(out.value().data() + b * kGgmlBlockBytes, kGgmlBlockBytes);
      REQUIRE(block[0] == scales[b]);
      for (uint64_t i = 0; i < 32; i++) {
        const auto c = static_cast<uint8_t>(codes[b * 16 + i / 2]);
        const float released = mx::e2m1_value(i % 2 == 0 ? (c & 0x0F) : (c >> 4));
        const float ggml = mx::ggml_block_element(block, i);
        REQUIRE(ggml == released);
        REQUIRE(std::signbit(ggml) == std::signbit(released));  // -0 is a code of its own
      }
    }
  }
}

TEST_CASE("mxfp4_blocks refuses a NaN scale and sizes that are not the matrix's") {
  std::vector<std::byte> codes(32), scales(2);
  CHECK(mxfp4_blocks(codes, scales, 2, 32).is_ok());
  scales[1] = std::byte{0xFF};
  const auto nan = mxfp4_blocks(codes, scales, 2, 32);
  REQUIRE_FALSE(nan.is_ok());
  CHECK(nan.error().what.find("NaN scale in block 1") != std::string::npos);
  scales[1] = std::byte{0x7F};
  CHECK_FALSE(mxfp4_blocks(codes, scales, 1, 32).is_ok());   // codes and scales of two rows
  CHECK_FALSE(mxfp4_blocks(codes, scales, 2, 64).is_ok());   // k says twice the codes
  CHECK_FALSE(mxfp4_blocks(codes, scales, 4, 16).is_ok());   // k not a multiple of 32
  CHECK_FALSE(mxfp4_blocks({}, {}, 0, 0).is_ok());
}

TEST_CASE("engram_rows: row r is its 256 weights, then its 8 scales") {
  std::mt19937 rng(43);
  const uint64_t rows = 7;
  const auto w = random_bytes(rng, rows * 256, kE4m3Nan);
  const auto s = random_bytes(rng, rows * 8, kE8m0Nan);
  const auto out = engram_rows(w, s);
  REQUIRE(out.is_ok());
  REQUIRE(out.value().size() == rows * kEngramRowBytes);
  for (uint64_t r = 0; r < rows; r++) {
    const auto* row = out.value().data() + r * kEngramRowBytes;
    CHECK(std::equal(row, row + 256, w.begin() + static_cast<ptrdiff_t>(r * 256)));
    CHECK(std::equal(row + 256, row + 264, s.begin() + static_cast<ptrdiff_t>(r * 8)));
  }
}

TEST_CASE("engram_rows refuses NaN weights or scales, and weights and scales of different rows") {
  std::vector<std::byte> w(2 * 256, std::byte{0x38}), s(2 * 8, std::byte{0x7F});
  CHECK(engram_rows(w, s).is_ok());
  for (uint8_t nan : {uint8_t{0x7F}, uint8_t{0xFF}}) {
    auto bad = w;
    bad[300] = std::byte{nan};
    const auto r = engram_rows(bad, s);
    REQUIRE_FALSE(r.is_ok());
    CHECK(r.error().what.find("row 1") != std::string::npos);
  }
  auto bad_scale = s;
  bad_scale[0] = std::byte{0xFF};
  CHECK_FALSE(engram_rows(w, bad_scale).is_ok());
  CHECK_FALSE(engram_rows(std::span(w).first(256), s).is_ok());
  CHECK_FALSE(engram_rows(w, std::span(s).first(15)).is_ok());
}

TEST_CASE("engram_table finds layer 1's and layer 14's tables, their dtypes and one row count") {
  using D = safetensors::Dtype;
  const auto idx = one_shard({{"layers.1.engram.embed.weight", tensor(D::F8_E4M3, {10, 256}, 0)},
                              {"layers.1.engram.embed.scale", tensor(D::F8_E8M0, {10, 8}, 2560)},
                              {"layers.14.engram.embed.weight", tensor(D::F8_E4M3, {12, 256}, 4096)},
                              {"layers.14.engram.embed.scale", tensor(D::F8_E8M0, {11, 8}, 8192)}});
  const auto t0 = engram_table(idx, 0);
  REQUIRE(t0.is_ok());
  CHECK(t0.value().rows == 10);
  CHECK(t0.value().weights.offset == 0);
  CHECK(t0.value().scales.offset == 2560);
  CHECK(t0.value().scales.bytes == 80);
  CHECK_FALSE(engram_table(idx, 1).is_ok());  // 12 rows of weights, 11 of scales
  CHECK_FALSE(engram_table(idx, 2).is_ok());
  CHECK_FALSE(engram_table(idx, -1).is_ok());

  const auto wrong_dtype = one_shard({{"layers.1.engram.embed.weight", tensor(D::U8, {10, 256}, 0)},
                                      {"layers.1.engram.embed.scale", tensor(D::F8_E8M0, {10, 8}, 2560)}});
  CHECK_FALSE(engram_table(wrong_dtype, 0).is_ok());
  const auto no_scale = one_shard({{"layers.1.engram.embed.weight", tensor(D::F8_E4M3, {10, 256}, 0)}});
  CHECK_FALSE(engram_table(no_scale, 0).is_ok());
}
