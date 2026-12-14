#include <doctest/doctest.h>

#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "core/mx_reference.hpp"
#include "core/mx_tiles.hpp"
#include "core/store_layout.hpp"

using namespace ds4n::store;

namespace {

// Each source byte is a hash of (matrix, row, byte-in-row), so a misplaced row
// or block compares unequal (a linear pattern would repeat every 256 rows).
std::byte mix(uint32_t matrix, uint64_t r, uint64_t c) {
  uint32_t x = matrix * 0x9E3779B1u ^ static_cast<uint32_t>(r) * 0x85EBCA77u ^ static_cast<uint32_t>(c) * 0xC2B2AE3Du;
  x ^= x >> 15;
  x *= 0x2C1B3C6Du;
  x ^= x >> 12;
  return std::byte(static_cast<uint8_t>(x));
}

std::vector<std::byte> pattern(uint32_t matrix, uint64_t rows, uint64_t row_bytes) {
  std::vector<std::byte> m(rows * row_bytes);
  for (uint64_t r = 0; r < rows; r++)
    for (uint64_t c = 0; c < row_bytes; c++) m[r * row_bytes + c] = mix(matrix, r, c);
  return m;
}

using ds4n::safetensors::Dtype;

/**
 * Layer 3 Expert 10's released matrices, as a Checkpoint index places them: w1 (gate) in shard 0, w3
 * (up) in shard 1, w2 (down) in shard 2, each its codes then its scales. `gate_codes` and
 * `gate_codes_dtype` stand in for the gate's codes tensor, to refuse.
 */
ds4n::checkpoint::TensorIndex index_with(Dtype gate_codes_dtype, std::vector<uint64_t> gate_codes) {
  ds4n::checkpoint::TensorIndex idx;
  const auto put = [&](const std::string& name, uint32_t shard, Dtype d, std::vector<uint64_t> shape, uint64_t offset) {
    uint64_t n = ds4n::safetensors::dtype_bytes(d);
    for (uint64_t s : shape) n *= s;
    idx.emplace("layers.3.ffn.experts.10." + name, ds4n::checkpoint::Located{shard, {d, std::move(shape), offset, n}});
  };
  put("w1.weight", 0, gate_codes_dtype, std::move(gate_codes), 4096);
  put("w1.scale", 0, Dtype::F8_E8M0, {2304, 160}, 4096 + 2304 * 2560);
  put("w3.weight", 1, Dtype::I8, {2304, 2560}, 8192);
  put("w3.scale", 1, Dtype::F8_E8M0, {2304, 160}, 8192 + 2304 * 2560);
  put("w2.weight", 2, Dtype::I8, {5120, 1152}, 16384);
  put("w2.scale", 2, Dtype::F8_E8M0, {5120, 72}, 16384 + 5120 * 1152);
  return idx;
}

}  // namespace

TEST_CASE("constants match the released DS4.1 expert format") {
  CHECK(kMatrixBytes == 6266880);
  CHECK(kHalfPayloadBytes == 9400320);
  CHECK(kHalfStride == 9437184);
  CHECK(kRecordStride == 18874368);
  CHECK(kStoreBytes == (1ull << 20) + 15360ull * 18874368);
}

TEST_CASE("record and Half offsets are 1 MiB aligned and never overlap") {
  uint64_t prev_end = kHeaderBytes;
  for (uint32_t layer = 0; layer < kLayers; layer += 13)
    for (uint32_t e = 0; e < kExperts; e += 97) {
      const ExpertId id{layer, e};
      CHECK(record_offset(id) % kAlign == 0);
      CHECK(half_offset(id, 1) == record_offset(id) + kHalfStride);
      CHECK(half_offset(id, 1) % kAlign == 0);
      CHECK(record_offset(id) >= prev_end);
      prev_end = record_offset(id) + kRecordStride;
    }
  CHECK(record_offset({39, 383}) + kRecordStride == kStoreBytes);
}

namespace {
/** Part `p` (0 gate, 1 up, 2 down) of Half `h`, untiled back to GGML rows. */
std::vector<std::byte> untiled_part(const std::vector<std::byte>& rec, uint32_t h, int p) {
  const auto part = std::span(rec).subspan(h * kHalfStride + p * kHalfPartBytes, kHalfPartBytes);
  return p < 2 ? ds4n::mx::untile_matrix(part, kHalfRows, kGateBlocks).value()
               : ds4n::mx::untile_matrix(part, kHidden, kHalfDownBlocks).value();
}
}  // namespace

TEST_CASE("build_record: each Half untiles to its gate/up rows and its down K slice") {
  const auto gate = pattern(1, kIntermediate, kGateRowBytes);
  const auto up = pattern(2, kIntermediate, kGateRowBytes);
  const auto down = pattern(3, kHidden, kDownRowBytes);
  auto r = build_record(gate, up, down);
  REQUIRE(r.is_ok());
  const auto& rec = r.value();
  REQUIRE(rec.size() == kRecordStride);
  for (uint32_t h = 0; h < kHalves; h++) {
    const auto g = untiled_part(rec, h, 0), u = untiled_part(rec, h, 1), d = untiled_part(rec, h, 2);
    CHECK(std::memcmp(g.data(), gate.data() + h * kHalfPartBytes, kHalfPartBytes) == 0);
    CHECK(std::memcmp(u.data(), up.data() + h * kHalfPartBytes, kHalfPartBytes) == 0);
    for (uint64_t row = 0; row < kHidden; row++)
      REQUIRE(std::memcmp(d.data() + row * kHalfDownRowBytes,
                          down.data() + row * kDownRowBytes + h * kHalfDownRowBytes, kHalfDownRowBytes) == 0);
    const std::byte* half = rec.data() + h * kHalfStride;
    for (uint64_t pad = kHalfPayloadBytes; pad < kHalfStride; pad += 4096) CHECK(half[pad] == std::byte{0});
  }
}

TEST_CASE("build_record rejects wrongly sized sources") {
  std::vector<std::byte> small(100), ok(kMatrixBytes);
  CHECK_FALSE(build_record(small, ok, ok).is_ok());
  CHECK_FALSE(build_record(ok, ok, small).is_ok());
}

TEST_CASE("expert_source finds each released matrix of an Expert and validates the tensors") {
  auto idx = index_with(Dtype::I8, {2304, 2560});
  auto src = expert_source(idx, {3, 10});
  REQUIRE(src.is_ok());
  const auto& s = src.value();
  CHECK(s.gate.codes.shard == 0);
  CHECK(s.gate.codes.offset == 4096);
  CHECK(s.gate.codes.bytes == 2304 * 2560);
  CHECK(s.gate.scales.bytes == 2304 * 160);
  CHECK(s.up.codes.shard == 1);
  CHECK(s.down.codes.shard == 2);
  CHECK(s.down.scales.offset == 16384 + 5120 * 1152);
  // Codes and scales of a matrix are its kMatrixBytes, as GGML blocks hold them.
  for (const auto& m : {s.gate, s.up, s.down}) CHECK(m.codes.bytes + m.scales.bytes == kMatrixBytes);
  CHECK_FALSE(expert_source(idx, {3, 11}).is_ok());              // Expert not in the index
  CHECK_FALSE(expert_source(idx, {4, 10}).is_ok());              // layer not in the index
  CHECK_FALSE(expert_source(idx, {3, 384}).is_ok());             // Expert out of range
  CHECK_FALSE(expert_source(idx, {40, 10}).is_ok());             // layer out of range
  CHECK_FALSE(expert_source(index_with(Dtype::U8, {2304, 2560}), {3, 10}).is_ok());  // codes not I8
  CHECK_FALSE(expert_source(index_with(Dtype::I8, {2560, 2304}), {3, 10}).is_ok());  // transposed
}

TEST_CASE("released_record: the record's GGML blocks decode to the released values and scales") {
  std::mt19937 rng(7);
  const auto random = [&](uint64_t n, bool scales) {
    std::vector<std::byte> v(n);
    for (auto& b : v) {
      auto x = static_cast<uint8_t>(rng());
      if (scales && x == 0xFF) x = 0x7F;  // a NaN scale is refused, not stored
      b = std::byte{x};
    }
    return v;
  };
  const auto gc = random(kIntermediate * kHidden / 2, false), gs = random(kIntermediate * kHidden / 32, true);
  const auto uc = random(kIntermediate * kHidden / 2, false), us = random(kIntermediate * kHidden / 32, true);
  const auto dc = random(kHidden * kIntermediate / 2, false), ds = random(kHidden * kIntermediate / 32, true);
  const auto rec = released_record({gc, gs, uc, us, dc, ds});
  REQUIRE(rec.is_ok());
  REQUIRE(rec.value().size() == kRecordStride);
  // Half h's parts as GGML rows: a gate row of Half h is released row h * kHalfRows + r; a down row
  // holds the released row's blocks [h * kHalfDownBlocks, +kHalfDownBlocks).
  for (uint32_t h = 0; h < kHalves; h++)
    for (int p = 0; p < 3; p++) {
      const auto part = untiled_part(rec.value(), h, p);
      const auto& codes = p == 0 ? gc : p == 1 ? uc : dc;
      const auto& scales = p == 0 ? gs : p == 1 ? us : ds;
      const uint64_t row_blocks = p < 2 ? kGateBlocks : kHalfDownBlocks, released_blocks = p < 2 ? kGateBlocks : 2 * kHalfDownBlocks;
      const uint64_t rows = p < 2 ? kHalfRows : kHidden;
      for (uint64_t r = 0; r < rows; r += 97)
        for (uint64_t b = 0; b < row_blocks; b += 13) {
          const uint64_t rr = p < 2 ? h * kHalfRows + r : r, rb = p < 2 ? b : h * kHalfDownBlocks + b;
          const uint64_t block = rr * released_blocks + rb;
          const std::span<const std::byte, 17> g(part.data() + (r * row_blocks + b) * 17, 17);
          REQUIRE(g[0] == scales[block]);
          for (uint64_t i = 0; i < 32; i++) {
            const auto c = static_cast<uint8_t>(codes[block * 16 + i / 2]);
            const float released = ds4n::mx::e2m1_value(i % 2 == 0 ? (c & 0x0F) : (c >> 4));
            REQUIRE(ds4n::mx::ggml_block_element(g, i) == released);
            REQUIRE(std::signbit(ds4n::mx::ggml_block_element(g, i)) == std::signbit(released));
          }
        }
    }
}

TEST_CASE("released_record refuses a NaN scale or a matrix of the wrong size, naming the matrix") {
  std::vector<std::byte> codes(kIntermediate * kHidden / 2), scales(kIntermediate * kHidden / 32, std::byte{0x7F});
  CHECK(released_record({codes, scales, codes, scales, codes, scales}).is_ok());
  auto nan = scales;
  nan[5] = std::byte{0xFF};
  const auto r = released_record({codes, scales, codes, scales, codes, nan});
  REQUIRE_FALSE(r.is_ok());
  CHECK(r.error().what.starts_with("down: "));
  CHECK_FALSE(released_record({std::span(codes).first(100), scales, codes, scales, codes, scales}).is_ok());
}

TEST_CASE("store header round-trips and refuses other layouts") {
  const auto bytes = encode_header(current_header("1bae0e1088993b9b82de08f59de5be5a34e42170"));
  CHECK(bytes.size() == kHeaderBytes);
  auto h = decode_header(bytes);
  REQUIRE(h.is_ok());
  CHECK(h.value().source_revision == "1bae0e1088993b9b82de08f59de5be5a34e42170");
  auto other = current_header("x");
  other.half_stride += 4096;
  CHECK_FALSE(decode_header(encode_header(other)).is_ok());
  auto foreign = bytes;
  foreign[0] = std::byte{'G'};
  CHECK_FALSE(decode_header(foreign).is_ok());
}
