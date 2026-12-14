#include <doctest/doctest.h>

#include <cstring>
#include <map>
#include <string>
#include <random>
#include <vector>

#include "core/engram.hpp"
#include "core/mx_reference.hpp"
#include "../engram_layout_fixture.hpp"

using namespace ds4n::engram;
using namespace ds4n::engram::fixture;

namespace {

/**
 * The reference's vectorized formulation, independently: for every position,
 * gather the 4 ids at shifts 0..3 from the whole cached sequence, block at the
 * start or a dead id (cumulatively), then hash. Returns rows [pos][layer][col].
 */
std::vector<std::array<std::array<uint32_t, kCols>, kLayers>> reference_hashes(const Layout& l,
                                                                              const std::vector<uint32_t>& tokens,
                                                                              const std::vector<bool>& alive) {
  std::vector<int64_t> cache(tokens.size());
  // int64 on both arms: a uint32/int32 ternary would turn kDead into 4294967295.
  for (size_t p = 0; p < tokens.size(); p++) cache[p] = alive[p] ? int64_t{l.token_map[tokens[p]]} : int64_t{kDead};
  std::vector<std::array<std::array<uint32_t, kCols>, kLayers>> out(tokens.size());
  for (size_t p = 0; p < tokens.size(); p++) {
    uint64_t ids[kNgram];
    bool blocked = false;
    for (int shift = 0; shift < kNgram; shift++) {
      const int64_t src = cache[p >= size_t(shift) ? p - shift : 0];
      blocked = blocked || p < size_t(shift) || src == kDead;
      ids[shift] = blocked ? l.pad_id : static_cast<uint64_t>(src);
    }
    for (int layer = 0; layer < kLayers; layer++) {
      uint64_t rolling = ids[0] * l.multipliers[layer][0], offset = 0;
      for (int i = 1; i < kNgram; i++) {
        rolling ^= ids[i] * l.multipliers[layer][i];
        for (int head = 0; head < kHeads; head++) {
          const int col = (i - 1) * kHeads + head;
          out[p][layer][col] = static_cast<uint32_t>(rolling % l.primes[layer][col] + offset);
          offset += l.primes[layer][col];
        }
      }
    }
  }
  return out;
}

}  // namespace

TEST_CASE("property: a layout written as a layout file parses back to the same layout") {
  for (uint32_t vocab : {1u, 17u, 1000u})
    for (uint32_t compressed : {3u, 11u, 997u}) {
      const Layout l = small_layout(vocab, compressed);
      const auto parsed = parse_layout_file(file_of(parts_of(l)));
      REQUIRE_MESSAGE(parsed.is_ok(), (parsed.is_ok() ? "" : parsed.error().what));
      CHECK(same_layout(parsed.value().layout, l));
      CHECK(parsed.value().source == "deepseek-ai/DeepSeek-V4.1-Flash@test");
    }
}

TEST_CASE("parse_layout_file refuses another format, a layout make_layout refuses, and broken files") {
  const LayoutParts good = parts_of(small_layout(100, 37));
  REQUIRE(parse_layout_file(file_of(good)).is_ok());
  const auto refused = [&](auto change) {
    LayoutParts p = good;
    change(p);
    return !parse_layout_file(file_of(p)).is_ok();
  };
  CHECK(refused([](LayoutParts& p) { p.meta["format"] = "ds4n-engram-layout-2"; }));
  CHECK(refused([](LayoutParts& p) { p.meta["encoding"] = "q8_row272"; }));
  CHECK(refused([](LayoutParts& p) { p.meta.erase("pad_id"); }));
  CHECK(refused([](LayoutParts& p) { p.meta.erase("source"); }));
  CHECK(refused([](LayoutParts& p) { p.meta["source"] = "8108c1f"; }));  // a revision without its repository
  CHECK(refused([](LayoutParts& p) { p.meta["compressed_vocab_size"] = "37x"; }));
  CHECK(refused([](LayoutParts& p) { p.meta["pad_id"] = "-1"; }));
  CHECK(refused([](LayoutParts& p) { p.layer_ids = {1, 13}; }));
  CHECK(refused([](LayoutParts& p) { p.layer_ids = {1, 14, 27}; }));
  CHECK(refused([](LayoutParts& p) { p.token_map[5] = -1; }));
  CHECK(refused([](LayoutParts& p) { p.token_map[5] = 37; }));       // past the compressed vocabulary
  CHECK(refused([](LayoutParts& p) { p.token_map_dtype = "U8"; }));  // not I32
  CHECK(refused([](LayoutParts& p) { p.primes[0] = -101; }));
  CHECK(refused([](LayoutParts& p) { p.multipliers[2] = -p.multipliers[2]; }));
  CHECK(refused([](LayoutParts& p) { p.multipliers[2] += 1; }));     // even
  CHECK(refused([](LayoutParts& p) { p.rows[1] += 1; }));            // the primes do not tile it
  CHECK(refused([](LayoutParts& p) { p.rows[0] = 0; }));

  auto truncated = file_of(good);
  truncated.resize(truncated.size() - 8);
  CHECK_FALSE(parse_layout_file(truncated).is_ok());
  CHECK_FALSE(parse_layout_file(std::vector<std::byte>(4)).is_ok());
}

TEST_CASE("make_layout rejects inconsistent metadata") {
  std::vector<uint32_t> primes(48, 101);
  std::vector<uint64_t> mult(8, 3), rows = {101 * 24, 101 * 24};
  CHECK(make_layout({0, 1}, 4, 2, primes, mult, rows).is_ok());
  CHECK_FALSE(make_layout({0, 9}, 4, 2, primes, mult, rows).is_ok());          // map out of range
  CHECK_FALSE(make_layout({0, 1}, 4, 4, primes, mult, rows).is_ok());          // pad out of range
  mult[3] = 4;
  CHECK_FALSE(make_layout({0, 1}, 4, 2, primes, mult, rows).is_ok());          // even multiplier
  mult[3] = 3;
  rows[1] += 1;
  CHECK_FALSE(make_layout({0, 1}, 4, 2, primes, mult, rows).is_ok());          // ranges do not tile
}

TEST_CASE("property: incremental hashing equals the reference's whole-sequence formulation") {
  const Layout l = small_layout(500, 97);
  std::mt19937 rng(12);
  for (int trial = 0; trial < 50; trial++) {
    const size_t n = 1 + rng() % 40;
    std::vector<uint32_t> tokens(n);
    std::vector<bool> alive(n);
    for (size_t i = 0; i < n; i++) {
      tokens[i] = rng() % 500;
      alive[i] = rng() % 7 != 0;  // ~1 in 7 tokens dead (image span)
    }
    const auto want = reference_hashes(l, tokens, alive);
    History h;
    for (size_t p = 0; p < n; p++) {
      auto s = hash_token(l, h, tokens[p], alive[p]);
      REQUIRE(s.is_ok());
      REQUIRE(s.value().rows == want[p]);
      for (int layer = 0; layer < kLayers; layer++)
        for (uint32_t r : s.value().rows[layer]) REQUIRE(r < l.rows[layer]);
      h = s.value().next;
    }
  }
}

TEST_CASE("property: history_at is the History hashing every token before the position leaves") {
  const Layout l = small_layout(500, 97);
  std::mt19937 rng(21);
  for (int trial = 0; trial < 30; trial++) {
    std::vector<int32_t> tokens(rng() % 30);
    for (auto& t : tokens) t = static_cast<int32_t>(rng() % 500);
    History h;
    for (size_t p = 0; p <= tokens.size(); p++) {
      const auto at = history_at(l, tokens, p);
      REQUIRE(at.is_ok());
      CHECK(at.value() == h);
      if (p < tokens.size()) h = hash_token(l, h, static_cast<uint32_t>(tokens[p]), true).value().next;
    }
  }
  const std::vector<int32_t> some = {1, 2};
  CHECK_FALSE(history_at(l, some, 3).is_ok());               // past the tokens
  CHECK_FALSE(history_at(l, std::vector<int32_t>{-4}, 1).is_ok());  // not a token
  CHECK_FALSE(history_at(l, std::vector<int32_t>{900}, 1).is_ok()); // outside the vocabulary
}

TEST_CASE("property: first_occurrence points every position at its row's first position") {
  std::mt19937 rng(5);
  for (int trial = 0; trial < 40; trial++) {
    std::vector<uint32_t> ids(rng() % 3000);
    const uint32_t range = 1 + rng() % (trial % 2 ? 50 : 1000000);  // heavy repeats, or nearly none
    for (auto& id : ids) id = rng() % range;
    const auto first = first_occurrence(ids);
    REQUIRE(first.size() == ids.size());
    std::map<uint32_t, uint32_t> seen;  // row -> its first position, scanning in order
    size_t reads = 0;
    for (size_t k = 0; k < ids.size(); k++) {
      const auto [it, fresh] = seen.try_emplace(ids[k], static_cast<uint32_t>(k));
      CHECK(first[k] == it->second);  // the earliest position with this row: at or before k
      reads += first[k] == k;
    }
    CHECK(reads == seen.size());  // each distinct row read exactly once
  }
  CHECK(first_occurrence({}).empty());
}

TEST_CASE("decode_row applies one E8M0 scale per 32 values") {
  std::array<std::byte, kRowBytes> row{};
  for (int i = 0; i < kRowValues; i++) row[i] = std::byte{0x38};  // E4M3 1.0
  for (int g = 0; g < 8; g++) row[kRowValues + g] = std::byte(static_cast<uint8_t>(127 + g));
  const auto v = decode_row(row);
  for (int i = 0; i < kRowValues; i++) CHECK(v[i] == static_cast<float>(1 << (i / 32)));
}
