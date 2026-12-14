// engine/engram_source: Engram rows from a Checkpoint's released tables (weights and scales in their
// own tensors, here across two shards) and an Engram copy written from them, opened, checked and read
// on real files (temp dir) -- the copy by direct I/O, against the Checkpoint read buffered.
#include <doctest/doctest.h>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/engram_copy.hpp"
#include "core/store_layout.hpp"
#include "engine/engram_source.hpp"
#include "../engram_layout_fixture.hpp"
#include "glm53_fixtures.hpp"  // TempDir, write_shard, write_at: format-free

using namespace ds4n;
using namespace ds4n::test;
namespace fs = std::filesystem;

namespace {

constexpr uint64_t kRow = engram::kRowBytes;
const std::string kShardA = "model-00001-of-00002.safetensors", kShardB = "model-00002-of-00002.safetensors";

/** A Checkpoint holding the two Engram tables, and the 264-byte rows the engine must read from it. */
struct EngramCheckpoint {
  std::string dir;
  std::array<std::vector<uint8_t>, engram::kLayers> rows;  // table t: rows x 264 bytes
};

std::string table_name(int t, const char* part) {
  return "layers." + std::to_string(checkpoint::kEngramLayers[static_cast<size_t>(t)]) + ".engram.embed." + part;
}

/** config.json and model.safetensors.index.json of a Checkpoint whose tensors lie as `placed` says. */
void write_metadata(const fs::path& dir, const std::map<std::string, std::string>& placed) {
  fs::create_directories(dir);
  std::ofstream(dir / "config.json") << R"({"model_type":"deepseek_v41","eos_token_id":1})";
  nlohmann::json index{{"metadata", {{"total_size", 0}}}, {"weight_map", placed}};
  std::ofstream(dir / "model.safetensors.index.json") << index.dump();
}

/** The tables' placement: table 0's weights in shard A and its scales in B (a row reads both), table 1 in B. */
std::map<std::string, std::string> engram_placement() {
  return {{"embed.weight", kShardA},
          {table_name(0, "weight"), kShardA},
          {table_name(0, "scale"), kShardB},
          {table_name(1, "weight"), kShardB},
          {table_name(1, "scale"), kShardB}};
}

/** A Checkpoint whose Engram tables have `rows` rows of random values (no NaN: those are refused). */
EngramCheckpoint make_checkpoint(const fs::path& parent, const std::string& name, std::array<uint64_t, engram::kLayers> rows,
                                 std::mt19937& rng) {
  const fs::path dir = parent / name;
  write_metadata(dir, engram_placement());
  EngramCheckpoint c{dir.string(), {}};
  std::array<std::vector<std::byte>, engram::kLayers> weights, scales;
  for (int t = 0; t < engram::kLayers; t++) {
    weights[t].resize(rows[t] * 256);
    scales[t].resize(rows[t] * 8);
    for (auto& b : weights[t]) b = std::byte(static_cast<uint8_t>(rng() % 0x7F) | static_cast<uint8_t>(rng() % 2 ? 0x80 : 0));
    for (auto& b : scales[t]) b = std::byte(static_cast<uint8_t>(rng() % 0xFF));
    c.rows[t].resize(rows[t] * kRow);
    for (uint64_t r = 0; r < rows[t]; r++) {
      std::memcpy(c.rows[t].data() + r * kRow, weights[t].data() + r * 256, 256);
      std::memcpy(c.rows[t].data() + r * kRow + 256, scales[t].data() + r * 8, 8);
    }
  }
  write_shard(dir, kShardA, {{"embed.weight", "BF16", {2, 3}, std::vector<std::byte>(12, std::byte{1})},
                             {table_name(0, "weight"), "F8_E4M3", {rows[0], 256}, weights[0]}});
  write_shard(dir, kShardB, {{table_name(0, "scale"), "F8_E8M0", {rows[0], 8}, scales[0]},
                             {table_name(1, "weight"), "F8_E4M3", {rows[1], 256}, weights[1]},
                             {table_name(1, "scale"), "F8_E8M0", {rows[1], 8}, scales[1]}});
  return c;
}

std::vector<uint8_t> row_of(const EngramCheckpoint& c, int table, uint32_t id) {
  const auto at = c.rows[table].begin() + static_cast<ptrdiff_t>(id * kRow);
  return {at, at + static_cast<ptrdiff_t>(kRow)};
}

}  // namespace

TEST_CASE("Engram rows read from the Checkpoint are its weights then its scales, across shards") {
  TempDir dir;
  std::mt19937 rng(13);
  const auto c = make_checkpoint(dir.path, "ckpt", {300, 200}, rng);
  auto rows = engine::EngramRows::open(c.dir);
  REQUIRE_MESSAGE(rows.is_ok(), (rows.is_ok() ? "" : rows.error().what));
  for (int t = 0; t < engram::kLayers; t++) {
    std::vector<uint32_t> ids(c.rows[t].size() / kRow);
    for (uint32_t i = 0; i < ids.size(); i++) ids[i] = (i * 37) % static_cast<uint32_t>(ids.size());
    const auto r = rows.value().read(t, ids);
    REQUIRE(r.is_ok());
    for (size_t i = 0; i < ids.size(); i++)
      REQUIRE(std::vector<uint8_t>(r.value().begin() + static_cast<ptrdiff_t>(i * kRow),
                                   r.value().begin() + static_cast<ptrdiff_t>((i + 1) * kRow)) == row_of(c, t, ids[i]));
  }
}

TEST_CASE("an Engram copy reads every row as the Checkpoint does, the progress reaching its total") {
  TempDir dir;
  std::mt19937 rng(17);
  // Table 0's rows straddle 4 KiB boundaries in the copy, and table 1 starts on the next one.
  const auto c = make_checkpoint(dir.path, "ckpt", {1000, 777}, rng);
  const auto copy = (dir.path / "engram.copy").string();
  uint64_t last = 0, total = 0;
  const auto written = engine::write_engram_copy(c.dir, copy, [&](uint64_t done, uint64_t of) {
    CHECK(done > last);
    last = done, total = of;
  });
  REQUIRE_MESSAGE(written.is_ok(), (written.is_ok() ? "" : written.error().what));
  CHECK(last == total);
  CHECK(total == 2 * (1000 + 777) * kRow);
  CHECK(fs::file_size(copy) == written.value().bytes());

  auto from_checkpoint = engine::EngramRows::open(c.dir);
  auto from_copy = engine::EngramRows::open_copy(c.dir, copy);
  REQUIRE(from_checkpoint.is_ok());
  REQUIRE_MESSAGE(from_copy.is_ok(), (from_copy.is_ok() ? "" : from_copy.error().what));

  for (int t = 0; t < engram::kLayers; t++) {
    std::vector<uint32_t> every(c.rows[t].size() / kRow);
    for (uint32_t i = 0; i < every.size(); i++) every[i] = static_cast<uint32_t>(every.size() - 1 - i);  // backwards
    const auto a = from_checkpoint.value().read(t, every);
    const auto b = from_copy.value().read(t, every);
    REQUIRE(a.is_ok());
    REQUIRE(b.is_ok());
    CHECK(a.value() == b.value());
    CHECK(std::vector<uint8_t>(b.value().begin(), b.value().begin() + kRow) == row_of(c, t, every[0]));
  }

  // Tokens' rows across both tables, repeats included, more than the queue holds at once.
  std::vector<engine::EngramRows::TokenRows> tokens(200);
  for (auto& tok : tokens)
    for (int t = 0; t < engram::kLayers; t++)
      for (auto& id : tok[t]) id = static_cast<uint32_t>(rng() % (c.rows[t].size() / kRow));
  const auto a = from_checkpoint.value().read_tokens(tokens);
  const auto b = from_copy.value().read_tokens(tokens);
  REQUIRE(a.is_ok());
  REQUIRE(b.is_ok());
  CHECK(a.value() == b.value());

  // A row id past the table is refused, from the copy as from the Checkpoint, and nothing is read.
  const std::vector<uint32_t> past{777};
  CHECK_FALSE(from_copy.value().read(1, past).is_ok());
  CHECK_FALSE(from_checkpoint.value().read(1, past).is_ok());
  CHECK(from_copy.value().read(1, std::vector<uint32_t>{776}).is_ok());  // and the copy still reads after
}

TEST_CASE("open_copy refuses what is not a whole copy of the Checkpoint's tables") {
  TempDir dir;
  std::mt19937 rng(19);
  const auto c = make_checkpoint(dir.path, "ckpt", {1000, 777}, rng);
  const auto copy = (dir.path / "engram.copy").string();
  const auto written = engine::write_engram_copy(c.dir, copy);
  REQUIRE(written.is_ok());
  const engram::CopyLayout l = written.value();
  const auto refused = [&](const std::string& path) { return !engine::EngramRows::open_copy(c.dir, path).is_ok(); };
  CHECK_FALSE(refused(copy));

  CHECK(refused((dir.path / "missing.copy").string()));

  // Of other tables: a copy of a Checkpoint whose table 0 has one row more.
  const auto other = make_checkpoint(dir.path, "other", {1001, 777}, rng);
  const auto other_copy = (dir.path / "other.copy").string();
  REQUIRE(engine::write_engram_copy(other.dir, other_copy).is_ok());
  CHECK(refused(other_copy));

  // Same shape, other bytes: the sampled rows disagree.
  const auto same_shape = make_checkpoint(dir.path, "same", {1000, 777}, rng);
  const auto same_copy = (dir.path / "same.copy").string();
  REQUIRE(engine::write_engram_copy(same_shape.dir, same_copy).is_ok());
  CHECK(refused(same_copy));

  // One sampled row changed (table 1's last), then put back.
  const uint64_t last_row = l.offset(1) + 776 * kRow;
  std::vector<std::byte> one(1, std::byte{static_cast<unsigned char>(c.rows[1][776 * kRow] ^ 0xFF)});
  write_at(copy, last_row, one);
  CHECK(refused(copy));
  write_at(copy, last_row, std::vector<std::byte>(1, std::byte{c.rows[1][776 * kRow]}));
  CHECK_FALSE(refused(copy));

  // Cut short: the tables run past its end.
  const auto cut = (dir.path / "cut.copy").string();
  fs::copy_file(copy, cut);
  fs::resize_file(cut, l.bytes() - engram::kCopyAlign);
  CHECK(refused(cut));

  // No header: what write_engram_copy leaves until the tables are written and checked.
  const auto headerless = (dir.path / "headerless.copy").string();
  fs::copy_file(copy, headerless);
  write_at(headerless, 0, std::vector<std::byte>(engram::kCopyHeaderBytes));
  CHECK(refused(headerless));

  // A Checkpoint without the tables to check against.
  const fs::path bare = dir.path / "bare";
  write_metadata(bare, {{"embed.weight", kShardA}});
  write_shard(bare, kShardA, {{"embed.weight", "BF16", {2, 3}, std::vector<std::byte>(12, std::byte{1})}});
  CHECK_FALSE(engine::EngramRows::open_copy(bare.string(), copy).is_ok());
  CHECK_FALSE(engine::write_engram_copy(bare.string(), (dir.path / "bare.copy").string()).is_ok());
}

TEST_CASE("a Checkpoint missing a shard opens, and its tables there are refused, not read") {
  TempDir dir;
  std::mt19937 rng(31);
  const auto c = make_checkpoint(dir.path, "ckpt", {100, 50}, rng);
  fs::remove(fs::path(c.dir) / kShardB);  // table 0's scales and all of table 1
  auto rows = engine::EngramRows::open(c.dir);
  REQUIRE_MESSAGE(rows.is_ok(), (rows.is_ok() ? "" : rows.error().what));
  for (int t = 0; t < engram::kLayers; t++) {
    const auto r = rows.value().read(t, std::vector<uint32_t>{0});
    REQUIRE_FALSE(r.is_ok());
    CHECK(r.error().what.find("not in the opened Checkpoint") != std::string::npos);
  }
  CHECK_FALSE(engine::write_engram_copy(c.dir, (dir.path / "engram.copy").string()).is_ok());
}

TEST_CASE("a NaN in a released row stops the copy before its header is written") {
  TempDir dir;
  std::mt19937 rng(37);
  const auto c = make_checkpoint(dir.path, "ckpt", {100, 50}, rng);
  // Table 1's weights are shard B's second tensor: find row 7's first byte through the header.
  const auto header = io::read_safetensors_header((fs::path(c.dir) / kShardB).string());
  REQUIRE(header.is_ok());
  write_at((fs::path(c.dir) / kShardB).string(), header.value().tensors.at(table_name(1, "weight")).offset + 7 * 256,
           std::vector<std::byte>(1, std::byte{0x7F}));
  const auto copy = (dir.path / "engram.copy").string();
  const auto written = engine::write_engram_copy(c.dir, copy);
  REQUIRE_FALSE(written.is_ok());
  CHECK(written.error().what.find("NaN") != std::string::npos);
  CHECK_FALSE(engine::EngramRows::open_copy(c.dir, copy).is_ok());  // no header: not a copy
}

TEST_CASE("a table with more rows than a uint32 id addresses is neither copied nor opened") {
  TempDir dir;
  // Sparse shards of the claimed size: both refuse from the row counts before reading a row.
  const fs::path huge = dir.path / "huge";
  write_metadata(huge, engram_placement());
  const uint64_t rows0 = uint64_t{UINT32_MAX} + 2;
  const auto sparse_shard = [&](const std::string& file, const std::vector<std::tuple<std::string, std::string, std::vector<uint64_t>>>& tensors) {
    nlohmann::ordered_json j = nlohmann::ordered_json::object();
    uint64_t at = 0;
    for (const auto& [name, dtype, shape] : tensors) {
      const uint64_t n = shape[0] * shape[1];  // one byte an element (F8 and BF16 below are sized so)
      j[name] = {{"dtype", dtype}, {"shape", shape}, {"data_offsets", {at, at + n}}};
      at += n;
    }
    const std::string text = j.dump();
    const uint64_t n = text.size();
    const auto path = (huge / file).string();
    {
      std::ofstream out(path, std::ios::binary);
      out.write(reinterpret_cast<const char*>(&n), 8);
      out.write(text.data(), static_cast<std::streamsize>(n));
    }
    fs::resize_file(path, 8 + n + at);
  };
  sparse_shard(kShardA, {{"embed.weight", "U8", {2, 6}}, {table_name(0, "weight"), "F8_E4M3", {rows0, 256}}});
  sparse_shard(kShardB, {{table_name(0, "scale"), "F8_E8M0", {rows0, 8}},
                         {table_name(1, "weight"), "F8_E4M3", {1, 256}},
                         {table_name(1, "scale"), "F8_E8M0", {1, 8}}});
  const auto copy = (dir.path / "huge.copy").string();
  const auto written = engine::write_engram_copy(huge.string(), copy);
  REQUIRE_FALSE(written.is_ok());
  CHECK(written.error().what.find("more rows than a row id addresses") != std::string::npos);
  CHECK_FALSE(fs::exists(copy));  // refused before the copy was opened
  const auto opened = engine::EngramRows::open_copy(huge.string(), copy);
  REQUIRE_FALSE(opened.is_ok());
  CHECK(opened.error().what.find("more rows than a row id addresses") != std::string::npos);
}

TEST_CASE("writing a copy over an older one leaves a copy of the new tables") {
  TempDir dir;
  std::mt19937 rng(23);
  const auto first = make_checkpoint(dir.path, "first", {1500, 900}, rng);
  const auto second = make_checkpoint(dir.path, "second", {1000, 777}, rng);
  const auto copy = (dir.path / "engram.copy").string();
  REQUIRE(engine::write_engram_copy(first.dir, copy).is_ok());
  REQUIRE(engine::write_engram_copy(second.dir, copy).is_ok());  // a shorter copy over a longer one
  CHECK_FALSE(engine::EngramRows::open_copy(first.dir, copy).is_ok());
  auto rows = engine::EngramRows::open_copy(second.dir, copy);
  REQUIRE(rows.is_ok());
  const auto r = rows.value().read(0, std::vector<uint32_t>{999});
  REQUIRE(r.is_ok());
  CHECK(r.value() == row_of(second, 0, 999));
}

TEST_CASE("the Engram layout file loads through the engine, and a missing one is refused") {
  TempDir dir;
  CHECK_FALSE(engine::load_engram_layout((dir.path / "missing.safetensors").string()).is_ok());
  const auto junk = (dir.path / "junk.safetensors").string();
  std::ofstream(junk) << "not a layout";
  CHECK_FALSE(engine::load_engram_layout(junk).is_ok());
}

TEST_CASE("a model is one Checkpoint's: the layout file loads only beside a store built from its Checkpoint") {
  TempDir dir;
  const std::string source = "deepseek-ai/DeepSeek-V4.1-Flash-1214@8108c1f";
  const engram::Layout l = engram::fixture::small_layout(100, 37);
  const auto write_new = [](const std::string& path, const std::vector<std::byte>& bytes) {
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  };
  const auto layout = (dir.path / "layout.safetensors").string();
  write_new(layout, engram::fixture::file_of(engram::fixture::parts_of(l, source)));
  const auto store_of = [&](const std::string& name, const std::string& revision) {
    const auto path = (dir.path / name).string();
    write_new(path, store::encode_header(store::current_header(revision)));
    return path;
  };

  const auto file = engine::load_engram_layout(layout);
  REQUIRE_MESSAGE(file.is_ok(), (file.is_ok() ? "" : file.error().what));
  CHECK(file.value().source == source);
  const auto same = engine::load_engram_layout_for(layout, store_of("same.ds4n", source));
  REQUIRE_MESSAGE(same.is_ok(), (same.is_ok() ? "" : same.error().what));
  CHECK(engram::fixture::same_layout(same.value(), l));

  CHECK_FALSE(engine::load_engram_layout_for(layout, store_of("1017.ds4n", "deepseek-ai/DeepSeek-V4.1-Flash-1017@1bae0e1")).is_ok());
  CHECK_FALSE(engine::load_engram_layout_for(layout, store_of("bare.ds4n", "8108c1f")).is_ok());  // the GGUF-era bare revision
  CHECK_FALSE(engine::load_engram_layout_for(layout, (dir.path / "missing.ds4n").string()).is_ok());
}

// Opt-in: DS4N_TEST_ENGRAM_LAYOUT names the Engram layout file tools/engram-layout derived from
// DeepSeek-V4.1-Flash-1017 (the native-checkpoint gate runs it): the Python tool's file parses here,
// to the constants antirez's GGUF carried for 1017 (gate 1 compared every array).
TEST_CASE("the 1017 Engram layout file the tool derived parses to 1017's constants") {
  const char* path = std::getenv("DS4N_TEST_ENGRAM_LAYOUT");
  if (path == nullptr) return;
  const auto file = engine::load_engram_layout(path);
  REQUIRE_MESSAGE(file.is_ok(), (file.is_ok() ? "" : file.error().what));
  const engram::Layout& l = file.value().layout;
  CHECK(file.value().source == "deepseek-ai/DeepSeek-V4.1-Flash-1017@1bae0e1088993b9b82de08f59de5be5a34e42170");
  CHECK(l.token_map.size() == 129280);
  CHECK(l.compressed_vocab == 99092);
  CHECK(l.pad_id == 2);
  CHECK(l.rows[0] == 384006168);
  CHECK(l.rows[1] == 384016682);
}

// Opt-in: DS4N_TEST_PARTITION names a block device the test may overwrite (a loop device over a file
// will do), and DS4N_TEST_SMALL_PARTITION one too small for the copy. A partition is where a copy lives
// in production: its size comes from the device, not the file system.
TEST_CASE("an Engram copy on a partition is written, sized from the device, checked and read") {
  const char* partition = std::getenv("DS4N_TEST_PARTITION");
  if (partition == nullptr) return;
  TempDir dir;
  std::mt19937 rng(29);
  const auto c = make_checkpoint(dir.path, "ckpt", {1000, 777}, rng);
  const auto written = engine::write_engram_copy(c.dir, partition);
  REQUIRE_MESSAGE(written.is_ok(), (written.is_ok() ? "" : written.error().what));
  auto rows = engine::EngramRows::open_copy(c.dir, partition);
  REQUIRE_MESSAGE(rows.is_ok(), (rows.is_ok() ? "" : rows.error().what));
  std::vector<uint32_t> every(777);
  for (uint32_t i = 0; i < every.size(); i++) every[i] = i;
  const auto r = rows.value().read(1, every);
  REQUIRE(r.is_ok());
  CHECK(r.value() == c.rows[1]);
  if (const char* small = std::getenv("DS4N_TEST_SMALL_PARTITION")) {
    const auto refused = engine::write_engram_copy(c.dir, small);
    REQUIRE_FALSE(refused.is_ok());
    CHECK(refused.error().what.find("the copy needs") != std::string::npos);
  }
}

TEST_CASE("rows with no source opened are refused") {
  const engine::EngramRows none;
  CHECK_FALSE(none.read(0, std::vector<uint32_t>{0}).is_ok());
  CHECK(none.read(0, std::vector<uint32_t>{}).is_ok());  // nothing asked, nothing read
}
