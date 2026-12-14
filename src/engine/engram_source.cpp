#include "engine/engram_source.hpp"

#include <algorithm>
#include <cstring>
#include <optional>

#include "io/store_replicas.hpp"

namespace ds4n::engine {
namespace {

using R = io::IoError;

constexpr uint64_t kRow = engram::kRowBytes;
constexpr uint64_t kRowValues = engram::kRowValues;           // a row's weights: 256 bytes
constexpr uint64_t kRowScales = kRow - engram::kRowValues;     // and its scales: 8
/** A staging slot: the largest window a row is read through (engram::copy_window). */
constexpr uint64_t kSlotBytes = 2 * engram::kCopyAlign;
/**
 * The rows write_engram_copy moves at once: a multiple of 512, so a chunk's 264-byte rows are whole
 * 4 KiB units and every chunk but a table's last is written aligned (~64 MiB).
 */
constexpr uint64_t kChunkRows = 512 * 496;
static_assert(kChunkRows * kRow % engram::kCopyAlign == 0, "a copy chunk is whole direct-I/O units");
/** The largest layout file read (the 1017 layout is ~0.5 MB). */
constexpr uint64_t kLayoutLimit = uint64_t{16} << 20;

/**
 * The copy tables of `rows` rows give: both tables present, and each row addressable by the uint32 id
 * the readers take. One rule for the copy written and the copy opened.
 */
Result<engram::CopyLayout, R> copy_layout_for(const std::array<uint64_t, engram::kLayers>& rows) {
  using Out = Result<engram::CopyLayout, R>;
  for (int t = 0; t < engram::kLayers; t++) {
    if (rows[t] == 0) return Out::err({"the Checkpoint has no Engram table " + std::to_string(t)});
    if (rows[t] > uint64_t{UINT32_MAX} + 1) return Out::err({"Engram table " + std::to_string(t) + " has more rows than a row id addresses"});
  }
  auto layout = engram::CopyLayout::of(rows);
  if (!layout) return Out::err({layout.error().what});
  return Out::ok(layout.value());
}

/**
 * Every one of `n` reads through `reader`, the queue kept full: make(i) gives read i (asked in order,
 * only when the queue has room), land(c) takes each completion. After the first failure (a submit, a
 * wait, or land refusing a completion) no read goes out, and those in flight complete before it
 * returns, so nothing lands in a buffer after its owner has moved on.
 */
template <class Make, class Land>
Result<size_t, R> pump(io::UringReader& reader, size_t n, Make make, Land land) {
  using Out = Result<size_t, R>;
  std::vector<io::ReadRequest> batch;
  size_t next = 0, landed = 0;
  std::optional<R> failed;
  while (!failed && landed < n) {
    const size_t room = std::min<size_t>(reader.depth() - reader.in_flight(), n - next);
    if (room > 0) {
      batch.clear();
      for (size_t k = 0; k < room; k++) batch.push_back(make(next + k));
      if (auto s = reader.submit(batch); !s) {
        failed = s.error();
        break;
      }
      next += room;
    }
    auto c = reader.wait(1);
    if (!c) {
      failed = c.error();
      break;
    }
    for (const auto& done : c.value()) {
      if (failed) continue;
      if (auto l = land(done); !l) failed = l.error();
      else landed++;
    }
  }
  while (failed && reader.in_flight() > 0)
    if (!reader.wait(1)) break;  // the ring itself failed: nothing more can be reaped
  if (failed) return Out::err(*failed);
  return Out::ok(landed);
}

/**
 * Rows [first, first + count) of a released table as 264-byte rows (core/checkpoint engram_rows),
 * into `out`. `weights` and `scales` are scratch of count x 256 and count x 8 bytes.
 */
Result<bool, R> released_rows(const io::Checkpoint& c, const checkpoint::EngramTable& t, uint64_t first, uint64_t count,
                              std::span<std::byte> weights, std::span<std::byte> scales, std::span<std::byte> out) {
  using Out = Result<bool, R>;
  const checkpoint::Extent w{t.weights.shard, t.weights.offset + first * kRowValues, count * kRowValues};
  const checkpoint::Extent s{t.scales.shard, t.scales.offset + first * kRowScales, count * kRowScales};
  if (auto r = io::read_extent(c, w, weights.first(w.bytes)); !r) return Out::err(r.error());
  if (auto r = io::read_extent(c, s, scales.first(s.bytes)); !r) return Out::err(r.error());
  auto rows = checkpoint::engram_rows(weights.first(w.bytes), scales.first(s.bytes));
  if (!rows) return Out::err({"Engram rows from " + std::to_string(first) + ": " + rows.error().what});
  std::memcpy(out.data(), rows.value().data(), rows.value().size());
  return Out::ok(true);
}

}  // namespace

Result<engram::LayoutFile, io::IoError> load_engram_layout(const std::string& path) {
  using Out = Result<engram::LayoutFile, io::IoError>;
  auto file = io::read_file(path, kLayoutLimit);
  if (!file) return Out::err(file.error());
  auto layout = engram::parse_layout_file(file.value());
  if (!layout) return Out::err({path + ": " + layout.error().what});
  return Out::ok(std::move(layout).value());
}

Result<engram::Layout, io::IoError> load_engram_layout_for(const std::string& path, const std::string& store) {
  using Out = Result<engram::Layout, io::IoError>;
  auto file = load_engram_layout(path);
  if (!file) return Out::err(file.error());
  auto header = io::read_store_header(store);
  if (!header) return Out::err(header.error());
  if (header.value().source_revision != file.value().source)
    return Out::err({"the Expert store " + store + " was built from " + header.value().source_revision + ", the Engram layout " + path +
                     " derived from " + file.value().source + ": a model is one Checkpoint's"});
  return Out::ok(std::move(file).value().layout);
}

Result<EngramRows, io::IoError> EngramRows::open(const std::string& checkpoint) {
  using Out = Result<EngramRows, io::IoError>;
  auto c = io::open_checkpoint(checkpoint);
  if (!c) return Out::err(c.error());
  std::array<std::optional<checkpoint::EngramTable>, engram::kLayers> tables;
  for (int t = 0; t < engram::kLayers; t++)
    if (auto table = checkpoint::engram_table(c.value().index, t)) tables[t] = table.value();
  auto reader = io::UringReader::create(kBulkDepth, false);
  if (!reader) return Out::err(reader.error());
  return Out::ok(EngramRows(Released{std::move(c).value(), tables, std::move(reader).value()}));
}

Result<EngramRows, io::IoError> EngramRows::open_copy(const std::string& checkpoint, const std::string& copy) {
  using Out = Result<EngramRows, io::IoError>;
  auto released = open(checkpoint);
  if (!released) return released;
  std::array<uint64_t, engram::kLayers> rows{};
  for (int t = 0; t < engram::kLayers; t++) rows[t] = released.value().rows(t);
  auto expected = copy_layout_for(rows);
  if (!expected) return Out::err({"Engram copy " + copy + ": " + expected.error().what});
  const engram::CopyLayout& want = expected.value();

  auto fd = io::open_file(copy, io::Access::ReadDirect);
  if (!fd) return Out::err(fd.error());
  auto size = io::file_size(fd.value());
  if (!size) return Out::err(size.error());
  if (size.value() < want.bytes())
    return Out::err({"Engram copy " + copy + ": " + std::to_string(size.value()) + " bytes, the Checkpoint's tables need " +
                     std::to_string(want.bytes())});
  io::AlignedBuffer header(engram::kCopyHeaderBytes);
  if (auto r = io::pread_exact(fd.value(), header.span(), 0); !r) return Out::err({"Engram copy " + copy + ": " + r.error().what});
  auto layout = engram::parse_copy_header(header.span());
  if (!layout) return Out::err({"Engram copy " + copy + ": " + layout.error().what});
  if (!(layout.value() == want))
    return Out::err({"Engram copy " + copy + " is of other tables: rows " + std::to_string(layout.value().rows(0)) + " and " +
                     std::to_string(layout.value().rows(1)) + ", the Checkpoint's " + std::to_string(rows[0]) + " and " +
                     std::to_string(rows[1])});

  auto reader = io::UringReader::create(kBulkDepth, true);
  if (!reader) return Out::err(reader.error());
  EngramRows c(Copy{std::move(fd).value(), want, io::AlignedBuffer(kBulkDepth * kSlotBytes), std::move(reader).value()});

  for (int t = 0; t < engram::kLayers; t++) {
    std::vector<uint32_t> ids;
    for (uint64_t id : engram::sample_rows(rows[t], kCopySamples)) ids.push_back(static_cast<uint32_t>(id));
    auto from_checkpoint = released.value().read(t, ids);
    if (!from_checkpoint) return Out::err(from_checkpoint.error());
    auto from_copy = c.read(t, ids);
    if (!from_copy) return Out::err({"Engram copy " + copy + ": " + from_copy.error().what});
    for (size_t i = 0; i < ids.size(); i++)
      if (!std::equal(from_checkpoint.value().begin() + static_cast<ptrdiff_t>(i * kRow),
                      from_checkpoint.value().begin() + static_cast<ptrdiff_t>((i + 1) * kRow),
                      from_copy.value().begin() + static_cast<ptrdiff_t>(i * kRow)))
        return Out::err({"Engram copy " + copy + ": table " + std::to_string(t) + " row " + std::to_string(ids[i]) +
                         " differs from the Checkpoint's"});
  }
  return Out::ok(std::move(c));
}

uint64_t EngramRows::rows(int table) const {
  if (table < 0 || table >= engram::kLayers) return 0;
  if (const auto* r = std::get_if<Released>(&source_)) return r->tables[table] ? r->tables[table]->rows : 0;
  if (const auto* c = std::get_if<Copy>(&source_)) return c->layout.rows(table);
  return 0;
}

Result<std::vector<uint8_t>, io::IoError> EngramRows::read(int table, std::span<const uint32_t> ids) const {
  using Out = Result<std::vector<uint8_t>, io::IoError>;
  std::vector<uint8_t> out(ids.size() * engram::kRowBytes);
  if (auto r = read_rows(table, ids, out); !r) return Out::err(r.error());
  return Out::ok(std::move(out));
}

Result<size_t, io::IoError> EngramRows::read_rows(int table, std::span<const uint32_t> ids, std::span<uint8_t> out) const {
  using Out = Result<size_t, io::IoError>;
  if (out.size() != ids.size() * engram::kRowBytes) return Out::err({"Engram rows: the output is not 264 bytes a row"});
  std::vector<RowRead> reads;
  reads.reserve(ids.size());
  for (size_t i = 0; i < ids.size(); i++) reads.push_back({table, ids[i], out.subspan(i * engram::kRowBytes, engram::kRowBytes)});
  return read_all(reads);
}

Result<std::vector<uint8_t>, io::IoError> EngramRows::read_token(const TokenRows& rows) const {
  return read_tokens(std::span(&rows, 1));
}

Result<std::vector<uint8_t>, io::IoError> EngramRows::read_tokens(std::span<const TokenRows> tokens) const {
  using Out = Result<std::vector<uint8_t>, io::IoError>;
  constexpr size_t kTokenBytes = static_cast<size_t>(engram::kLayers) * engram::kCols * engram::kRowBytes;
  std::vector<uint8_t> out(tokens.size() * kTokenBytes);
  std::vector<RowRead> reads;
  reads.reserve(tokens.size() * engram::kLayers * engram::kCols);
  for (size_t n = 0; n < tokens.size(); n++)
    for (int table = 0; table < engram::kLayers; table++)
      for (int i = 0; i < engram::kCols; i++) {
        const size_t at = n * kTokenBytes + (static_cast<size_t>(table) * engram::kCols + i) * engram::kRowBytes;
        reads.push_back({table, tokens[n][table][i], std::span(out).subspan(at, engram::kRowBytes)});
      }
  if (auto r = read_all(reads); !r) return Out::err(r.error());
  return Out::ok(std::move(out));
}

Result<size_t, io::IoError> EngramRows::read_all(std::span<const RowRead> reads) const {
  using Out = Result<size_t, io::IoError>;
  if (reads.empty()) return Out::ok(0);
  for (const auto& r : reads) {
    if (rows(r.table) == 0) return Out::err({"Engram table " + std::to_string(r.table) + " is not in the opened Checkpoint"});
    if (r.id >= rows(r.table)) return Out::err({"Engram row id out of range"});
  }
  if (auto* src = std::get_if<Released>(&source_)) {
    // Two reads a row, each where it lies in its shard, straight into the caller's buffer: the weights
    // into its first 256 bytes (even requests), the scales into the last 8 (odd ones). Released rows
    // carry no NaN check here: write_engram_copy checks every row it copies.
    const auto make = [&](size_t i) -> io::ReadRequest {
      const RowRead& r = reads[i / 2];
      const checkpoint::EngramTable& t = *src->tables[r.table];
      const bool scales = i % 2 == 1;
      const checkpoint::Extent& e = scales ? t.scales : t.weights;
      const uint64_t bytes = scales ? kRowScales : kRowValues;
      return {src->checkpoint.fds[e.shard].get(), e.offset + uint64_t{r.id} * bytes,
              std::as_writable_bytes(r.dest.subspan(scales ? kRowValues : 0, bytes)), i};
    };
    const auto land = [](const io::Completion& c) -> Result<bool, R> {
      const auto want = static_cast<int32_t>(c.tag % 2 == 1 ? kRowScales : kRowValues);
      if (c.result != want) return Result<bool, R>::err({"Engram row read failed or short"});
      return Result<bool, R>::ok(true);
    };
    auto landed = pump(src->reader, 2 * reads.size(), make, land);
    if (!landed) return landed;
    return Out::ok(landed.value() / 2);
  }
  auto& c = std::get<Copy>(source_);  // with no source rows() is 0, so a read was refused above
  // Each row's aligned window lands in a free staging slot (the tag), and the row is copied out of it.
  // As many slots as the queue is deep: when the queue has room, a slot is free.
  std::vector<uint32_t> free(kBulkDepth);
  for (uint32_t s = 0; s < kBulkDepth; s++) free[s] = kBulkDepth - 1 - s;
  std::vector<size_t> row_of(kBulkDepth);
  std::vector<engram::CopyWindow> window_of(kBulkDepth);
  const auto make = [&](size_t i) -> io::ReadRequest {
    const uint32_t slot = free.back();
    free.pop_back();
    row_of[slot] = i;
    window_of[slot] = engram::copy_window(c.layout, reads[i].table, reads[i].id);
    return {c.fd.get(), window_of[slot].offset, c.staging.span().subspan(slot * kSlotBytes, window_of[slot].bytes), slot};
  };
  const auto land = [&](const io::Completion& done) -> Result<bool, R> {
    const auto slot = static_cast<uint32_t>(done.tag);
    const engram::CopyWindow& w = window_of[slot];
    if (done.result != static_cast<int32_t>(w.bytes))
      return Result<bool, R>::err({"Engram copy read failed or short at byte " + std::to_string(w.offset)});
    std::memcpy(reads[row_of[slot]].dest.data(), c.staging.data() + slot * kSlotBytes + w.skip, kRow);
    free.push_back(slot);
    return Result<bool, R>::ok(true);
  };
  return pump(c.reader, reads.size(), make, land);
}

Result<engram::CopyLayout, io::IoError> write_engram_copy(const std::string& checkpoint, const std::string& copy,
                                                         const std::function<void(uint64_t, uint64_t)>& progress) {
  using Out = Result<engram::CopyLayout, io::IoError>;
  auto source = EngramRows::open(checkpoint);
  if (!source) return Out::err(source.error());
  const auto& src = std::get<EngramRows::Released>(source.value().source_);
  std::array<uint64_t, engram::kLayers> rows{};
  for (int t = 0; t < engram::kLayers; t++) rows[t] = source.value().rows(t);
  auto layout = copy_layout_for(rows);
  if (!layout) return Out::err(layout.error());
  const engram::CopyLayout& l = layout.value();

  auto out = io::open_file(copy, io::Access::WriteDirect);
  if (!out) return Out::err(out.error());
  auto device = io::is_block_device(out.value());
  if (!device) return Out::err(device.error());
  if (device.value()) {
    auto size = io::file_size(out.value());
    if (!size) return Out::err(size.error());
    if (size.value() < l.bytes())
      return Out::err({copy + ": a partition of " + std::to_string(size.value()) + " bytes, the copy needs " + std::to_string(l.bytes())});
  }
  const auto fail = [&](const std::string& what) { return Out::err({copy + ": " + what}); };

  // Any old header is zeroed first: until the new one is written, this is no copy open_copy takes.
  io::AlignedBuffer header(engram::kCopyHeaderBytes);
  if (auto w = io::pwrite_exact(out.value(), header.span(), 0); !w) return fail(w.error().what);
  if (auto s = io::sync_data(out.value()); !s) return fail(s.error().what);

  const uint64_t total = 2 * (rows[0] + rows[1]) * kRow;
  uint64_t done = 0;
  io::AlignedBuffer chunk(kChunkRows * kRow), back(kChunkRows * kRow);
  std::vector<std::byte> weights(kChunkRows * kRowValues), scales(kChunkRows * kRowScales), expected(kChunkRows * kRow);

  // The tables, chunk by chunk: each chunk's rows made from the released weights and scales, written
  // aligned (a table's last chunk padded with zeros up to the next table, or the copy's end).
  for (int t = 0; t < engram::kLayers; t++) {
    const auto& table = *src.tables[t];
    for (uint64_t first = 0; first < rows[t]; first += kChunkRows) {
      const uint64_t n = std::min(kChunkRows, rows[t] - first), bytes = n * kRow;
      if (auto r = released_rows(src.checkpoint, table, first, n, weights, scales, chunk.span()); !r) return Out::err(r.error());
      std::memset(chunk.data() + bytes, 0, engram::copy_align_up(bytes) - bytes);  // the padding (a table's last chunk only)
      if (auto w = io::pwrite_exact(out.value(), chunk.span().first(engram::copy_align_up(bytes)), l.offset(t) + first * kRow); !w)
        return fail(w.error().what);
      done += bytes;
      if (progress) progress(done, total);
    }
  }
  if (auto s = io::sync_data(out.value()); !s) return fail(s.error().what);

  // Every row compared: the copy read back by direct I/O against the rows made again from the Checkpoint.
  auto check = io::open_file(copy, io::Access::ReadDirect);
  if (!check) return Out::err(check.error());
  for (int t = 0; t < engram::kLayers; t++) {
    const auto& table = *src.tables[t];
    for (uint64_t first = 0; first < rows[t]; first += kChunkRows) {
      const uint64_t n = std::min(kChunkRows, rows[t] - first), bytes = n * kRow;
      if (auto r = io::pread_exact(check.value(), back.span().first(engram::copy_align_up(bytes)), l.offset(t) + first * kRow); !r)
        return fail(r.error().what);
      if (auto r = released_rows(src.checkpoint, table, first, n, weights, scales, expected); !r) return Out::err(r.error());
      if (std::memcmp(back.data(), expected.data(), bytes) != 0)
        return fail("table " + std::to_string(t) + " reads back differently near row " + std::to_string(first));
      done += bytes;
      if (progress) progress(done, total);
    }
  }

  const auto encoded = engram::encode_copy_header(l);
  std::memcpy(header.data(), encoded.data(), encoded.size());
  if (auto w = io::pwrite_exact(out.value(), header.span(), 0); !w) return fail(w.error().what);
  if (auto s = io::sync_data(out.value()); !s) return fail(s.error().what);
  return Out::ok(l);
}

}  // namespace ds4n::engine
