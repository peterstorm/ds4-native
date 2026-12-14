#include "io/store_replicas.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>

#include "core/store_layout.hpp"
#include "core/store_replicas.hpp"

namespace ds4n::io {

Result<std::vector<Fd>, IoError> open_replicas(const std::vector<std::string>& paths, Access access,
                                               const CheckedStoreOpener& open_checked, unsigned samples) {
  using R = Result<std::vector<Fd>, IoError>;
  if (paths.empty()) return R::err(IoError{"no Expert store given"});
  if (samples < 2) return R::err(IoError{"comparing replicas takes at least two sample pages"});
  constexpr uint64_t kPage = 4096;
  std::vector<Fd> checked;
  uint64_t size = 0;
  for (const auto& path : paths) {
    auto fd = open_checked(path);
    if (!fd) return R::err(std::move(fd).error());
    auto bytes = file_size(fd.value());
    if (!bytes) return R::err(std::move(bytes).error());
    if (checked.empty()) size = bytes.value();
    if (bytes.value() != size) return R::err(IoError{path + ": not the size of " + paths[0] + ": not a replica of it"});
    checked.push_back(std::move(fd).value());
  }
  const uint64_t pages = size / kPage;
  std::vector<std::byte> first(kPage), other(kPage);
  for (unsigned i = 0; i < samples && checked.size() > 1 && pages > 0; i++) {
    const uint64_t at = (pages - 1) * i / (samples - 1) * kPage;
    if (auto r = pread_exact(checked[0], first, at); !r) return R::err(std::move(r).error());
    for (size_t k = 1; k < checked.size(); k++) {
      if (auto r = pread_exact(checked[k], other, at); !r) return R::err(std::move(r).error());
      if (first != other)
        return R::err(IoError{paths[k] + ": differs from " + paths[0] + " at byte " + std::to_string(at) +
                              ": not a replica of it"});
    }
  }
  std::vector<Fd> out;
  for (const auto& path : paths) {
    auto fd = open_file(path, access);
    if (!fd) return R::err(std::move(fd).error());
    out.push_back(std::move(fd).value());
  }
  return R::ok(std::move(out));
}

namespace {

Result<store::StoreHeader, IoError> header_of(const Fd& fd, const std::string& path) {
  using R = Result<store::StoreHeader, IoError>;
  std::vector<std::byte> header(store::kHeaderBytes);
  if (auto r = pread_exact(fd, header, 0); !r) return R::err(std::move(r).error());
  auto h = store::decode_header(header);
  if (!h) return R::err(IoError{path + ": Expert store header: " + h.error().what});
  return R::ok(std::move(h).value());
}

}  // namespace

Result<Fd, IoError> open_store(const std::string& path) {
  using R = Result<Fd, IoError>;
  auto fd = open_file(path, Access::ReadBuffered);
  if (!fd) return fd;
  if (auto h = header_of(fd.value(), path); !h) return R::err(std::move(h).error());
  return fd;
}

Result<store::StoreHeader, IoError> read_store_header(const std::string& path) {
  auto fd = open_file(path, Access::ReadBuffered);
  if (!fd) return Result<store::StoreHeader, IoError>::err(std::move(fd).error());
  return header_of(fd.value(), path);
}

ReplicaReader::ReplicaReader(std::vector<Fd> replicas, UringReader reader, uint32_t depth, unsigned queue_depth)
    : replicas_(std::move(replicas)),
      reader_(std::move(reader)),
      depth_(depth),
      queue_depth_(queue_depth),
      served_(replicas_.size(), 0) {}

Result<ReplicaReader, IoError> ReplicaReader::create(std::vector<Fd> replicas, uint32_t depth, unsigned queue_depth,
                                                     bool direct) {
  using R = Result<ReplicaReader, IoError>;
  if (replicas.empty()) return R::err(IoError{"no Expert store replica to read"});
  if (queue_depth == 0) return R::err(IoError{"a batch takes at least one read"});
  // One replica takes the batch at once; two or more take turns, each at most `depth` deep.
  const bool shared = replicas.size() > 1;
  if (shared && (depth < 1 || uint64_t{depth} * replicas.size() > queue_depth))
    return R::err(IoError{"each of " + std::to_string(replicas.size()) + " replicas takes 1 .. " +
                          std::to_string(queue_depth / replicas.size()) + " reads at once, not " + std::to_string(depth)});
  auto reader = UringReader::create(queue_depth, direct);
  if (!reader) return R::err(std::move(reader).error());
  return R::ok(ReplicaReader(std::move(replicas), std::move(reader).value(), shared ? depth : replicas::kUnlimited,
                             queue_depth));
}

Result<bool, IoError> ReplicaReader::read(std::span<const StoreRead> reads, const std::function<void(size_t)>& landed) {
  using R = Result<bool, IoError>;
  if (reads.size() > queue_depth_)
    return R::err(IoError{"a batch of " + std::to_string(reads.size()) + " reads is more than the reader's " +
                          std::to_string(queue_depth_)});
  replicas::Spread spread(reads.size(), replicas_.size(), depth_);
  // Set once, where the Spread fails (a refused submit or its Fail): a failed Spread sends nothing
  // more and returns no second Fail, so neither branch below can find it already set.
  std::optional<IoError> failure;
  std::vector<ReadRequest> batch;
  while (!spread.settled()) {
    const auto sends = spread.send();
    if (!sends.empty()) {
      batch.clear();
      for (const replicas::Send& s : sends)
        batch.push_back({replicas_[s.replica].get(), reads[s.read].offset, reads[s.read].dest, s.read});
      if (auto s = reader_.submit(batch); !s) {  // none of the batch went out
        spread.refuse(sends);
        failure = std::move(s).error();
        continue;
      }
    }
    auto completions = reader_.wait(1);
    if (!completions) return R::err(std::move(completions).error());  // the ring itself failed: nothing more lands
    for (const Completion& c : completions.value()) {
      const auto i = static_cast<size_t>(c.tag);
      const size_t r = spread.replica_of(i);
      const bool whole = c.result == static_cast<int32_t>(reads[i].dest.size());
      if (whole) served_[r]++;
      switch (spread.complete(i, whole)) {
        case replicas::Landing::Land: landed(i); break;
        case replicas::Landing::Fail:
          failure = IoError{"Expert store replica " + std::to_string(r) + " (of " + std::to_string(replicas_.size()) +
                            ", in --store order from 0): short or failed read (" + std::to_string(c.result) + " of " +
                            std::to_string(reads[i].dest.size()) + " bytes at " + std::to_string(reads[i].offset) + ")"};
          break;
        case replicas::Landing::Drop: break;
      }
    }
  }
  if (failure) return R::err(std::move(*failure));
  return R::ok(true);
}

}  // namespace ds4n::io
