#include "io/checkpoint.hpp"

#include <filesystem>
#include <string_view>

namespace ds4n::io {
namespace {

constexpr uint64_t kJsonLimit = uint64_t{64} << 20;  // the index is ~7.5 MB, the config a few KB

Result<std::string, IoError> read_text(const std::string& path) {
  auto bytes = read_file(path, kJsonLimit);
  if (!bytes) return Result<std::string, IoError>::err(bytes.error());
  return Result<std::string, IoError>::ok(std::string(reinterpret_cast<const char*>(bytes.value().data()), bytes.value().size()));
}

}  // namespace

Result<checkpoint::Config, IoError> read_checkpoint_config(const std::string& dir) {
  using R = Result<checkpoint::Config, IoError>;
  auto text = read_text((std::filesystem::path(dir) / "config.json").string());
  if (!text) return R::err(text.error());
  auto config = checkpoint::parse_config(text.value());
  if (!config) return R::err({dir + ": " + config.error().what});
  return R::ok(config.value());
}

Result<Checkpoint, IoError> open_checkpoint(const std::string& dir) {
  using R = Result<Checkpoint, IoError>;
  const std::filesystem::path root(dir);
  auto config = read_checkpoint_config(dir);
  if (!config) return R::err(config.error());
  auto index_text = read_text((root / "model.safetensors.index.json").string());
  if (!index_text) return R::err(index_text.error());
  auto map = checkpoint::parse_weight_map(index_text.value());
  if (!map) return R::err({dir + ": " + map.error().what});

  Checkpoint c{config.value(), {}, {}, {}};
  std::vector<std::string> names;
  std::vector<safetensors::Header> headers;
  for (const auto& name : checkpoint::shard_files(map.value())) {
    const std::string path = (root / name).string();
    if (!std::filesystem::exists(path)) continue;  // not here: its tensors stay out of the index
    auto header = read_safetensors_header(path);
    if (!header) return R::err(header.error());
    auto fd = open_file(path, Access::ReadBuffered);
    if (!fd) return R::err(fd.error());
    names.push_back(name);
    headers.push_back(std::move(header).value());
    c.shards.push_back(path);
    c.fds.push_back(std::move(fd).value());
  }
  auto index = checkpoint::index_tensors(map.value(), names, headers);
  if (!index) return R::err({dir + ": " + index.error().what});
  c.index = std::move(index).value();
  return R::ok(std::move(c));
}

Result<bool, IoError> read_extent(const Checkpoint& c, const checkpoint::Extent& e, std::span<std::byte> out) {
  if (e.shard >= c.fds.size() || out.size() != e.bytes) return Result<bool, IoError>::err({"read_extent: no such shard, or a buffer of the wrong size"});
  return pread_exact(c.fds[e.shard], out, e.offset);
}

}  // namespace ds4n::io
