#pragma once
// Imperative shell: a Checkpoint directory (DeepSeek's released safetensors) opened for reading --
// config.json, model.safetensors.index.json, and the header of every shard the index names that is
// in the directory. A shard that is not there leaves its tensors out, so a partial Checkpoint (a
// download in progress, a sample, one pruned to what serving reads) opens with what it has; whoever
// needs a tensor finds it missing in the index (core/checkpoint).
#include <string>
#include <vector>

#include "core/checkpoint.hpp"
#include "core/result.hpp"
#include "io/file.hpp"

namespace ds4n::io {

struct Checkpoint {
  checkpoint::Config config;
  checkpoint::TensorIndex index;    // Located::shard indexes shards and fds
  std::vector<std::string> shards;  // paths of the shards opened
  std::vector<Fd> fds;              // one buffered descriptor each
};

Result<Checkpoint, IoError> open_checkpoint(const std::string& dir);

/** Only the Checkpoint's config.json, parsed (no shard is opened). */
Result<checkpoint::Config, IoError> read_checkpoint_config(const std::string& dir);

/** An extent of an opened shard. */
Result<bool, IoError> read_extent(const Checkpoint& c, const checkpoint::Extent& e, std::span<std::byte> out);

}  // namespace ds4n::io
