#pragma once
// The Checkpoint (pure): DeepSeek's released safetensors -- config.json, model.safetensors.index.json
// and the shards -- read as the engine's source, with no conversion in between. What this decides:
// which config facts the engine takes, where each tensor lies across the shards (checked against its
// dtype and shape), and the two byte-exact repackings the engine's own formats need:
//   - a released MXFP4 matrix (I8 codes, two E2M1 values a byte, low nibble first, beside an E8M0
//     scale per 32) into GGML MXFP4 blocks (the scale, then 16 bytes holding values i and i + 16), the
//     form store::build_record tiles; the values and scales are untouched;
//   - an Engram table's released rows (256 E4M3 bytes in one tensor, their 8 E8M0 scales in another)
//     into the engine's 264-byte rows, the weights then the scales.
// Reading the files is io/checkpoint's.
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/result.hpp"
#include "core/safetensors.hpp"

namespace ds4n::checkpoint {

struct Error {
  std::string what;
};

/** What the engine takes from config.json; parse_config refuses any checkpoint but DeepSeek-V4.1's. */
struct Config {
  int32_t eos_token_id;
};
Result<Config, Error> parse_config(std::string_view json);

/** model.safetensors.index.json's weight_map: tensor name -> shard file name (no directory part). */
using WeightMap = std::map<std::string, std::string, std::less<>>;
Result<WeightMap, Error> parse_weight_map(std::string_view json);

/** The shard files a weight map names, sorted and each once. */
std::vector<std::string> shard_files(const WeightMap& map);

/** One tensor of the Checkpoint: the shard holding it (an index into the opened shards) and where. */
struct Located {
  uint32_t shard;
  safetensors::Tensor tensor;
};
using TensorIndex = std::map<std::string, Located, std::less<>>;

/**
 * Every tensor of the opened shards (`names[i]` is shard i's file name, `headers[i]` its header). The
 * weight map must place each one in the shard that holds it, and no tensor may be in two shards. A
 * shard the map names but that was not opened leaves its tensors out: a partial Checkpoint indexes
 * what it has.
 */
Result<TensorIndex, Error> index_tensors(const WeightMap& map, std::span<const std::string> names,
                                         std::span<const safetensors::Header> headers);

/** A contiguous byte range in one opened shard. */
struct Extent {
  uint32_t shard;
  uint64_t offset;  // absolute in the shard file
  uint64_t bytes;
};

/** Tensor `name`, required to have `dtype` and `shape`. */
Result<Extent, Error> locate(const TensorIndex& index, std::string_view name, safetensors::Dtype dtype,
                             std::span<const uint64_t> shape);

/** A released MXFP4 matrix: its codes (I8, rows x k/2) and its scales (E8M0, rows x k/32). */
struct Mxfp4Matrix {
  Extent codes, scales;
};

/** Bytes of a GGML MXFP4 block: an E8M0 scale and 32 E2M1 values. */
inline constexpr uint64_t kGgmlBlockBytes = 17;

/**
 * A released MXFP4 matrix of `rows` x `k` values as GGML MXFP4 blocks (rows x k/32 x 17 bytes, row
 * major). Refused: sizes that are not rows x k/2 codes and rows x k/32 scales, k not a multiple of 32,
 * and a NaN scale (0xFF), which no GGML block can carry.
 */
Result<std::vector<std::byte>, Error> mxfp4_blocks(std::span<const std::byte> codes, std::span<const std::byte> scales,
                                                   uint64_t rows, uint64_t k);

/** Bytes of one Engram row: 256 E4M3 values, then their 8 E8M0 scales. */
inline constexpr uint64_t kEngramRowBytes = 264;

/**
 * Released Engram rows as the engine's 264-byte rows: row r is weights[r * 256, +256) then
 * scales[r * 8, +8). Refused: sizes that do not give one row count, an E4M3 NaN (0x7F or 0xFF) and an
 * E8M0 NaN (0xFF).
 */
Result<std::vector<std::byte>, Error> engram_rows(std::span<const std::byte> weights, std::span<const std::byte> scales);

/** Model layers holding the Engram tables: table 0 is layer 1's, table 1 layer 14's. */
inline constexpr std::array<int, 2> kEngramLayers{1, 14};

/** Where one Engram table lies: its weights (rows x 256 E4M3) and its scales (rows x 8 E8M0). */
struct EngramTable {
  Extent weights, scales;
  uint64_t rows;
};

/** Engram table `table` (0 or 1), checked against its dtypes and a shared row count. */
Result<EngramTable, Error> engram_table(const TensorIndex& index, int table);

}  // namespace ds4n::checkpoint
