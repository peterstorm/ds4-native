#include "core/store_layout.hpp"

#include <cstring>

#include "core/mx_tiles.hpp"

namespace ds4n::store {
namespace {

constexpr char kMagic[8] = {'D', 'S', '4', 'N', 'E', 'X', 'P', '1'};
/** Expert `id`'s released matrix `part` (w1 gate, w3 up, w2 down) of `rows` x `k` values. */
Result<checkpoint::Mxfp4Matrix, LayoutError> released_matrix(const checkpoint::TensorIndex& index, ExpertId id, const char* part,
                                                            uint64_t rows, uint64_t k) {
  using R = Result<checkpoint::Mxfp4Matrix, LayoutError>;
  const std::string base = "layers." + std::to_string(id.layer) + ".ffn.experts." + std::to_string(id.expert) + "." + part + ".";
  const uint64_t codes_shape[2] = {rows, k / 2}, scales_shape[2] = {rows, k / kBlockValues};
  auto codes = checkpoint::locate(index, base + "weight", safetensors::Dtype::I8, codes_shape);
  if (!codes) return R::err({codes.error().what});
  auto scales = checkpoint::locate(index, base + "scale", safetensors::Dtype::F8_E8M0, scales_shape);
  if (!scales) return R::err({scales.error().what});
  return R::ok(checkpoint::Mxfp4Matrix{codes.value(), scales.value()});
}

template <class T>
void put(std::vector<std::byte>& out, size_t& at, T v) {
  std::memcpy(out.data() + at, &v, sizeof v);
  at += sizeof v;
}

template <class T>
T get(std::span<const std::byte> in, size_t& at) {
  T v;
  std::memcpy(&v, in.data() + at, sizeof v);
  at += sizeof v;
  return v;
}

}  // namespace

uint64_t record_offset(ExpertId id) {
  return kHeaderBytes + (uint64_t{id.layer} * kExperts + id.expert) * kRecordStride;
}

uint64_t half_offset(ExpertId id, uint32_t half) { return record_offset(id) + uint64_t{half} * kHalfStride; }

Result<ExpertSource, LayoutError> expert_source(const checkpoint::TensorIndex& index, ExpertId id) {
  using R = Result<ExpertSource, LayoutError>;
  if (id.layer >= kLayers || id.expert >= kExperts) return R::err({"expert id out of range"});
  auto gate = released_matrix(index, id, "w1", kIntermediate, kHidden);
  if (!gate) return R::err(gate.error());
  auto up = released_matrix(index, id, "w3", kIntermediate, kHidden);
  if (!up) return R::err(up.error());
  auto down = released_matrix(index, id, "w2", kHidden, kIntermediate);
  if (!down) return R::err(down.error());
  return R::ok(ExpertSource{gate.value(), up.value(), down.value()});
}

Result<std::vector<std::byte>, LayoutError> released_record(const ReleasedExpert& e) {
  using R = Result<std::vector<std::byte>, LayoutError>;
  auto gate = checkpoint::mxfp4_blocks(e.gate_codes, e.gate_scales, kIntermediate, kHidden);
  if (!gate) return R::err({"gate: " + gate.error().what});
  auto up = checkpoint::mxfp4_blocks(e.up_codes, e.up_scales, kIntermediate, kHidden);
  if (!up) return R::err({"up: " + up.error().what});
  auto down = checkpoint::mxfp4_blocks(e.down_codes, e.down_scales, kHidden, kIntermediate);
  if (!down) return R::err({"down: " + down.error().what});
  return build_record(gate.value(), up.value(), down.value());
}

Result<std::vector<std::byte>, LayoutError> build_record(std::span<const std::byte> gate,
                                                        std::span<const std::byte> up,
                                                        std::span<const std::byte> down) {
  using R = Result<std::vector<std::byte>, LayoutError>;
  if (gate.size() != kMatrixBytes || up.size() != kMatrixBytes || down.size() != kMatrixBytes)
    return R::err({"source matrix size mismatch"});
  std::vector<std::byte> record(kRecordStride);  // zero-initialized padding
  std::vector<std::byte> down_half(kHalfPartBytes);
  for (uint32_t h = 0; h < kHalves; h++) {
    std::byte* half = record.data() + h * kHalfStride;
    for (uint64_t row = 0; row < kHidden; row++)
      std::memcpy(down_half.data() + row * kHalfDownRowBytes,
                  down.data() + row * kDownRowBytes + h * kHalfDownRowBytes, kHalfDownRowBytes);
    const std::span<const std::byte> parts[3] = {gate.subspan(h * kHalfPartBytes, kHalfPartBytes),
                                                 up.subspan(h * kHalfPartBytes, kHalfPartBytes), down_half};
    const uint64_t rows[3] = {kHalfRows, kHalfRows, kHidden};
    const uint64_t blocks[3] = {kGateBlocks, kGateBlocks, kHalfDownBlocks};
    for (int p = 0; p < 3; p++) {
      auto tiled = mx::tile_matrix(parts[p], rows[p], blocks[p]);
      if (!tiled) return R::err({tiled.error().what});
      std::memcpy(half + p * kHalfPartBytes, tiled.value().data(), kHalfPartBytes);
    }
  }
  return R::ok(std::move(record));
}

StoreHeader current_header(std::string source_revision) {
  return StoreHeader{kLayoutVersion, kLayers, kExperts, kHalves, kHalfStride, kRecordStride, kHeaderBytes,
                     std::move(source_revision)};
}

std::vector<std::byte> encode_header(const StoreHeader& h) {
  std::vector<std::byte> out(kHeaderBytes);
  size_t at = 0;
  std::memcpy(out.data(), kMagic, sizeof kMagic);
  at += sizeof kMagic;
  put(out, at, h.layout_version);
  put(out, at, h.layers);
  put(out, at, h.experts);
  put(out, at, h.halves);
  put(out, at, h.half_stride);
  put(out, at, h.record_stride);
  put(out, at, h.header_bytes);
  put(out, at, static_cast<uint32_t>(h.source_revision.size()));
  std::memcpy(out.data() + at, h.source_revision.data(), h.source_revision.size());
  return out;
}

Result<StoreHeader, LayoutError> decode_header(std::span<const std::byte> in) {
  using R = Result<StoreHeader, LayoutError>;
  if (in.size() < 64) return R::err({"store header truncated"});
  if (std::memcmp(in.data(), kMagic, sizeof kMagic) != 0) return R::err({"not a ds4-native expert store"});
  size_t at = sizeof kMagic;
  StoreHeader h;
  h.layout_version = get<uint32_t>(in, at);
  h.layers = get<uint32_t>(in, at);
  h.experts = get<uint32_t>(in, at);
  h.halves = get<uint32_t>(in, at);
  h.half_stride = get<uint64_t>(in, at);
  h.record_stride = get<uint64_t>(in, at);
  h.header_bytes = get<uint64_t>(in, at);
  const auto n = get<uint32_t>(in, at);
  if (n > 256 || at + n > in.size()) return R::err({"store header revision field corrupt"});
  h.source_revision.assign(reinterpret_cast<const char*>(in.data() + at), n);
  const StoreHeader expect = current_header(h.source_revision);
  if (h.layout_version != expect.layout_version || h.layers != expect.layers || h.experts != expect.experts ||
      h.halves != expect.halves || h.half_stride != expect.half_stride || h.record_stride != expect.record_stride ||
      h.header_bytes != expect.header_bytes)
    return R::err({"store layout does not match this build (re-convert the store)"});
  return R::ok(std::move(h));
}

}  // namespace ds4n::store
