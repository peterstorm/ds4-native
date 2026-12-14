#include "core/engram.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>

#include "core/det_math.hpp"
#include "core/mx_reference.hpp"
#include "core/reduce.hpp"
#include "core/safetensors.hpp"

namespace ds4n::engram {
namespace {

/** Tensor `name` of a layout file, of `dtype` and `shape`, as its little-endian integers. */
template <class T>
Result<std::vector<T>, LayoutError> layout_array(const safetensors::Header& h, std::span<const std::byte> file, const char* name,
                                                 safetensors::Dtype dtype, std::span<const uint64_t> shape) {
  using R = Result<std::vector<T>, LayoutError>;
  auto t = safetensors::expect(h, name, dtype, shape);
  if (!t) return R::err({"Engram layout file: " + t.error().what});
  const safetensors::Tensor& tensor = *t.value();
  if (tensor.offset > file.size() || tensor.bytes > file.size() - tensor.offset)
    return R::err({std::string("Engram layout file: ") + name + " runs past the file"});
  std::vector<T> out(tensor.bytes / sizeof(T));
  std::memcpy(out.data(), file.data() + tensor.offset, tensor.bytes);
  return R::ok(std::move(out));
}

std::optional<uint32_t> metadata_u32(const safetensors::Header& h, const char* key) {
  const auto it = h.metadata.find(key);
  if (it == h.metadata.end()) return std::nullopt;
  const std::string& s = it->second;
  uint32_t v = 0;
  const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
  if (ec != std::errc{} || end != s.data() + s.size()) return std::nullopt;
  return v;
}

/** `v` as unsigned values, or nothing when one is not positive (`zero_ok`: or zero). */
template <class U, class S>
std::optional<std::vector<U>> non_negative(const std::vector<S>& v, bool zero_ok) {
  std::vector<U> out;
  out.reserve(v.size());
  for (S x : v) {
    if (x < 0 || (x == 0 && !zero_ok)) return std::nullopt;
    out.push_back(static_cast<U>(x));
  }
  return out;
}

}  // namespace

Result<Layout, LayoutError> make_layout(std::vector<uint32_t> token_map, uint32_t compressed_vocab, uint32_t pad_id,
                                        std::span<const uint32_t> primes, std::span<const uint64_t> multipliers,
                                        std::span<const uint64_t> rows) {
  using R = Result<Layout, LayoutError>;
  if (primes.size() != size_t{kLayers} * kCols || multipliers.size() != size_t{kLayers} * kNgram || rows.size() != kLayers)
    return R::err({"Engram metadata has the wrong number of primes, multipliers or tables"});
  if (compressed_vocab == 0 || pad_id >= compressed_vocab) return R::err({"pad id outside the compressed vocabulary"});
  for (uint32_t id : token_map)
    if (id >= compressed_vocab) return R::err({"token map points outside the compressed vocabulary"});
  Layout l{std::move(token_map), compressed_vocab, pad_id, {}, {}, {}};
  for (int layer = 0; layer < kLayers; layer++) {
    uint64_t total = 0;
    for (int c = 0; c < kCols; c++) {
      const uint32_t p = primes[layer * kCols + c];
      if (p < 2) return R::err({"bucket modulus below 2"});
      l.primes[layer][c] = p;
      total += p;
    }
    if (total != rows[layer]) return R::err({"bucket ranges do not tile the table"});
    l.rows[layer] = rows[layer];
    for (int i = 0; i < kNgram; i++) {
      const uint64_t m = multipliers[layer * kNgram + i];
      // Odd, and small enough that id * m cannot overflow int64 (as the reference bounds them).
      if (!(m & 1) || m > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / compressed_vocab)
        return R::err({"hash multiplier out of range"});
      l.multipliers[layer][i] = m;
    }
  }
  return R::ok(std::move(l));
}

Result<LayoutFile, LayoutError> parse_layout_file(std::span<const std::byte> file) {
  using R = Result<LayoutFile, LayoutError>;
  auto parsed = safetensors::parse_header(file);
  if (!parsed) {
    if (const auto* m = std::get_if<safetensors::Malformed>(&parsed.error())) return R::err({"Engram layout file: " + m->what});
    return R::err({"Engram layout file: truncated"});
  }
  const safetensors::Header& h = parsed.value();
  const auto meta = [&](const char* key) {
    const auto it = h.metadata.find(key);
    return it == h.metadata.end() ? std::string_view{} : std::string_view(it->second);
  };
  if (meta("format") != kLayoutFormat) return R::err({"not an Engram layout file (format)"});
  if (meta("encoding") != kRowEncoding) return R::err({"Engram layout file: unexpected row encoding"});
  const std::string source(meta("source"));
  if (source.find('@') == std::string::npos) return R::err({"Engram layout file: no source REPO@REVISION"});
  const auto vocab = metadata_u32(h, "compressed_vocab_size");
  const auto pad = metadata_u32(h, "pad_id");
  if (!vocab || !pad) return R::err({"Engram layout file: compressed_vocab_size or pad_id missing"});

  const auto tm = h.tensors.find("token_map");
  if (tm == h.tensors.end() || tm->second.shape.size() != 1) return R::err({"Engram layout file: no token_map of one dimension"});
  using D = safetensors::Dtype;
  const uint64_t s_vocab[1] = {tm->second.shape[0]}, s_two[1] = {kLayers}, s_primes[2] = {kLayers, kCols},
                 s_mult[2] = {kLayers, kNgram};
  auto token_map = layout_array<int32_t>(h, file, "token_map", D::I32, s_vocab);
  if (!token_map) return R::err(token_map.error());
  auto layer_ids = layout_array<int32_t>(h, file, "layer_ids", D::I32, s_two);
  if (!layer_ids) return R::err(layer_ids.error());
  auto primes = layout_array<int32_t>(h, file, "primes", D::I32, s_primes);
  if (!primes) return R::err(primes.error());
  auto multipliers = layout_array<int64_t>(h, file, "multipliers", D::I64, s_mult);
  if (!multipliers) return R::err(multipliers.error());
  auto rows = layout_array<int64_t>(h, file, "rows", D::I64, s_two);
  if (!rows) return R::err(rows.error());
  if (layer_ids.value() != std::vector<int32_t>{1, 14}) return R::err({"Engram layout file: layers are not 1 and 14"});

  auto map = non_negative<uint32_t>(token_map.value(), true);
  const auto p = non_negative<uint32_t>(primes.value(), false);
  const auto m = non_negative<uint64_t>(multipliers.value(), false);
  const auto r = non_negative<uint64_t>(rows.value(), false);
  if (!map || !p || !m || !r) return R::err({"Engram layout file: a negative token id, or a prime, multiplier or row count not positive"});
  auto layout = make_layout(std::move(*map), *vocab, *pad, *p, *m, *r);
  if (!layout) return R::err(layout.error());
  return R::ok(LayoutFile{std::move(layout).value(), source});
}

Result<Step, LayoutError> hash_token(const Layout& l, const History& h, uint32_t token, bool alive) {
  using R = Result<Step, LayoutError>;
  if (token >= l.token_map.size()) return R::err({"token id outside the vocabulary"});
  const int32_t current = alive ? static_cast<int32_t>(l.token_map[token]) : kDead;
  uint64_t ids[kNgram];
  bool blocked = false;
  for (int j = 0; j < kNgram; j++) {
    const int32_t id = j == 0 ? current : h.tail[j - 1];
    blocked = blocked || id == kDead;
    ids[j] = blocked ? l.pad_id : static_cast<uint32_t>(id);
  }
  Step s{};
  for (int layer = 0; layer < kLayers; layer++) {
    uint64_t hash = ids[0] * l.multipliers[layer][0];
    uint64_t offset = 0;
    for (int j = 1; j < kNgram; j++) {
      hash ^= ids[j] * l.multipliers[layer][j];
      for (int head = 0; head < kHeads; head++) {
        const int col = (j - 1) * kHeads + head;
        s.rows[layer][col] = static_cast<uint32_t>(hash % l.primes[layer][col] + offset);
        offset += l.primes[layer][col];
      }
    }
  }
  s.next.tail = {current, h.tail[0], h.tail[1]};
  return R::ok(s);
}

Result<History, LayoutError> history_at(const Layout& l, std::span<const int32_t> tokens, size_t p) {
  using R = Result<History, LayoutError>;
  if (p > tokens.size()) return R::err({"the History's position is past the tokens"});
  History h;
  for (size_t i = p - std::min<size_t>(p, kNgram - 1); i < p; i++) {
    if (tokens[i] < 0) return R::err({"token id outside the vocabulary"});
    auto step = hash_token(l, h, static_cast<uint32_t>(tokens[i]), true);
    if (!step) return R::err(step.error());
    h = step.value().next;
  }
  return R::ok(h);
}

std::array<float, kRowValues> decode_row(std::span<const std::byte, kRowBytes> row) {
  std::array<float, kRowValues> out{};
  for (int i = 0; i < kRowValues; i++) {
    const float v = mx::e4m3_value(std::to_integer<uint8_t>(row[i]));
    const float s = mx::e8m0_value(std::to_integer<uint8_t>(row[kRowValues + i / 32]));
    out[i] = mx::round_bf16(v * s);
  }
  return out;
}

std::vector<uint32_t> first_occurrence(std::span<const uint32_t> ids) {
  std::vector<std::pair<uint32_t, uint32_t>> by_row(ids.size());  // (row, position), sorted: a row's positions ascending
  for (size_t k = 0; k < ids.size(); k++) by_row[k] = {ids[k], static_cast<uint32_t>(k)};
  std::sort(by_row.begin(), by_row.end());
  std::vector<uint32_t> first(ids.size());
  for (size_t i = 0; i < by_row.size(); i++)
    first[by_row[i].second] = i > 0 && by_row[i - 1].first == by_row[i].first ? first[by_row[i - 1].second] : by_row[i].second;
  return first;
}

namespace {

constexpr size_t kThreads = 256;  // cuda::engram_gate block

/** cuda::engram_gate's sum: thread t FMA-accumulates a(i) * b(i) for i = t, t + 256, ..., then the halving tree. */
template <class A, class B>
float kernel_dot(size_t n, A a, B b) {
  std::array<float, kThreads> part{};
  for (size_t t = 0; t < kThreads; t++)
    for (size_t i = t; i < n; i += kThreads) part[t] = std::fma(a(i), b(i), part[t]);
  return reduce::halving_tree_sum(part);
}

float sigmoid(float v) { return 1.0f / (1.0f + det::exp(-v)); }

}  // namespace

std::vector<float> apply(std::span<const float> h, std::span<const float> kv, std::span<const float> q_weight,
                         std::span<const float> k_weight, float eps) {
  constexpr float kDimScale = 0.013975424859373685f;  // 5120^-0.5, the reference's Python float rounded to FP32
  const std::span<const float> value = kv.subspan(static_cast<size_t>(kCopies) * kDim, kDim);
  std::vector<float> out(h.size());
  for (size_t j = 0; j < kCopies; j++) {
    const auto hj = h.subspan(j * kDim, kDim), key = kv.subspan(j * kDim, kDim);
    const auto qw = q_weight.subspan(j * kDim, kDim), kw = k_weight.subspan(j * kDim, kDim);
    const float hh = kernel_dot(kDim, [&](size_t i) { return hj[i]; }, [&](size_t i) { return hj[i]; });
    const float kk = kernel_dot(kDim, [&](size_t i) { return key[i]; }, [&](size_t i) { return key[i]; });
    const float hwk =
        kernel_dot(kDim, [&](size_t i) { return hj[i] * (qw[i] * kw[i]); }, [&](size_t i) { return key[i]; });
    const float rstd = det::rsqrt(hh / static_cast<float>(kDim) + eps) * det::rsqrt(kk / static_cast<float>(kDim) + eps);
    const float dot = hwk * rstd * kDimScale;
    const float gate = sigmoid(std::copysign(det::sqrt(std::max(std::fabs(dot), kClamp)), dot));
    for (size_t i = 0; i < kDim; i++) out[j * kDim + i] = mx::round_bf16(hj[i] + gate * value[i]);
  }
  return out;
}

}  // namespace ds4n::engram
