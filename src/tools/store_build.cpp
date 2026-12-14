// ds4n-store-build: build the ds4-native Expert store from a Checkpoint (DeepSeek's released
// safetensors), or verify an existing store against one.
//
//   ds4n-store-build --out STORE --source-revision REPO@REV [--layers A-B] [--threads N] CHECKPOINT
//   ds4n-store-build --out STORE --verify [--layers A-B] [--threads N] CHECKPOINT
//
// Each Expert's released matrices (I8 codes beside E8M0 scales) are repacked into GGML MXFP4 blocks
// and tiled into its record (store::released_record). A layer is built only when every one of its
// Experts is in the shards present, so a partial download (or one whose built layers' shards were
// deleted) builds what it can. A new store file is sized to the full layout up front (sparse) and
// its header names the Checkpoint's revision; an existing one is written into only when its header
// names the same revision. Records are written with O_DIRECT.
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "core/store_layout.hpp"
#include "io/checkpoint.hpp"
#include "io/file.hpp"

using namespace ds4n;

namespace {

struct Args {
  std::string out, checkpoint, revision;
  uint32_t first = 0, last = store::kLayers - 1;
  unsigned threads = 8;
  bool verify = false;
};

bool parse_args(int argc, char** argv, Args& a) {
  for (int i = 1; i < argc; i++) {
    const std::string s = argv[i];
    if (s == "--out" && i + 1 < argc) a.out = argv[++i];
    else if (s == "--source-revision" && i + 1 < argc) a.revision = argv[++i];
    else if (s == "--threads" && i + 1 < argc) a.threads = static_cast<unsigned>(std::stoul(argv[++i]));
    else if (s == "--verify") a.verify = true;
    else if (s == "--layers" && i + 1 < argc) {
      const std::string r = argv[++i];
      const auto dash = r.find('-');
      a.first = static_cast<uint32_t>(std::stoul(r.substr(0, dash)));
      a.last = dash == std::string::npos ? a.first : static_cast<uint32_t>(std::stoul(r.substr(dash + 1)));
    } else if (a.checkpoint.empty() && !s.starts_with("--")) a.checkpoint = s;
    else return false;
  }
  // A build names what it was built from; a verify reads the store's header instead.
  return !a.out.empty() && !a.checkpoint.empty() && (a.verify || !a.revision.empty()) && a.first <= a.last &&
         a.last < store::kLayers && a.threads > 0;
}

[[noreturn]] void die(const std::string& msg) {
  std::fprintf(stderr, "ds4n-store-build: %s\n", msg.c_str());
  std::exit(1);
}

/** Every Expert of `layer` in the shards present (one layer's tensors can span two shards). */
bool layer_present(const checkpoint::TensorIndex& index, uint32_t layer) {
  for (uint32_t e = 0; e < store::kExperts; e++)
    if (!store::expert_source(index, {layer, e})) return false;
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  Args args;
  if (!parse_args(argc, argv, args))
    die("usage: ds4n-store-build --out STORE (--source-revision REPO@REV | --verify) [--layers A-B] [--threads N] CHECKPOINT");

  auto opened = io::open_checkpoint(args.checkpoint);
  if (!opened) die(opened.error().what);
  const io::Checkpoint& ckpt = opened.value();

  std::vector<uint32_t> layers;
  for (uint32_t l = args.first; l <= args.last; l++)
    if (layer_present(ckpt.index, l)) layers.push_back(l);
    else std::fprintf(stderr, "layer %u: not all its Experts are in the shards present, skipped\n", l);
  if (layers.empty()) die("no complete layers in the Checkpoint");

  const bool existing = std::filesystem::exists(args.out);
  if (args.verify && !existing) die(args.out + ": no store to verify");
  auto out = io::open_file(args.out, args.verify ? io::Access::ReadDirect : io::Access::WriteDirect);
  if (!out) die(out.error().what);
  if (existing) {
    io::AlignedBuffer hb(store::kHeaderBytes);
    if (auto r = io::pread_exact(out.value(), hb.span(), 0); !r) die(r.error().what);
    auto h = store::decode_header(hb.span());
    if (!h) die(args.out + ": " + h.error().what);
    if (!args.verify && h.value().source_revision != args.revision)
      die(args.out + " was built from " + h.value().source_revision + ", not " + args.revision + ": a store holds one Checkpoint");
  } else {
    if (::ftruncate(out.value().get(), static_cast<off_t>(store::kStoreBytes)) != 0) die("ftruncate store");
    const auto header = store::encode_header(store::current_header(args.revision));
    io::AlignedBuffer hb(header.size());
    std::memcpy(hb.data(), header.data(), header.size());
    if (auto w = io::pwrite_exact(out.value(), hb.span(), 0); !w) die(w.error().what);
  }

  const uint64_t total = layers.size() * uint64_t{store::kExperts};
  std::atomic<uint64_t> next{0}, done{0}, mismatches{0};
  std::atomic<bool> failed{false};
  const auto t0 = std::chrono::steady_clock::now();
  const auto fail = [&](const std::string& what) {
    std::fprintf(stderr, "%s\n", what.c_str());
    failed = true;
  };
  auto worker = [&] {
    std::vector<std::byte> bufs[6];
    io::AlignedBuffer record(store::kRecordStride);
    for (uint64_t i = next++; i < total && !failed; i = next++) {
      const store::ExpertId id{layers[i / store::kExperts], static_cast<uint32_t>(i % store::kExperts)};
      const auto src = store::expert_source(ckpt.index, id).value();
      const checkpoint::Extent extents[6] = {src.gate.codes, src.gate.scales, src.up.codes,
                                             src.up.scales,  src.down.codes,  src.down.scales};
      for (int k = 0; k < 6; k++) {
        bufs[k].resize(extents[k].bytes);
        if (auto r = io::read_extent(ckpt, extents[k], bufs[k]); !r) return fail(r.error().what);
      }
      auto built = store::released_record({bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5]});
      if (!built)
        return fail("layer " + std::to_string(id.layer) + " Expert " + std::to_string(id.expert) + ": " + built.error().what);
      const uint64_t off = store::record_offset(id);
      if (args.verify) {
        if (auto r = io::pread_exact(out.value(), record.span(), off); !r) return fail(r.error().what);
        if (std::memcmp(record.data(), built.value().data(), store::kRecordStride) != 0 && mismatches++ < 8)
          std::fprintf(stderr, "  mismatch: layer %u Expert %u\n", id.layer, id.expert);
      } else {
        std::memcpy(record.data(), built.value().data(), store::kRecordStride);
        if (auto w = io::pwrite_exact(out.value(), record.span(), off); !w) return fail(w.error().what);
      }
      if (++done % store::kExperts == 0) std::fprintf(stderr, "  %lu / %lu Experts\n", done.load(), total);
    }
  };
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < args.threads; t++) pool.emplace_back(worker);
  for (auto& t : pool) t.join();
  if (failed) die(args.verify ? "verification failed" : "build failed");
  if (!args.verify)
    if (auto s = io::sync_data(out.value()); !s) die(s.error().what);
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("%s %lu Experts (layers", args.verify ? "verified" : "wrote", total);
  for (uint32_t l : layers) std::printf(" %u", l);
  std::printf(") in %.1f s, %.2f GB/s source%s\n", secs, total * 3.0 * store::kMatrixBytes / secs / 1e9,
              args.verify ? (mismatches ? ", MISMATCHES FOUND" : ", all records identical") : "");
  if (args.verify && mismatches) {
    std::printf("mismatched records: %lu\n", mismatches.load());
    return 1;
  }
  return 0;
}
