// Standalone SAE inference knows where the ESM-C tower stops. Copy the required
// int8 matrices straight to their resident slots instead of staging whole shards.
#pragma once
#include "../esmc.cuh"
#include <atomic>

namespace sae {
struct Read {
  int file;
  size_t offset, bytes;
  unsigned char* dest;
};

// Independent preads into bounded pinned buffers. Only the thread that issued
// a copy waits for it, so other readers can keep filling the device queue.
inline void copyRanges(const Segment& s, std::vector<Read>& jobs, unsigned char* stage, int readers, size_t piece) {
  std::sort(jobs.begin(), jobs.end(), [](const Read& a, const Read& b) {
    return std::tie(a.file, a.offset) < std::tie(b.file, b.offset);
  });
  int device;
  CK(cudaGetDevice(&device));
  std::atomic<size_t> next{0};
  auto worker = [&](int t) {
    CK(cudaSetDevice(device));
    auto* buf = stage + t * piece;
    int file = -1, fd = -1;
    for (size_t j = next++; j < jobs.size(); j = next++) {
      const auto& job = jobs[j];
      if (file != job.file) {
        if (fd >= 0) close(fd);
        file = job.file;
        fd = open(Model::shardPath(s, s.files[file]).c_str(), O_RDONLY);
      }
      for (size_t off = 0; off < job.bytes;) {
        ssize_t n = pread(fd, buf, std::min(piece, job.bytes - off), job.offset + off);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { fprintf(stderr, "cf-plm: cannot read %s\n", s.files[file].c_str()); lfExit(1); }
        CK(cudaMemcpyAsync(job.dest + off, buf, n, cudaMemcpyHostToDevice, cudaStreamPerThread));
        CK(cudaStreamSynchronize(cudaStreamPerThread));
        off += n;
      }
    }
    if (fd >= 0) close(fd);
  };
  std::vector<std::thread> pool;
  pool.reserve(readers - 1);
  for (int t = 1; t < readers; ++t) {
    try { pool.emplace_back(worker, t); }
    catch (const std::system_error&) { break; }  // use the available threads
  }
  worker(0);
  for (auto& th : pool) th.join();
}

inline bool uploadTower(int layer, int layers) {
  if (M.segs.size() != 1) return false;
  Segment& s = M.segs.front();
  if (!s.bundle || !s.residentBytes || !s.srcRecs.empty() || !s.parts.empty() ||
      s.deviceBytes > (16 << 20) || s.recs.empty() || s.recs.size() > 65535)
    return false;

  // The small tensors (embedding and norms) still use the shared GPU decoder.
  // Leave other bundle layouts to the normal loader.
  std::vector<BDecode> table;
  size_t bytes = 0;
  for (const auto& b : s.recs) {
    if (b.first || (b.kind != 0 && b.kind != 1 && b.kind != 6 && b.kind != 7)) return false;
    size_t n = b.elements * (b.kind == 0 ? 4 : b.kind == 6 ? 1 : 2);
    table.push_back({bytes, b.dst, b.elements, bytes + n, 0, b.rows, b.kind, b.block, b.rowBlocks});
    bytes += n + (b.kind == 6 ? residentScaleBytes(b) : 0);
  }
  const bool large = s.residentBytes > (1ull << 30) && layer > 0;
  const size_t piece = large ? 4 << 20 : 1 << 20;
  const int readers = std::clamp((int)std::thread::hardware_concurrency(), 1, large ? 8 : 4);
  unsigned char* stage;
  if (lfMallocHost(&stage, readers * piece) != cudaSuccess) { cudaGetLastError(); return false; }

  // Keep the original allocation and offsets so the tower sees the same memory
  // budget when deciding on FP8. State L consumes blocks 0 through L-1.
  CK(devMalloc(&s.device, s.deviceBytes));
  CK(devMalloc(&s.resident, s.residentBytes));
  std::set<int> unused;
  for (int l = layer; l < layers; ++l)
    for (const char* name : {"qkv", "attn_out", "fc1", "fc2"}) {
      auto key = towerKey("blocks/" + std::to_string(l) + "/" + name + "/weights");
      if (M.isResident(key)) unused.insert(M.at(key).rec);
    }
  std::vector<Read> jobs;
  for (int i = 0; i < (int)s.residentRecs.size(); ++i) {
    if (unused.count(i)) continue;
    const auto& r = s.residentRecs[i];
    jobs.push_back({r.b.file, r.b.byteOffset, r.b.elements, s.resident + r.codes});
    jobs.push_back({r.b.file, r.b.scaleOffset, residentScaleBytes(r.b), s.resident + r.scales});
  }
  unsigned char* raw;
  CK(devMalloc(&raw, bytes));
  for (size_t i = 0; i < s.recs.size(); ++i) {
    const auto& b = s.recs[i];
    const auto& d = table[i];
    jobs.push_back({b.file, b.byteOffset, d.scale - d.src, raw + d.src});
    if (b.kind == 6) jobs.push_back({b.file, b.scaleOffset, residentScaleBytes(b), raw + d.scale});
  }
  copyRanges(s, jobs, stage, readers, piece);
  CK(lfFreeHost(stage));
  BDecode* dt;
  CK(devMalloc(&dt, table.size() * sizeof(BDecode)));
  CK(cudaMemcpy(dt, table.data(), table.size() * sizeof(BDecode), cudaMemcpyHostToDevice));
  bundleDecodeK<<<dim3(16, (unsigned)table.size()), 256, 0, STREAM>>>(raw, dt, s.device);
  CK(lfFree(dt));
  CK(lfFree(raw));
  return true;
}
}  // namespace sae
