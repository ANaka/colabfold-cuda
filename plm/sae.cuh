// One Biohub ESM-C SAE per cf-plm invocation. Only residue rows reach the encoder.
#pragma once
#include "../af3/src/common.cuh"
#include "../cpp/featurise/json.h"
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cub/device/device_segmented_radix_sort.cuh>
#include <future>

namespace sae {
using lf::Json;

inline void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("--sae: " + what);
}

inline const Json& field(const Json& obj, const std::string& name) {
  auto* v = obj.get(name);
  require(v, "missing " + name);
  return *v;
}

inline size_t integer(const Json& v, size_t limit, const std::string& name) {
  require(v.isNumber() && v.n >= 0 && v.n <= limit && v.n == std::floor(v.n), "invalid " + name);
  return (size_t)v.n;
}

inline Json readObject(std::ifstream& in, uint64_t bytes, const std::string& path) {
  require(bytes && bytes <= (1 << 20), "invalid JSON size in " + path);
  std::string text(bytes, ' ');
  require(bool(in.read(text.data(), bytes)), "truncated " + path);
  try {
    auto obj = lf::JsonReader(text, true).parse();
    if (!obj.isObject()) throw std::runtime_error("expected a JSON object");
    return obj;
  } catch (const std::exception& e) {
    throw std::runtime_error("--sae: " + path + ": " + e.what());
  }
}

// Validate even the skipped decoder. Offsets in safetensors are relative to the data area.
struct Snapshot {
  int width, features, k, layer;
  bool difference = false;
  uint64_t fingerprint = 14695981039346656037ull;
  std::ifstream shard;
  std::map<std::string, size_t> positions;

  Snapshot(const std::string& dir, int C, int last, int requested) : width(C) {
    std::string path = dir + "/config.json";
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    require(bool(f), "cannot read " + path);
    auto size = f.tellg();
    f.seekg(0);
    auto config = readObject(f, size, path);
    for (const auto& [name, v] : config.o) {
      if (name == "use_residual_update_instead_of_states") {
        require(v.kind == Json::Bool, "invalid " + name);
        difference = v.b;
      } else if (name == "model_type") require(v.isString() && v.s == "esmc_sae", "unsupported model_type");
      else if (name == "transformers_version") require(v.isString(), "invalid " + name);
      else require(name == "d_model" || name == "codebook_dim" || name == "k" || name == "available_layers",
                   "unknown config field " + name);
    }
    require(integer(field(config, "d_model"), INT_MAX, "d_model") == (size_t)C, "d_model disagrees with ESM-C tower");
    features = (int)integer(field(config, "codebook_dim"), INT_MAX, "codebook_dim");
    require(features > 0, "empty codebook_dim");
    k = (int)integer(field(config, "k"), features, "k");
    require(k > 0, "k must be positive");
    const auto& layers = field(config, "available_layers");
    require(layers.isArray() && !layers.a.empty(), "invalid available_layers");
    std::set<int> available;
    for (auto& v : layers.a)
      require(available.insert((int)integer(v, last, "available_layers")).second, "duplicate layer in available_layers");
    require(requested >= 0 || available.size() == 1, "specify --layer=K for a multi-layer snapshot");
    layer = requested < 0 ? *available.begin() : requested;
    require(available.count(layer), "--layer=" + std::to_string(layer) + " is not in available_layers");
    difference = difference && layer > 0;

    path = dir + "/layer_" + std::to_string(layer) + ".safetensors";
    shard.open(path, std::ios::binary | std::ios::ate);
    require(bool(shard), "cannot read " + path);
    const std::streamoff end = shard.tellg();
    shard.seekg(0);
    uint64_t len;
    require(end >= 8 && shard.read(reinterpret_cast<char*>(&len), 8) && len <= (uint64_t)end - 8,
            "invalid header in " + path);
    auto header = readObject(shard, len, path);
    const size_t base = 8 + len, bytes = (size_t)end - base;
    // All dimensions below are bounded by the tower width and a positive int.
    const std::map<std::string, std::vector<int>> shapes = {
      {"W_enc", {C, features}}, {"W_dec", {features, C}}, {"b_dec", {C}}, {"idf", {features}}, {"max", {features}}};
    std::vector<std::pair<size_t, size_t>> spans;
    for (const auto& [name, v] : header.o) {
      if (name == "__metadata__") {
        require(v.isObject(), "invalid __metadata__");
        for (const auto& entry : v.o) require(entry.second.isString(), "invalid __metadata__ value");
        continue;
      }
      require(shapes.count(name), "unexpected tensor " + name);
      require(field(v, "dtype").s == "F32", name + " must be F32");
      const auto& shape = field(v, "shape");
      const auto& dims = shapes.at(name);
      require(shape.isArray() && shape.a.size() == dims.size(), "wrong rank for " + name);
      size_t n = sizeof(float);
      for (size_t i = 0; i < dims.size(); ++i) {
        require(integer(shape.a[i], INT_MAX, name) == (size_t)dims[i], "wrong shape for " + name);
        n *= dims[i];
      }
      const auto& pair = field(v, "data_offsets");
      require(pair.isArray() && pair.a.size() == 2, "invalid data_offsets for " + name);
      size_t a = integer(pair.a[0], bytes, name), b = integer(pair.a[1], bytes, name);
      require(b >= a && b - a == n, "wrong byte count for " + name);
      spans.emplace_back(a, b);
      positions[name] = base + a;
    }
    for (auto name : {"W_enc", "b_dec"}) require(positions.count(name), std::string("missing ") + name);
    std::sort(spans.begin(), spans.end());
    size_t at = 0;
    for (auto [a, b] : spans) {
      require(a == at, "overlapping tensors or gap in " + path);
      at = b;
    }
    require(at == bytes, "unclaimed data in " + path);
  }

  // Mix W_enc then b_dec, independent of filenames and optional statistics.
  // All widths and staging chunks are even, so the last float has a partner.
  void mix(const float* buf, size_t n) {
    uint64_t h = fingerprint;
    for (size_t i = 0; i < n; i += 2) {
      uint64_t word;
      memcpy(&word, buf + i, sizeof(word));
      h = (h ^ word) * 1099511628211ull;
    }
    fingerprint = h;
  }

  // Read the next chunk while the previous one is copied and fingerprinted.
  // Stream order keeps the fingerprint reproducible and the event protects the
  // staging buffer until both readers have finished, including on a short read.
  bool streamMatrix(float* dest, size_t n) {
    constexpr size_t piece = 1 << 20;
    if (n <= piece) return false;
    float* stage;
    if (lfMallocHost(&stage, 2 * piece * sizeof(float)) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    struct Chunk { Snapshot* owner; float* data; size_t count; cudaEvent_t done; };
    Chunk chunks[2] = {{this, stage}, {this, stage + piece}};
    for (auto& c : chunks) CK(cudaEventCreateWithFlags(&c.done, cudaEventDisableTiming));
    for (size_t i = 0; i < n; i += piece) {
      auto& c = chunks[(i / piece) % 2];
      CK(cudaEventSynchronize(c.done));
      c.count = std::min(n - i, piece);
      if (!shard.read(reinterpret_cast<char*>(c.data), c.count * sizeof(float))) break;
      CK(cudaMemcpyAsync(dest + i, c.data, c.count * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
      CK(cudaLaunchHostFunc(cudaStreamPerThread, [](void* p) {
        auto& part = *static_cast<Chunk*>(p);
        part.owner->mix(part.data, part.count);
      }, &c));
      CK(cudaEventRecord(c.done, cudaStreamPerThread));
    }
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    for (auto& c : chunks) CK(cudaEventDestroy(c.done));
    CK(lfFreeHost(stage));
    require(bool(shard), "cannot read W_enc");
    return true;
  }

  float* upload(const std::string& name, size_t n, float* dest = nullptr) {
    if (!positions.count(name)) return nullptr;   // missing idf or max acts as one
    shard.seekg(positions.at(name));
    cudaStream_t stream = dest ? cudaStreamPerThread : STREAM;
    if (!dest) dest = scratch<float>("sae." + name, n);
    if (name == "W_enc" && streamMatrix(dest, n)) return dest;
    std::vector<float> buf(std::min<size_t>(n, 1 << 20));
    for (size_t i = 0; i < n; i += buf.size()) {
      size_t count = std::min(n - i, buf.size());
      require(bool(shard.read(reinterpret_cast<char*>(buf.data()), count * 4)), "cannot read " + name);
      if (name == "max" || name == "idf") {
        for (size_t j = 0; j < count; ++j)
          require(std::isfinite(buf[j]) && (name == "max" ? buf[j] > 0 : buf[j] >= 0), "invalid " + name);
      } else mix(buf.data(), count);
      CK(cudaMemcpyAsync(dest + i, buf.data(), count * sizeof(float), cudaMemcpyHostToDevice, stream));
      CK(cudaStreamSynchronize(stream));
    }
    return dest;
  }
};

// Center first, then sample standard deviation (correction=1), epsilon outside sqrt.
__global__ void centerK(const float* x, const float* prev, const float* bias, float* y, int C) {
  using Reduce = cub::BlockReduce<float, 256>;
  __shared__ Reduce::TempStorage tmp;
  __shared__ float mean, scale;
  const int base = blockIdx.x * C;
  float sum = 0;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    float a = x[base+c] - (prev ? prev[base+c] : 0.f);
    y[base+c] = a;
    sum += a;
  }
  sum = Reduce(tmp).Sum(sum);
  if (!threadIdx.x) mean = sum / C;
  __syncthreads();
  float ss = 0;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    float a = y[base+c] - mean;
    ss += a * a;
  }
  ss = Reduce(tmp).Sum(ss);
  if (!threadIdx.x) scale = sqrtf(ss / (C - 1)) + 1e-5f;
  __syncthreads();
  for (int c = threadIdx.x; c < C; c += blockDim.x)
    y[base+c] = (y[base+c] - mean) / scale - bias[c];
}

// Each block keeps the best k entries of a contiguous tile. A dropped entry
// already has k predecessors in its own tile, so it cannot enter the row's top k.
// Stable passes in tile order preserve the lowest feature IDs for equal keys.
constexpr int tile = 2048;
__global__ void reduceK(const float* in, const int* ids, float* out, int* order,
                        int width, int k, const float* maxima, const float* idf) {
  using Sort = cub::BlockRadixSort<float, 256, tile / 256, int>;
  __shared__ Sort::TempStorage storage;
  float keys[tile / 256];
  int indices[tile / 256];
  int row = blockIdx.y;
  #pragma unroll
  for (int j = 0; j < tile / 256; ++j) {
    int col = blockIdx.x * tile + threadIdx.x * (tile / 256) + j;
    int i = row * width + col;
    // Padding follows real zeros, including when the last tile has fewer than k entries.
    keys[j] = col < width ? fmaxf(0.f, in[i]) : 0.f;
    indices[j] = col < width ? (ids ? ids[i] : col) : 0;
  }
  Sort(storage).SortDescendingBlockedToStriped(keys, indices);
  #pragma unroll
  for (int j = 0; j < tile / 256; ++j) {
    int rank = j * 256 + threadIdx.x;
    if (rank < k) {
      int i = (row * gridDim.x + blockIdx.x) * k + rank;
      int id = indices[j];
      order[i] = id;
      out[i] = (keys[j] / (maxima ? maxima[id] : 1.f)) * (idf ? idf[id] : 1.f);
    }
  }
}

__global__ void reluK(float* scores, int* ids, int* offsets, int rows, int D) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i <= rows) offsets[i] = i * D;
  if (i < rows * D) {
    scores[i] = fmaxf(0.f, scores[i]);
    ids[i] = i % D;
  }
}

__global__ void gatherK(const float* scores, const int* ids, const float* maxima, const float* idf,
                        int* indices, float* values, int rows, int D, int k) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * k) return;
  unsigned j = (i / k) * D + i % k;
  int id = ids[j];
  indices[i] = id;
  values[i] = (scores[j] / (maxima ? maxima[id] : 1.f)) * (idf ? idf[id] : 1.f);
}

struct Encoder : Snapshot {
  using Snapshot::Snapshot;
  float *prev = nullptr, *weights = nullptr, *bias = nullptr, *maxima = nullptr, *idf = nullptr;
  std::future<void> pending;

  // State 0 arrives after the tower's FP8 decision. Allocate on the main thread,
  // then overlap the matrix upload with the first record's transformer blocks.
  void prefetch() {
    if (weights) return;
    size_t n = (size_t)width * features;
    weights = scratch<float>("sae.W_enc", n);
    // scratch uses stream-ordered allocation. Publish it before the worker can
    // write to it on its own stream, even when the pinned staging path is unavailable.
    CK(cudaStreamSynchronize(STREAM));
    int device;
    CK(cudaGetDevice(&device));
    pending = std::async([this, device, n] {
      CK(cudaSetDevice(device));
      upload("W_enc", n, weights);
    });
  }

  // esmcTower reuses the residual stream in-place. Save the predecessor before the next block.
  void remember(const float* x, size_t count) {
    prev = scratch<float>("sae.prev", count);
    CK(cudaMemcpyAsync(prev, x, count * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
  }

  std::pair<int*, float*> topK(float* scores, int rows) {
    int D = features;
    if (k <= tile / 2) {
      int* ids = nullptr;
      for (int pass = 0; ; pass ^= 1) {
        int tiles = 1 + (D - 1) / tile;
        size_t count = (size_t)rows * tiles * k;
        float* out = scratch<float>(pass ? "sae.values1" : "sae.values0", count);
        int* order = scratch<int>(pass ? "sae.ids1" : "sae.ids0", count);
        // Apply optional scaling only after the final ranking.
        reduceK<<<dim3(tiles, rows), 256, 0, STREAM>>>(scores, ids, out, order, D, k,
            tiles == 1 ? maxima : nullptr, tiles == 1 ? idf : nullptr);
        if (tiles == 1) return {order, out};
        D = tiles * k;
        scores = out;
        ids = order;
      }
    }
    // For larger k the tile reduction may not shrink. Sort whole rows instead.
    float* sorted = scratch<float>("sae.sorted", rows * D);
    int* ids = scratch<int>("sae.ids", rows * D);
    int* order = scratch<int>("sae.order", rows * D);
    int* offsets = scratch<int>("sae.offsets", rows + 1);
    reluK<<<blocks((size_t)rows * D + 1), 256, 0, STREAM>>>(scores, ids, offsets, rows, D);
    auto sort = [&](void* temp, size_t& bytes) {
      CK(cub::DeviceSegmentedRadixSort::SortPairsDescending(temp, bytes, scores, sorted, ids, order,
                                                           rows * D, rows, offsets, offsets + 1, 0, 32, STREAM));
    };
    size_t bytes = 0;
    sort(nullptr, bytes);
    sort(scratch<unsigned char>("sae.sort", bytes), bytes);
    gatherK<<<blocks(rows * k), 256, 0, STREAM>>>(sorted, order, maxima, idf, ids, scores, rows, D, k);
    return {ids, scores};
  }

  void write(const float* x, int n, bool normalize, FILE* indices, FILE* values) {
    if (!bias) {
      prefetch();
      pending.get();
      bias = upload("b_dec", width);
      if (normalize) { maxima = upload("max", features); idf = upload("idf", features); }
      shard.close();
    }
    const int D = features, C = width;
    // Keep the GEMM shape fixed, even for a one-row tail where cuBLAS otherwise
    // switches to a different reduction. Tiling frees room for a 32 MiB score buffer
    // and lets the widest published encoders project 64 rows per weight read.
    const int budget = k <= tile / 2 ? (1 << 23) : (1 << 22);
    const int chunk = std::min(128, std::max(1, budget / std::max(C, D)));
    float* input = scratch<float>("sae.input", chunk * C);
    float* scores = scratch<float>("sae.scores", chunk * D);
    std::vector<int> hi(chunk * k);
    std::vector<float> hv(chunk * k);
    const float one = 1, zero = 0;
    for (int start = 0; start < n; start += chunk) {
      int rows = std::min(n - start, chunk);
      centerK<<<rows, 256, 0, STREAM>>>(x + start*C, prev ? prev + start*C : nullptr, bias, input, C);
      if (rows < chunk) CK(cudaMemsetAsync(input + rows*C, 0, (chunk - rows) * C * sizeof(float), STREAM));
      // Explicit pedantic FP32 even when the tower handle allows TF32.
      CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, D, chunk, C, &one, weights, CUDA_R_32F, D,
                      input, CUDA_R_32F, C, &zero, scores, CUDA_R_32F, D, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
      auto [ids, activations] = topK(scores, rows);
      size_t count = (size_t)rows * k;
      CK(cudaMemcpyAsync(hi.data(), ids, count * sizeof(int), cudaMemcpyDeviceToHost, STREAM));
      CK(cudaMemcpyAsync(hv.data(), activations, count * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
      CK(cudaStreamSynchronize(STREAM));
      fwrite(hi.data(), sizeof(int), count, indices);
      fwrite(hv.data(), sizeof(float), count, values);
    }
    memReport("SAE features");
  }
};
}  // namespace sae
