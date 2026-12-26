// Two independent synthetic workloads. No input files or runtime dependencies beyond CUDA.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

constexpr int copies = 1 << 23, vectors = 1 << 20, threads = 256, repeats = 4;
constexpr size_t bytes = copies * sizeof(uint4);
constexpr char order[] = "CFFCFCCF";
using Clock = std::chrono::steady_clock;
using Us = std::chrono::microseconds;

void check(cudaError_t rc, int line) {
    if (rc == cudaSuccess) return;
    std::fprintf(stderr, "CUDA failure at line %d (%s)\n", line, cudaGetErrorString(rc));
    std::exit(2);
}
#define CUDA(call) check((call), __LINE__)

__global__ void copy128(const uint4 *__restrict__ src, uint4 *__restrict__ dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = src[i];
}

__global__ void arithmetic(float4 *dst, float multiplier) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = float(i & 255), a = x, b = x+1, c = x+2, d = x+3;
#pragma unroll 8
    for (int j = 0; j < 511; ++j) {
        a = __fmaf_rn(a, multiplier, 11.f);
        b = __fmaf_rn(b, multiplier, -13.f);
        c = __fmaf_rn(c, multiplier, 17.f);
        d = __fmaf_rn(d, multiplier, -19.f);
    }
    dst[i] = make_float4(a,b,c,d);
}

struct Cycle {
    long long start, end;
    float ms[8];
};

int main() {
    uint4 *src, *dst;
    float4 *out;
    CUDA(cudaMalloc(&src, bytes));
    CUDA(cudaMalloc(&dst, bytes));
    CUDA(cudaMalloc(&out, vectors*sizeof(float4)));
    std::vector<uint4> input(copies), fetched(copies);
    unsigned seed = 31337;
    auto next = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    for (auto &v : input) v = uint4{next(), next(), next(), next()};
    CUDA(cudaMemcpy(src, input.data(), bytes, cudaMemcpyHostToDevice));
    CUDA(cudaMemset(dst, 0, bytes));
    CUDA(cudaMemset(out, 0xff, vectors*sizeof(float4)));
    cudaEvent_t marks[9];
    for (auto &e : marks) CUDA(cudaEventCreate(&e));
    std::vector<Cycle> rows;
    rows.reserve(50000);
    copy128<<<copies/threads,threads>>>(src,dst);
    arithmetic<<<vectors/threads,threads>>>(out,-1.f);
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());

    const auto start = Clock::now();
    auto elapsed = [&]() { return std::chrono::duration_cast<Us>(Clock::now()-start).count(); };
    do {
        Cycle row{};
        row.start = elapsed();
        CUDA(cudaEventRecord(marks[0]));
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < repeats; ++j) {
                if (order[i] == 'C') copy128<<<copies/threads,threads>>>(src,dst);
                else arithmetic<<<vectors/threads,threads>>>(out,-1.f);
            }
            CUDA(cudaEventRecord(marks[i+1]));
        }
        CUDA(cudaGetLastError());
        CUDA(cudaEventSynchronize(marks[8]));
        row.end = elapsed();
        for (int i = 0; i < 8; ++i)
            CUDA(cudaEventElapsedTime(&row.ms[i], marks[i], marks[i+1]));
        rows.push_back(row);
    } while (rows.back().end < 19000000);
    std::printf("RUN %s %d %zu\n", order, repeats, rows.size());
    for (const auto &row : rows) {
        std::printf("T %lld %lld", row.start, row.end);
        for (float ms : row.ms) std::printf(" %.9g", double(ms));
        std::puts("");
    }
    CUDA(cudaMemcpy(fetched.data(), dst, bytes, cudaMemcpyDeviceToHost));
    if (std::memcmp(fetched.data(), input.data(), bytes)) {
        std::fprintf(stderr, "Copy mismatch\n");
        return 3;
    }
    std::vector<float4> host(vectors);
    CUDA(cudaMemcpy(host.data(), out, vectors*sizeof(float4), cudaMemcpyDeviceToHost));
    for (int i = 0; i < vectors; ++i) {
        // f(x) = b - x is an involution, so 511 applications equal one.
        float x = float(i & 255);
        auto v = host[i];
        if (v.x != 11-x || v.y != -14-x || v.z != 15-x || v.w != -22-x) {
            std::fprintf(stderr, "Arithmetic mismatch at %d\n",i);
            return 4;
        }
    }
    for (auto e : marks) CUDA(cudaEventDestroy(e));
    CUDA(cudaFree(src));
    CUDA(cudaFree(dst));
    CUDA(cudaFree(out));
    std::puts("PASS copy=134217728B fma=4194304");
    return 0;
}
