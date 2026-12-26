// CTA synchronization only. See PROTOCOL.md before interpreting measurements.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using Tick = unsigned long long;
struct Stamp {
    Tick enter, begin, end, exit_ns;
    unsigned before, after;
};

template<int N> __device__ __forceinline__ void run_loop(unsigned trips, Stamp* out) {
    Stamp s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s.before) :: "memory");
    __syncthreads();
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(s.enter) :: "memory");
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(s.begin) :: "memory");
    #pragma unroll 1
    for (unsigned r = 0; r < trips; ++r) {
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            __syncthreads();
            asm volatile("" ::: "memory");
        }
    }
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(s.end) :: "memory");
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(s.exit_ns) :: "memory");
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s.after) :: "memory");
    if ((threadIdx.x & 31) == 0)
        out[blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32] = s;
}
extern "C" __global__ void bar2(unsigned trips, Stamp* out) { run_loop<2>(trips, out); }
extern "C" __global__ void bar5(unsigned trips, Stamp* out) { run_loop<5>(trips, out); }

#define CUDA(call) do { cudaError_t rc_ = (call); if (rc_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA line %d: %s\n", __LINE__, cudaGetErrorString(rc_)); \
    std::exit(2); } } while (0)
static void require(bool ok, const char *msg) {
    if (!ok) { std::fprintf(stderr, "%s\n", msg); std::exit(3); }
}

struct Span {
    Tick cycles, enter, exit_ns;
    int rank;
};
static const auto start = std::chrono::steady_clock::now();
static void budget() {
    require(std::chrono::steady_clock::now() - start < std::chrono::seconds(38),
            "elapsed budget exhausted, discard partial capture");
}

int main(int argc, char**) {
    require(argc == 1, "usage: ./barrier");
    int device, runtime, driver;
    cudaDeviceProp gpu{};
    CUDA(cudaGetDevice(&device));
    CUDA(cudaRuntimeGetVersion(&runtime));
    CUDA(cudaDriverGetVersion(&driver));
    CUDA(cudaGetDeviceProperties(&gpu, device));
    const int sms = gpu.multiProcessorCount;
    const int cc = gpu.major * 10 + gpu.minor;
    bool t4 = cc == 75 && sms == 40 && std::strcmp(gpu.name, "Tesla T4") == 0;
    bool h100 = cc == 90 && sms == 132 &&
        (!std::strcmp(gpu.name, "NVIDIA H100 80GB HBM3") ||
         !std::strcmp(gpu.name, "NVIDIA H100 SXM5 80GB"));
    require((t4 || h100) && gpu.warpSize == 32, "unsupported device or partition");
    const int dyn = (t4 ? 48 : 128) * 1024;
    require(2 * dyn > gpu.sharedMemPerMultiprocessor, "SMEM does not force one CTA");
    const void *fn[] = {reinterpret_cast<const void*>(bar2), reinterpret_cast<const void*>(bar5)};
    std::printf("BARRIER v=1 device=%s sms=%d cc=%d smem=%d per_sm=%zu runtime=%d driver=%d gpu=%s\n",
        t4 ? "T4" : "H100", sms, cc, dyn, gpu.sharedMemPerMultiprocessor,
        runtime, driver, gpu.name);
    for (int b = 0; b < 2; ++b) {
        CUDA(cudaFuncSetAttribute(fn[b], cudaFuncAttributeMaxDynamicSharedMemorySize, dyn));
        cudaFuncAttributes attr{};
        CUDA(cudaFuncGetAttributes(&attr, fn[b]));
        require(attr.binaryVersion == cc && attr.localSizeBytes == 0, "unexpected native image/local storage");
        for (int w : {12,16}) {
            int resident;
            CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, fn[b], w*32, dyn));
            require(resident == 1, "occupancy is not one CTA");
            std::printf("KERNEL b=%d w=%d binary=%d regs=%d local=%zu resident=%d\n",
                2+b*3, w, attr.binaryVersion, attr.numRegs, attr.localSizeBytes, resident);
        }
    }
    Stamp* dev = nullptr;
    Stamp* host = nullptr;
    CUDA(cudaMalloc(&dev, sizeof(Stamp) * sms * 16));
    CUDA(cudaMallocHost(&host, sizeof(Stamp) * sms * 16));
    cudaStream_t stream;
    cudaEvent_t first, last;
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA(cudaEventCreate(&first));
    CUDA(cudaEventCreate(&last));
    auto launch = [&](int b, int w, unsigned n) {
        void* args[] = { &n, &dev };
        CUDA(cudaLaunchKernel(fn[b], dim3(sms), dim3(w*32), args, dyn, stream));
    };
    // All shapes exercised. Exclude initialization, capture and copies from events.
    for (int j = 0; j < 256; ++j)
        launch((j>>1)&1, 12+4*((j>>2)&1), (j&1) ? 2048 : 256);
    CUDA(cudaStreamSynchronize(stream));
    std::map<unsigned,int> rank;
    int mixed = 0, no_overlap = 0, ordinal = 0;
    const int williams[] = {0,1,7,2,6,3,5,4};
    for (int batch = 0; batch < 4; ++batch) {
        for (int round = 0; round < 16; ++round) {
            for (int step = 0; step < 16; ++step) {
                budget();
                const int i = step < 8 ? step : 15-step;
                const int cell = ((williams[i]+round)*(2*batch+1)+batch)%8;
                const int b = (cell>>1)&1, w = 12 + 4*(cell>>2);
                unsigned n = (cell&1) ? 2048 : 256;
                size_t bytes = sizeof(Stamp) * sms * w;
                CUDA(cudaMemsetAsync(dev, 0, bytes, stream));
                CUDA(cudaEventRecord(first, stream));
                launch(b, w, n);
                CUDA(cudaEventRecord(last, stream));
                CUDA(cudaMemcpyAsync(host, dev, bytes, cudaMemcpyDeviceToHost, stream));
                CUDA(cudaStreamSynchronize(stream));
                float ms = 0;
                CUDA(cudaEventElapsedTime(&ms, first, last));
                std::map<unsigned,int> counts;
                for (int c = 0; c < sms; ++c) ++counts[host[c*w].before];
                // Normalize hardware identifiers to relative ranks. Never export IDs.
                if (!ordinal)
                    for (const auto& item : counts)
                        rank.emplace(item.first, static_cast<int>(rank.size()));
                int foreign = 0, moved = 0, invalid = 0;
                Tick base = ~0ull, latest = 0, earliest = ~0ull;
                std::vector<Span> spans;
                for (int c = 0; c < sms; ++c) {
                    const auto sm = host[c*w].before;
                    auto it = rank.find(sm);
                    const int slot = it == rank.end() ? -1 : it->second;
                    foreign += slot < 0;
                    Tick t0 = ~0ull, t1 = 0, g0 = 0, g1 = ~0ull;
                    for (int lane = 0; lane < w; ++lane) {
                        const auto& x = host[c*w+lane];
                        moved += x.before != sm || x.after != sm;
                        invalid += x.begin >= x.end || x.enter >= x.exit_ns;
                        t0 = std::min(t0, x.begin);
                        t1 = std::max(t1, x.end);
                        g0 = std::max(g0, x.enter);
                        g1 = std::min(g1, x.exit_ns);
                        base = std::min(base, x.enter);
                    }
                    latest = std::max(latest, g0);
                    earliest = std::min(earliest, g1);
                    spans.push_back({t1-t0, g0, g1, slot});
                }
                mixed += counts.size() != size_t(sms) || foreign || moved || invalid;
                no_overlap += latest >= earliest;
                std::sort(spans.begin(), spans.end(),
                    [](const Span& a, const Span& b) { return a.rank < b.rank; });
                std::printf("RUN i=%d batch=%d round=%d step=%d b=%d w=%d n=%u ns=%.0f unique=%zu foreign=%d moved=%d invalid=%d common=%lld sm=",
                    ordinal++, batch, round, step, 2+b*3, w, n, double(ms)*1e6,
                    counts.size(), foreign, moved, invalid,
                    static_cast<long long>(earliest)-static_cast<long long>(latest));
                for (int c = 0; c < sms; ++c) {
                    auto& x = spans[c];
                    std::printf("%s%d:%llu:%llu:%llu", c ? "," : "", x.rank,
                        x.cycles, x.enter-base, x.exit_ns-base);
                }
                std::putchar('\n');
            }
        }
        std::fflush(stdout);
    }
    CUDA(cudaEventDestroy(first));
    CUDA(cudaEventDestroy(last));
    CUDA(cudaFreeHost(host));
    CUDA(cudaFree(dev));
    CUDA(cudaStreamDestroy(stream));
    std::printf("END runs=%d mixed=%d no_overlap=%d\n", ordinal, mixed, no_overlap);
    return mixed ? 4 : 0;
}
