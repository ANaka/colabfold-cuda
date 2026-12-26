// Standalone synthetic CUDA graph test. The profiler is an unmodified local include.
#include <cuda_runtime.h>
#include <cuda_device_runtime_api.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

[[noreturn]] void lfExit(int status) {
    std::fflush(nullptr);
    std::_Exit(status);
}

[[noreturn]] static void fail(const char* op, const char* why = "") {
    std::fprintf(stderr, "graph: %s %s\n", op, why);
    lfExit(1);
}

static void checked(cudaError_t status, const char* op) {
    if (status != cudaSuccess) fail(op, cudaGetErrorString(status));
}
#define CK(op) checked((op), #op)
#include "profile.cuh"

constexpr unsigned rounds = 6, fWidth = 932, hWidth = 188, lWidth = 748;
constexpr unsigned hTurns = 11, lTurns = 47, hlCount = hWidth * hTurns + lWidth * lTurns;
constexpr unsigned capacity = fWidth + hlCount;
static_assert(hlCount == 37224 && capacity == 38156);
enum Phase : unsigned { F, H, L };

struct Entry { unsigned round, phase, grid, block; };
struct DeviceLog {
    unsigned next, turns[3];
    Entry rows[capacity];
};

// The round and phase are literals in each separately named kernel. No host
// argument can change them. Only the first thread appends to the ordered log.
__device__ __forceinline__ void record(DeviceLog* log, unsigned round, Phase phase,
                                      bool last, bool loop, cudaGraphConditionalHandle cond) {
    if (blockIdx.x || threadIdx.x) return;
    unsigned i = atomicAdd(&log->next, 1u);
    if (i < capacity) log->rows[i] = {round, phase, gridDim.x, blockDim.x};
    if (last) {
        unsigned turn = ++log->turns[phase];
        if (loop) cudaGraphSetConditional(cond, i < capacity && turn < (phase == H ? hTurns : lTurns));
    }
}

#define DEFINE_ROUND(R) \
extern "C" __global__ void F##R(DeviceLog* log, bool last) { \
    record(log, R, F, last, false, cudaGraphConditionalHandle{}); \
} \
extern "C" __global__ void H##R(DeviceLog* log, bool last, bool loop, cudaGraphConditionalHandle cond) { \
    record(log, R, H, last, loop, cond); \
} \
extern "C" __global__ void L##R(DeviceLog* log, bool last, bool loop, cudaGraphConditionalHandle cond) { \
    record(log, R, L, last, loop, cond); \
}
DEFINE_ROUND(1)
DEFINE_ROUND(2)
DEFINE_ROUND(3)
DEFINE_ROUND(4)
DEFINE_ROUND(5)
DEFINE_ROUND(6)
#undef DEFINE_ROUND

namespace {
struct Graph {
    cudaGraph_t original = nullptr;
    cudaGraphExec_t exec = nullptr;
    void dropOriginal() {
        if (original) CK(cudaGraphDestroy(original));
        original = nullptr;
    }
    void dropExec() {
        if (exec) CK(cudaGraphExecDestroy(exec));
        exec = nullptr;
    }
};

// Creation round j+1 occupies bit j. These checks do not call the driver.
struct Live { unsigned h = 0, l = 0; };
Live handles(const Graph (&graphs)[rounds][3]) {
    Live result;
    for (unsigned j = 0; j < rounds; ++j) {
        const auto& g = graphs[j];
        if (g[F].exec || g[F].original || g[H].original || g[L].original)
            fail("unexpected live filler or original");
        if (g[H].exec) result.h |= 1u << j;
        if (g[L].exec) result.l |= 1u << j;
    }
    return result;
}

void enqueue(cudaStream_t stream, DeviceLog* log, unsigned round, Phase phase,
             unsigned j, bool last, bool loop, cudaGraphConditionalHandle cond) {
#define LAUNCH_ROUND(R) \
    case R: \
        if (phase == F) F##R<<<j, 32, 0, stream>>>(log, last); \
        else if (phase == H) H##R<<<j, 16u + 2u * R, 0, stream>>>(log, last, loop, cond); \
        else L##R<<<j, 17u + 2u * R, 0, stream>>>(log, last, loop, cond); \
        break;
    switch (round) {
        LAUNCH_ROUND(1)
        LAUNCH_ROUND(2)
        LAUNCH_ROUND(3)
        LAUNCH_ROUND(4)
        LAUNCH_ROUND(5)
        LAUNCH_ROUND(6)
        default: fail("bad round");
    }
#undef LAUNCH_ROUND
    CK(cudaGetLastError());
}

void submit(Graph& g, cudaStream_t stream, DeviceLog* log, unsigned round, Phase phase) {
    const unsigned width = phase == F ? fWidth : (phase == H ? hWidth : lWidth);
    const bool loop = phase != F;
    cudaGraphConditionalHandle cond{};
    cudaGraph_t body = nullptr;
    if (loop) {
        CK(cudaGraphCreate(&g.original, 0));
        CK(cudaGraphConditionalHandleCreate(&cond, g.original, 1, cudaGraphCondAssignDefault));
        cudaGraphNodeParams params{};
        params.type = cudaGraphNodeTypeConditional;
        params.conditional.handle = cond;
        params.conditional.type = cudaGraphCondTypeWhile;
        params.conditional.size = 1;
        cudaGraphNode_t node = nullptr;
        CK(cudaGraphAddNode(&node, g.original, nullptr, nullptr, 0, &params));
        body = params.conditional.phGraph_out[0];
        CK(cudaStreamBeginCaptureToGraph(stream, body, nullptr, nullptr, 0,
                                         cudaStreamCaptureModeThreadLocal));
    } else {
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    }
    for (unsigned j = 1; j <= width; ++j)
        enqueue(stream, log, round, phase, j, j == width, loop, cond);
    cudaGraph_t captured = nullptr;
    CK(cudaStreamEndCapture(stream, &captured));
    if (loop && captured != body) fail("wrong captured body");
    if (!loop) g.original = captured;
    size_t nodes = 0;
    CK(cudaGraphGetNodes(captured, nullptr, &nodes));
    if (nodes != width) fail("wrong graph width");
    CK(cudaGraphInstantiate(&g.exec, g.original, 0));
    g.dropOriginal();
    CK(cudaGraphLaunch(g.exec, stream));
}

void verify(FILE* out, DeviceLog* log, unsigned round, unsigned filler) {
    static DeviceLog copy;
    CK(cudaMemcpy(&copy, log, sizeof(copy), cudaMemcpyDeviceToHost));
    if (copy.next != filler + hlCount || copy.turns[F] != unsigned(filler != 0) ||
        copy.turns[H] != hTurns || copy.turns[L] != lTurns) fail("device counts");
    for (unsigned i = 0; i < copy.next; ++i) {
        const Entry& e = copy.rows[i];
        const Phase phase = i < filler ? F : (i < filler + hWidth * hTurns ? H : L);
        const unsigned grid = phase == F ? i + 1 :
            (phase == H ? 1 + (i - filler) % hWidth : 1 + (i - filler - hWidth * hTurns) % lWidth);
        const unsigned block = phase == F ? 32u : 16u + 2u * round + unsigned(phase == L);
        if (e.round != round || e.phase != phase || e.grid != grid || e.block != block)
            fail("device tuple mismatch");
        if (std::fprintf(out, "%u %c %u %u\n", e.round, "FHL"[e.phase], e.grid, e.block) < 0)
            fail("write device log");
    }
    if (std::fflush(out)) fail("flush device log");
}

// Snapshot only closed, already printed counters. The header owns every activity call.
void snapshot(unsigned round) {
    std::lock_guard<std::mutex> guard(prof::records);
    if (prof::on) fail("window still active");
    std::printf("M %u %zu %zu %zu %u %.0f\n", round, prof::byName.size(),
                prof::intervals.size(), prof::untimed, unsigned(prof::partial), prof::summed);
    for (const auto& row : prof::byName)
        std::printf("N %u %s %d %.0f\n", round, row.first.c_str(), row.second.second, row.second.first);
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2 || std::strlen(argv[1]) != 1 || !std::strchr("ACHLR", argv[1][0]))
        fail("usage: graph A|C|H|L|R");
    const char arm = argv[1][0];
    const bool rolling = arm == 'R';
    const bool keepH = arm == 'H' || arm == 'C' || rolling;
    const bool keepL = arm == 'L' || arm == 'C' || rolling;
    constexpr unsigned filler = fWidth;
    FILE* out = std::fopen("device.tsv", "wx");
    if (!out) fail("need a fresh output directory");
    prof::init();
    Dl_info lib{};
    if (!dladdr(reinterpret_cast<const void*>(prof::getNextRecord), &lib) || !lib.dli_fname)
        fail("cannot identify the loaded profiler");
    std::printf("V 3 %c %u %u %u %u %u %u\n", arm, rounds, filler, hWidth, hTurns, lWidth, lTurns);
    std::printf("LIB %d %d %u %s\n", int(CUDART_VERSION), int(CUPTI_API_VERSION),
                unsigned(prof::getDropped != nullptr), lib.dli_fname);
    using GetVersion = CUptiResult (CUPTIAPI *)(uint32_t*);
    auto version = reinterpret_cast<GetVersion>(dlsym(RTLD_DEFAULT, "cuptiGetVersion"));
    uint32_t api = 0;
    if (!prof::getDropped || !version || version(&api) != CUPTI_SUCCESS || api != CUPTI_API_VERSION) {
        std::fprintf(stderr, "CUPTI unavailable or incompatible (loaded %u, headers %d)\n",
                     api, int(CUPTI_API_VERSION));
        lfExit(77);
    }
    CK(cudaSetDevice(0));
    int runtime = 0, driver = 0;
    CK(cudaRuntimeGetVersion(&runtime));
    CK(cudaDriverGetVersion(&driver));
    std::printf("ENV %d %d %u\n", runtime, driver, api);
    cudaStream_t stream;
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    DeviceLog* log = nullptr;
    CK(cudaMalloc(&log, sizeof(*log)));
    Graph graphs[rounds][3];
    for (unsigned r = 1; r <= rounds; ++r) {
        Graph* g = graphs[r - 1];
        CK(cudaMemsetAsync(log, 0, sizeof(*log), stream));
        CK(cudaStreamSynchronize(stream));
        std::printf("B %u\n", r);
        prof::Window trace;
        trace.start();
        submit(g[F], stream, log, r, F);
        CK(cudaStreamSynchronize(stream));
        g[F].dropExec();
        submit(g[H], stream, log, r, H);
        // Queue H before constructing L. Do not wait between graphs.
        submit(g[L], stream, log, r, L);
        CK(cudaStreamSynchronize(stream));
        if (!keepH) g[H].dropExec();
        const Live before = handles(graphs);
        trace.stop(40);
        if (!keepL) g[L].dropExec();
        if (rolling && r >= 2) {
            graphs[r-2][H].dropExec();
            graphs[r-2][L].dropExec();
        }
        const Live after = handles(graphs);
        snapshot(r);
        verify(out, log, r, filler);
        const unsigned mask = (g[H].exec ? 16u : 0u) | (g[L].exec ? 32u : 0u);
        std::printf("R %u %u\n", r, mask);
        std::printf("S %u %u %u %u %u\n", r, before.h, before.l, after.h, after.l);
        std::printf("E %u %u\n", r, filler + hlCount);
        if (std::ferror(stdout) || std::fflush(stdout)) fail("write stdout");
    }
    for (auto& g : graphs) for (auto& part : g) part.dropExec();
    for (auto& g : graphs) for (auto& part : g) part.dropOriginal();
    CK(cudaFree(log));
    CK(cudaStreamDestroy(stream));
    if (std::fclose(out)) fail("close device log");
    std::printf("D %u %u\n", rounds, rounds * (filler + hlCount));
    if (std::ferror(stdout) || std::fflush(stdout)) fail("write final record");
}
