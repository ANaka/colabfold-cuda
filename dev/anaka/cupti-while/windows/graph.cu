// A single-stream CUDA graph attribution check. All work is synthetic.
#include <cuda_runtime.h>
#include <cuda_device_runtime_api.h>
#include <cupti.h>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#if CUDART_VERSION != 13000 || CUPTI_API_VERSION != 130001
#error "Review the Kernel10 activity layout before changing the CUDA 13.0 headers"
#endif

constexpr unsigned rounds = 6, hWidth = 188, lWidth = 748, hTurns = 11, lTurns = 47;
constexpr unsigned count = hWidth * hTurns + lWidth * lTurns;
static_assert(count == 37224);
constexpr unsigned oneWidth = 932, firstWidth = 515, secondWidth = 416;
static_assert(firstWidth + secondWidth < oneWidth && oneWidth < count);

struct Entry { unsigned round, phase, grid; };
struct DeviceLog {
    unsigned next, turns[2];
    Entry entries[count];
};

// Only one thread per kernel writes. Stream order gives a deterministic
// reference independent of CUPTI's timestamps, graph IDs and kernel names.
__device__ __forceinline__ void append(DeviceLog *log, unsigned round, unsigned phase,
                                      unsigned index, bool last, bool loop, cudaGraphConditionalHandle cond) {
    if (blockIdx.x || threadIdx.x) return;
    unsigned i = atomicAdd(&log->next, 1u);
    // Verify both launch dimensions against independent arguments before recording.
    bool valid = (index == gridDim.x && blockDim.x == 16u + 2u * round + phase);
    if (i < count) log->entries[i] = {round, phase, valid ? index : 0u};
    if (last) {
        unsigned turn = ++log->turns[phase];
        if (loop) cudaGraphSetConditional(cond, i < count && turn < (phase ? lTurns : hTurns));
    }
}

extern "C" __global__ void headNode(DeviceLog *log, unsigned round, unsigned index, bool last,
                                    bool loop, cudaGraphConditionalHandle cond) {
    append(log, round, 0, index, last, loop, cond);
}

extern "C" __global__ void bodyNode(DeviceLog *log, unsigned round, unsigned index, bool last,
                                    bool loop, cudaGraphConditionalHandle cond) {
    append(log, round, 1, index, last, loop, cond);
}

extern "C" __global__ void fillerNode(DeviceLog *log, unsigned round, unsigned phase) {
    if (blockIdx.x || threadIdx.x) return;
    unsigned i = atomicAdd(&log->next, 1u);
    if (i < count) log->entries[i] = {round, phase, gridDim.x};
}

namespace {
[[noreturn]] void fail(const char *what, const char *why = "") {
    std::fprintf(stderr, "graph check failed: %s %s\n", what, why);
    std::fflush(stderr);
    std::_Exit(1);
}
void check(cudaError_t rc, const char *op) {
    if (rc != cudaSuccess) fail(op, cudaGetErrorString(rc));
}
void check(CUptiResult rc, const char *op) {
    if (rc == CUPTI_SUCCESS) return;
    const char *why = nullptr;
    cuptiGetResultString(rc, &why);
    fail(op, why ? why : "CUPTI error");
}
#define CHECK(op) check((op), #op)

std::mutex lock;
FILE *kernels;
size_t records;
enum class Region { idle, filler, measured };
Region region = Region::idle;
unsigned received, fillerGrids[oneWidth + 1];

void CUPTIAPI acquire(uint8_t **buffer, size_t *size, size_t *maxRecords) {
    *size = 8u << 20;
    *maxRecords = 0;
    *buffer = static_cast<uint8_t *>(std::malloc(*size));
    if (!*buffer) fail("activity buffer allocation");
}

void CUPTIAPI consume(CUcontext, uint32_t, uint8_t *buffer, size_t size, size_t valid) {
    if (!buffer || valid > size) fail("bad activity buffer");
    std::lock_guard<std::mutex> guard(lock);
    CUpti_Activity *record = nullptr;
    while (valid) {
        auto *prior = record;
        CUptiResult rc = cuptiActivityGetNextRecord(buffer, valid, &record);
        if (rc == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        check(rc, "activity iterator");
        if (!record || record == prior) fail("stuck activity iterator");
        if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL &&
            record->kind != CUPTI_ACTIVITY_KIND_KERNEL) continue;
        auto *k = reinterpret_cast<CUpti_ActivityKernel10 *>(record);
        if (!kernels || !k->name || !*k->name || !k->start || k->end <= k->start)
            fail("missing kernel name or time");
        // Route by the synchronized host phase, never by the reported graph ID or symbol.
        if (region == Region::idle) fail("activity outside a drained region");
        ++received;
        if (region == Region::filler) {
            if (std::strcmp(k->name, "fillerNode") || k->gridX < 1 || unsigned(k->gridX) > oneWidth ||
                k->gridY != 1 || k->gridZ != 1 || k->blockX != 32 || k->blockY != 1 || k->blockZ != 1)
                fail("wrong filler kernel or launch dimensions");
            ++fillerGrids[k->gridX];
            continue;
        }
        if (std::fprintf(kernels,
                "K %" PRIu64 " %" PRIu64 " %u %u %u %u %" PRIu64 " %u %d %d %d %d %d %d %u %s\n",
                k->start, k->end, k->deviceId, k->contextId, k->streamId, k->graphId,
                k->graphNodeId, k->correlationId, k->gridX, k->gridY, k->gridZ,
                k->blockX, k->blockY, k->blockZ, unsigned(k->registersPerThread), k->name) < 0)
            fail("write kernels.tsv");
        ++records;
    }
    std::free(buffer);
}

// Same synchronization and flushes in both arms. Only the number of activity
// enable/disable calls changes. Never hold the callback mutex over a CUPTI call.
unsigned opens = 0, closes = 0;
void drain(bool closeWindow = false) {
    CHECK(cuptiActivityFlushAll(0));
    if (closeWindow) {
        CHECK(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
        ++closes;
    }
    size_t dropped = 0;
    CHECK(cuptiActivityGetNumDroppedRecords(nullptr, 0, &dropped));
    if (dropped) fail("dropped activity records");
}

void beginWindow(bool open) {
    drain();
    if (open) {
        CHECK(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
        ++opens;
    }
    if (opens != closes + 1) fail("bad activity state at window start");
}

void startRegion(Region next) {
    std::lock_guard<std::mutex> guard(lock);
    if (region != Region::idle) fail("overlapping regions");
    region = next;
    received = 0;
    if (next == Region::filler) std::memset(fillerGrids, 0, sizeof(fillerGrids));
}

// Called only after stream synchronization. CUPTI may invoke consume during drain.
void finishRegion(Region expected, unsigned first = 0, unsigned second = 0, bool closeWindow = false) {
    drain(closeWindow);
    std::lock_guard<std::mutex> guard(lock);
    if (region != expected) fail("wrong activity region");
    if (expected == Region::filler) {
        if (received != first + second) fail("wrong filler activity count");
        for (unsigned i = 1; i <= oneWidth; ++i) {
            if (fillerGrids[i] != unsigned(i <= first) + unsigned(i <= second))
                fail("wrong filler grid histogram");
        }
    } else if (received != count) {
        fail("wrong measured activity count");
    }
    region = Region::idle;
}

struct Graph {
    cudaGraph_t original = nullptr;
    cudaGraphExec_t exec = nullptr;
    void dropOriginal() {
        if (original) CHECK(cudaGraphDestroy(original));
        original = nullptr;
    }
    void dropExec() {
        if (exec) CHECK(cudaGraphExecDestroy(exec));
        exec = nullptr;
    }
};

Graph submitFiller(cudaStream_t stream, DeviceLog *log, unsigned round, unsigned phase,
                   unsigned width) {
    Graph g;
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (unsigned j = 1; j <= width; ++j) {
        fillerNode<<<j, 32, 0, stream>>>(log, round, phase);
        CHECK(cudaGetLastError());
    }
    CHECK(cudaStreamEndCapture(stream, &g.original));
    size_t nodes = 0;
    CHECK(cudaGraphGetNodes(g.original, nullptr, &nodes));
    if (nodes != width) fail("unexpected filler capture");
    CHECK(cudaGraphInstantiate(&g.exec, g.original, 0));
    g.dropOriginal();
    CHECK(cudaGraphLaunch(g.exec, stream));
    return g;
}

void fillers(cudaStream_t stream, DeviceLog *log, unsigned round, unsigned first, unsigned second) {
    startRegion(Region::filler);
    CHECK(cudaMemsetAsync(log, 0, sizeof(*log), stream));
    Graph a, b;
    if (first) a = submitFiller(stream, log, round, 2, first);
    if (second) b = submitFiller(stream, log, round, 3, second);
    CHECK(cudaStreamSynchronize(stream));
    a.dropExec();
    b.dropExec();
    finishRegion(Region::filler, first, second);

    // The device log is reused only after every filler node has been verified.
    static DeviceLog host;
    CHECK(cudaMemcpy(&host, log, sizeof(host), cudaMemcpyDeviceToHost));
    if (host.next != first + second || host.turns[0] || host.turns[1])
        fail("wrong filler device count");
    for (unsigned i = 0; i < host.next; ++i) {
        const Entry &e = host.entries[i];
        if (e.round != round || e.phase != (i < first ? 2u : 3u) ||
            e.grid != 1 + (i < first ? i : i - first))
            fail("wrong filler device order or grid");
    }
}

Graph submit(cudaStream_t stream, uint32_t streamId, DeviceLog *log, unsigned round,
             bool head, bool keepOriginal) {
    const unsigned width = head ? hWidth : lWidth, turns = head ? hTurns : lTurns;
    Graph g;
    CHECK(cudaGraphCreate(&g.original, 0));
    cudaGraphConditionalHandle cond{};
    CHECK(cudaGraphConditionalHandleCreate(&cond, g.original, 1, cudaGraphCondAssignDefault));
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = cond;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.size = 1;
    cudaGraphNode_t node = nullptr;
    CHECK(cudaGraphAddNode(&node, g.original, nullptr, nullptr, 0, &params));
    cudaGraph_t body = params.conditional.phGraph_out[0];
    CHECK(cudaStreamBeginCaptureToGraph(stream, body, nullptr, nullptr, 0,
                                        cudaStreamCaptureModeThreadLocal));
    for (unsigned j = 1; j <= width; ++j) {
        if (head) headNode<<<j, 16u + 2u * round, 0, stream>>>(log, round, j, j == width, true, cond);
        else      bodyNode<<<j, 17u + 2u * round, 0, stream>>>(log, round, j, j == width, true, cond);
        CHECK(cudaGetLastError());
    }
    cudaGraph_t captured = nullptr;
    CHECK(cudaStreamEndCapture(stream, &captured));
    size_t nodes = 0;
    CHECK(cudaGraphGetNodes(body, nullptr, &nodes));
    if (captured != body || nodes != width) fail("unexpected capture");
    uint32_t outerId, bodyId, execId;
    CHECK(cuptiGetGraphId(g.original, &outerId));
    CHECK(cuptiGetGraphId(body, &bodyId));
    CHECK(cudaGraphInstantiate(&g.exec, g.original, 0));
    if (!keepOriginal) g.dropOriginal();
    CHECK(cuptiGetGraphExecId(g.exec, &execId));
    std::printf("G %u %c %u %u %u %u %u %u\n", round, head ? 'H' : 'L', width,
                turns, streamId, outerId, bodyId, execId);
    CHECK(cudaGraphLaunch(g.exec, stream));
    return g;
}

void verify(FILE *file, DeviceLog *d, unsigned round) {
    static DeviceLog host;
    CHECK(cudaMemcpy(&host, d, sizeof(host), cudaMemcpyDeviceToHost));
    if (host.next != count || host.turns[0] != hTurns || host.turns[1] != lTurns)
        fail("wrong device counts");
    for (unsigned i = 0; i < count; ++i) {
        const auto &e = host.entries[i];
        const bool head = i < hWidth * hTurns;
        const unsigned grid = 1 + (head ? i % hWidth : (i - hWidth * hTurns) % lWidth);
        if (e.round != round || e.phase != unsigned(!head) || e.grid != grid)
            fail("wrong device order or grid");
        if (std::fprintf(file, "%u %c %u\n", e.round, e.phase ? 'L' : 'H', e.grid) < 0)
            fail("write device.tsv");
    }
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 4 || (std::strcmp(argv[1], "zero") && std::strcmp(argv[1], "one") &&
                      std::strcmp(argv[1], "two")) ||
        (std::strcmp(argv[2], "immediate") && std::strcmp(argv[2], "hold") &&
         std::strcmp(argv[2], "after") && std::strcmp(argv[2], "all")) ||
        (std::strcmp(argv[3], "steady") && std::strcmp(argv[3], "window")))
        fail("usage: graph zero|one|two immediate|hold|after|all steady|window");
    const bool two = !std::strcmp(argv[1], "two");
    const unsigned first = two ? firstWidth : (!std::strcmp(argv[1], "one") ? oneWidth : 0u);
    const unsigned second = two ? secondWidth : 0u;
    const bool hold = !std::strcmp(argv[2], "hold");
    const bool after = !std::strcmp(argv[2], "after");
    const bool all = !std::strcmp(argv[2], "all");
    const bool window = !std::strcmp(argv[3], "window");
    kernels = std::fopen("kernels.tsv", "wx");
    FILE *device = std::fopen("device.tsv", "wx");
    if (!kernels || !device) fail("need a fresh output directory");
    CHECK(cuptiActivityRegisterCallbacks(acquire, consume));
    CHECK(cudaSetDevice(0));
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    uint32_t streamId;
    CHECK(cuptiGetStreamIdEx(nullptr, stream, 0, &streamId));
    DeviceLog *d;
    CHECK(cudaMalloc(&d, sizeof(*d)));
    std::printf("V 3 %s %s %s %u %u %u %u %u\n", argv[1], argv[2], argv[3], rounds,
                hWidth, hTurns, lWidth, lTurns);

    Graph heads[rounds], bodies[rounds];
    for (unsigned r = 1; r <= rounds; ++r) {
        beginWindow(window || r == 1);
        fillers(stream, d, r, first, second);
        CHECK(cudaMemsetAsync(d, 0, sizeof(*d), stream));
        CHECK(cudaStreamSynchronize(stream));
        if (hold && r > 1) bodies[r - 2].dropExec();
        startRegion(Region::measured);
        uint64_t begin, end;
        CHECK(cuptiGetTimestamp(&begin));
        std::printf("B %u %" PRIu64 "\n", r, begin);
        Graph &h = heads[r - 1], &l = bodies[r - 1];
        h = submit(stream, streamId, d, r, true, all);
        // Deliberately build L after H has been queued, with no intervening wait.
        l = submit(stream, streamId, d, r, false, all);
        CHECK(cudaStreamSynchronize(stream));
        CHECK(cuptiGetTimestamp(&end));
        if (!all) h.dropExec();
        if (!all && !hold && !after) l.dropExec();
        CHECK(cudaDeviceSynchronize());
        finishRegion(Region::measured, 0, 0, window || r == rounds);
        if (after) l.dropExec();
        verify(device, d, r);
        std::printf("E %u %" PRIu64 " %u\n", r, end, count);
        std::printf("W %u %u %u\n", r, opens, closes);
    }
    if (hold) bodies[rounds - 1].dropExec();
    if (all) {
        for (auto &g : heads) g.dropExec();
        for (auto &g : bodies) g.dropExec();
        for (auto &g : heads) g.dropOriginal();
        for (auto &g : bodies) g.dropOriginal();
    }
    if (opens != closes || opens != (window ? rounds : 1u)) fail("window count");
    drain();
    CHECK(cudaFree(d));
    CHECK(cudaStreamDestroy(stream));
    std::lock_guard<std::mutex> guard(lock);
    if (std::fclose(kernels) || std::fclose(device)) fail("close output");
    kernels = nullptr;
    if (records != rounds * count) fail("wrong activity count");
    std::printf("D %u %zu 0\n", rounds, records);
    if (std::ferror(stdout) || std::fflush(stdout)) fail("write manifest");
}
