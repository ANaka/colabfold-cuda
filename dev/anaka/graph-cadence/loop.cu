// Standalone CUDA 13 graph timing fixture. One stream, two serial one-thread kernels per step.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "trace.cuh"

using Tick = unsigned long long;
constexpr unsigned ITERATIONS = 64, UNROLL = 4, STEPS = ITERATIONS * UNROLL;
constexpr int GROUPS = 16, WIDTH = 4, LAUNCHES = (GROUPS + 1) * WIDTH;
static_assert(sizeof(unsigned) == 4 && sizeof(Tick) == 8);

struct Row {
    Tick start, pre, end;
    unsigned a, b;
};
struct State {
    Row rows[STEPS];
    unsigned value, count, error;
};

__device__ __forceinline__ Tick stamp() {
    Tick t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) : : "memory");
    return t;
}

__host__ __device__ unsigned advance_word(unsigned x) {
    return x * 1664525u + 1013904223u;
}

extern "C" __global__ void cadence_first(State *s) {
    const Tick start = stamp();
    const unsigned i = s->count;
    if (i >= STEPS) {
        s->error = 1;
        return;
    }
    s->rows[i].start = start;
    s->rows[i].a = advance_word(s->value);
}

extern "C" __global__ void cadence_last(State *s, cudaGraphConditionalHandle handle, unsigned looping) {
    const unsigned i = s->count;
    if (i >= STEPS) {
        s->error = 2;
        if (looping) cudaGraphSetConditional(handle, 0);
        return;
    }
    Row &r = s->rows[i];
    const unsigned b = advance_word(r.a);
    r.b = b;
    s->value = b;
    s->count = i + 1;
    const bool boundary = (i + 1) % UNROLL == 0;
    Tick pre = 0;
    if (boundary) {
        const unsigned again = i + 1 < STEPS;
        pre = stamp();
        if (looping) cudaGraphSetConditional(handle, again);
    }
    const Tick end = stamp();
    r.pre = boundary ? pre : end;
    r.end = end;
}

static void check(cudaError_t rc, const char *expr, int line) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "line %d %s failed with %s\n", line, expr, cudaGetErrorString(rc));
        std::exit(2);
    }
}
#define CUDA(expr) check((expr), #expr, __LINE__)

static void require(bool ok, const char *what, int id = -1, int step = -1) {
    if (!ok) {
        std::fprintf(stderr, "invalid %s id=%d step=%d\n", what, id, step);
        std::exit(3);
    }
}

static void node_count(cudaGraph_t graph, size_t expected) {
    size_t n = 0;
    CUDA(cudaGraphGetNodes(graph, nullptr, &n));
    require(n == expected, "graph size");
}

static cudaGraphExec_t make_graph(State *s, unsigned looping, cudaGraph_t &graph) {
    CUDA(cudaGraphCreate(&graph, 0));
    cudaGraph_t body = graph;
    cudaGraphConditionalHandle handle = 0;
    if (looping) {
        CUDA(cudaGraphConditionalHandleCreate(&handle, graph, 1, cudaGraphCondAssignDefault));
        cudaGraphNodeParams p{};
        p.type = cudaGraphNodeTypeConditional;
        p.conditional.handle = handle;
        p.conditional.type = cudaGraphCondTypeWhile;
        p.conditional.size = 1;
        cudaGraphNode_t loop;
        CUDA(cudaGraphAddNode(&loop, graph, nullptr, nullptr, 0, &p));
        node_count(graph, 1);
        body = p.conditional.phGraph_out[0];
    }

    cudaGraphNode_t previous = nullptr;
    auto add = [&](void *fn, void **params) {
        cudaKernelNodeParams p{};
        p.func = fn;
        p.gridDim = p.blockDim = dim3(1);
        p.kernelParams = params;
        cudaGraphNode_t next;
        CUDA(cudaGraphAddKernelNode(&next, body, previous ? &previous : nullptr, previous ? 1 : 0, &p));
        previous = next;
    };
    void *a[] = {&s};
    void *b[] = {&s, &handle, &looping};
    const unsigned count = looping ? UNROLL : STEPS;
    for (unsigned i = 0; i < count; ++i) {
        add(reinterpret_cast<void *>(cadence_first), a);
        add(reinterpret_cast<void *>(cadence_last), b);
    }
    node_count(body, 2 * count);
    cudaGraphExec_t exec;
    CUDA(cudaGraphInstantiate(&exec, graph, 0));
    return exec;
}

static void verify(const State &s, int id) {
    require(s.count == STEPS && s.error == 0, "completed steps", id);
    unsigned x = 1;
    Tick prior = 0;
    for (unsigned i = 0; i < STEPS; ++i) {
        const Row &r = s.rows[i];
        x = advance_word(x);
        require(r.a == x, "first output", id, i);
        x = advance_word(x);
        require(r.b == x, "second output", id, i);
        require(r.start && prior <= r.start && r.start <= r.pre && r.pre <= r.end,
                "timestamp order", id, i);
        require((i + 1) % UNROLL == 0 || r.pre == r.end, "nonboundary bracket", id, i);
        prior = r.end;
    }
    require(s.value == x && prior > s.rows[0].start, "final state", id);
}

static char arm(int id) {
    const int group = id / WIDTH - 1;
    return (group >= 0 && group % 2 ? "WFFW" : "FWWF")[id % WIDTH];
}

int main(int argc, char **argv) {
    const bool traced = argc == 3 && std::strcmp(argv[1], "--cupti") == 0;
    if (argc != 1 && !traced) {
        std::fprintf(stderr, "Usage: loop [--cupti NEW_FILE]\n");
        return 2;
    }
    FILE *activity = nullptr;
    if (traced) {
        const int rc = graph_trace::init();
        if (rc) {
            std::fprintf(stderr, "CUPTI initialization failed rc=%d\n", rc);
            return rc;
        }
        std::fprintf(stderr, "CUPTI provider=%s\n", graph_trace::provider());
        activity = std::fopen(argv[2], "wx");
        if (!activity) {
            std::perror("CUPTI output");
            return 4;
        }
    }
    int device, runtime, driver;
    cudaDeviceProp prop{};
    CUDA(cudaGetDevice(&device));
    CUDA(cudaGetDeviceProperties(&prop, device));
    CUDA(cudaRuntimeGetVersion(&runtime));
    CUDA(cudaDriverGetVersion(&driver));
    cudaStream_t stream;
    cudaEvent_t begin, end;
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA(cudaEventCreate(&begin));
    CUDA(cudaEventCreate(&end));
    State *s, *host;
    CUDA(cudaMalloc(&s, sizeof(State)));
    CUDA(cudaMallocHost(&host, (LAUNCHES + 1) * sizeof(State)));
    host[LAUNCHES] = State{};
    host[LAUNCHES].value = 1;
    cudaGraph_t flat_graph, loop_graph;
    const auto flat = make_graph(s, 0, flat_graph);
    const auto loop = make_graph(s, 1, loop_graph);
    if (traced) {
        const int rc = graph_trace::start(LAUNCHES * STEPS * 2u);
        if (rc) {
            std::fprintf(stderr, "CUPTI start failed rc=%d\n", rc);
            std::fclose(activity);
            return rc;
        }
    }
    Tick elapsed[LAUNCHES]{};
    for (int id = 0; id < LAUNCHES; ++id) {
        CUDA(cudaMemcpyAsync(s, host + LAUNCHES, sizeof(State), cudaMemcpyHostToDevice, stream));
        CUDA(cudaStreamSynchronize(stream));
        const auto graph = arm(id) == 'W' ? loop : flat;
        CUDA(cudaEventRecord(begin, stream));
        CUDA(cudaGraphLaunch(graph, stream));
        CUDA(cudaEventRecord(end, stream));
        CUDA(cudaMemcpyAsync(host + id, s, sizeof(State), cudaMemcpyDeviceToHost, stream));
        CUDA(cudaStreamSynchronize(stream));
        float ms;
        CUDA(cudaEventElapsedTime(&ms, begin, end));
        require(std::isfinite(ms) && ms > 0.0f, "event interval", id);
        elapsed[id] = static_cast<Tick>(static_cast<double>(ms) * 1000000.0 + 0.5);
        verify(host[id], id);
    }
    int trace_status = 0;
    if (traced) {
        trace_status = graph_trace::stop(activity);
        if (std::fclose(activity)) trace_status = 4;
    }
    CUDA(cudaGraphExecDestroy(loop));
    CUDA(cudaGraphExecDestroy(flat));
    CUDA(cudaGraphDestroy(loop_graph));
    CUDA(cudaGraphDestroy(flat_graph));
    CUDA(cudaEventDestroy(end));
    CUDA(cudaEventDestroy(begin));
    CUDA(cudaFree(s));
    CUDA(cudaStreamDestroy(stream));

    std::printf("CADENCE v=1 runtime=%d driver=%d cc=%d sms=%d groups=%d warm=%d iters=%u unroll=%u steps=%u gpu=%s\n",
                runtime, driver, prop.major * 10 + prop.minor, prop.multiProcessorCount,
                GROUPS, WIDTH, ITERATIONS, UNROLL, STEPS, prop.name);
    for (int id = 0; id < LAUNCHES; ++id) {
        std::printf("RUN id=%d group=%d pos=%d arm=%c event_ns=%llu\n",
                    id, id / WIDTH - 1, id % WIDTH, arm(id), elapsed[id]);
        const Tick start = host[id].rows[0].start;
        for (unsigned i = 0; i < STEPS; ++i) {
            const Row &r = host[id].rows[i];
            std::printf("D %u %llu %llu %llu %u %u\n", i, r.start-start, r.pre-start, r.end-start, r.a, r.b);
        }
    }
    CUDA(cudaFreeHost(host));
    if (trace_status) {
        std::fprintf(stderr, "CUPTI activity incomplete rc=%d\n", trace_status);
        return trace_status;
    }
    std::printf("PASS launches=%d steps=%u kernels=%u\n", LAUNCHES, LAUNCHES * STEPS, 2 * LAUNCHES * STEPS);
    return std::fflush(stdout) == 0 && !std::ferror(stdout) ? 0 : 4;
}
