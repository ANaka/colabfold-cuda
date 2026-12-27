// CUDA 13. One binary, four graphs, two single-thread kernels, no profiler.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>

using Tick = unsigned long long;
constexpr unsigned STEPS = 256;
constexpr int WIDTH = 4, WARM = 4, GROUPS = 16, LAUNCHES = (WARM + GROUPS) * WIDTH;
static_assert(sizeof(unsigned) == 4 && sizeof(Tick) == 8);

struct Row {
    Tick start, pre, end;
    unsigned a, b;
};
struct State {
    Row rows[STEPS];
    unsigned value, count, error;
};
static_assert(sizeof(Row) == 32);

__device__ __forceinline__ Tick stamp() {
    Tick t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) : : "memory");
    return t;
}

__host__ __device__ unsigned advance_word(unsigned x) {
    return x * 1664525u + 1013904223u;
}

extern "C" __global__ void turns_first(State *s) {
    const Tick start = stamp();
    const unsigned i = s->count;
    if (i >= STEPS) {
        s->error = 1;
        return;
    }
    s->rows[i].start = start;
    s->rows[i].a = advance_word(s->value);
}

extern "C" __global__ void turns_last(State *s, cudaGraphConditionalHandle handle,
                                       unsigned looping, unsigned unroll) {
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
    const unsigned next = i + 1;
    s->count = next;
    // Sample at identical positions even in the W8 body and both flat graphs.
    const bool sample = (next & 3u) == 0;
    Tick pre = 0;
    if (sample) {
        const bool update = looping && (next & (unroll - 1u)) == 0;
        const unsigned again = next < STEPS;
        pre = stamp();
        if (update) cudaGraphSetConditional(handle, again);
    }
    const Tick end = stamp();
    r.pre = sample ? pre : end;
    r.end = end;
}

// Keep the original turns.cu prefix through both kernels byte-for-byte.
#include <cstring>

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

struct Arm {
    const char *name;
    unsigned looping, body_steps, interval;
};
constexpr Arm arms[WIDTH] = {
    {"W44", 1, 4, 4}, {"W84", 1, 8, 4}, {"W88", 1, 8, 8}, {"F88", 0, 8, 8}
};

// KITE's W84 writes true at the midpoint, then writes again before returning.
// A=W44, B=W84, C=W88, D=F88. One warm square and four timed squares.
static int condition(int id) {
    constexpr int square[WIDTH][WIDTH] = {
        {0, 1, 3, 2}, {1, 2, 0, 3}, {2, 3, 1, 0}, {3, 0, 2, 1}
    };
    return square[(id / WIDTH) % WIDTH][id % WIDTH];
}

static cudaGraphExec_t make_graph(State *s, unsigned looping, unsigned body_steps,
                                  unsigned interval, cudaGraph_t &graph) {
    require(looping <= 1 && (body_steps == 4 || body_steps == 8) &&
            (interval == 4 || interval == 8) && body_steps % interval == 0, "graph condition");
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
    // turns_last uses its fourth argument only as the update interval.
    void *b[] = {&s, &handle, &looping, &interval};
    const unsigned count = looping ? body_steps : STEPS;
    for (unsigned i = 0; i < count; ++i) {
        add(reinterpret_cast<void *>(turns_first), a);
        add(reinterpret_cast<void *>(turns_last), b);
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
        require((i + 1) % 4 == 0 || r.pre == r.end, "unsampled bracket", id, i);
        prior = r.end;
    }
    require(s.value == x && prior > s.rows[0].start, "final state", id);
}

int main(int argc, char **argv) {
    require(argc == 2, "argument count");
    const bool reverse = std::strcmp(argv[1], "reverse") == 0;
    require(reverse || std::strcmp(argv[1], "forward") == 0, "creation order");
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
    cudaGraph_t graphs[WIDTH]{};
    cudaGraphExec_t execs[WIDTH]{};
    for (int slot = 0; slot < WIDTH; ++slot) {
        const int i = reverse ? WIDTH - 1 - slot : slot;
        execs[i] = make_graph(s, arms[i].looping, arms[i].body_steps, arms[i].interval, graphs[i]);
    }

    Tick elapsed[LAUNCHES]{};
    for (int id = 0; id < LAUNCHES; ++id) {
        CUDA(cudaMemcpyAsync(s, host + LAUNCHES, sizeof(State), cudaMemcpyHostToDevice, stream));
        CUDA(cudaStreamSynchronize(stream));
        const auto graph = execs[condition(id)];
        CUDA(cudaEventRecord(begin, stream));
        CUDA(cudaGraphLaunch(graph, stream));
        CUDA(cudaEventRecord(end, stream));
        CUDA(cudaMemcpyAsync(host + id, s, sizeof(State), cudaMemcpyDeviceToHost, stream));
        CUDA(cudaStreamSynchronize(stream));
        float ms;
        CUDA(cudaEventElapsedTime(&ms, begin, end));
        require(std::isfinite(ms) && ms > 0.0f, "event interval", id);
        elapsed[id] = static_cast<Tick>(static_cast<double>(ms) * 1000000.0 + 0.5);
        require(elapsed[id] != 0, "rounded event interval", id);
        verify(host[id], id);
    }
    for (int i = 0; i < WIDTH; ++i) {
        CUDA(cudaGraphExecDestroy(execs[i]));
        CUDA(cudaGraphDestroy(graphs[i]));
    }
    CUDA(cudaEventDestroy(end));
    CUDA(cudaEventDestroy(begin));
    CUDA(cudaFree(s));
    CUDA(cudaStreamDestroy(stream));

    std::printf("MIDPOINT v=1 runtime=%d driver=%d cc=%d sms=%d groups=%d warm=%d steps=%u creation=%s gpu=%s\n",
                runtime, driver, prop.major * 10 + prop.minor, prop.multiProcessorCount,
                GROUPS, WARM * WIDTH, STEPS, argv[1], prop.name);
    for (int id = 0; id < LAUNCHES; ++id) {
        std::printf("RUN id=%d group=%d pos=%d arm=%s event_ns=%llu\n",
                    id, id / WIDTH - WARM, id % WIDTH, arms[condition(id)].name, elapsed[id]);
        const Tick start = host[id].rows[0].start;
        for (unsigned i = 0; i < STEPS; ++i) {
            const Row &r = host[id].rows[i];
            std::printf("D %u %llu %llu %llu %u %u\n", i, r.start-start, r.pre-start, r.end-start, r.a, r.b);
        }
    }
    CUDA(cudaFreeHost(host));
    std::printf("PASS launches=%d steps=%u kernels=%u\n", LAUNCHES, LAUNCHES * STEPS, 2 * LAUNCHES * STEPS);
    return std::fflush(stdout) == 0 && !std::ferror(stdout) ? 0 : 4;
}
