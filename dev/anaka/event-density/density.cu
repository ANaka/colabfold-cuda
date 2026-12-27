// Same-work CUDA timing control. No arguments, input files, profiler or clock changes.
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using Clock = std::chrono::steady_clock;
using Word = std::uint32_t;
constexpr int blocks = 128, threads = 256, launches = 128;
constexpr int words = blocks * threads;
constexpr char conditions[] = "STTS";   // sham, treatment, treatment, sham
constexpr char labels[] = "ABBABAAB";
constexpr int warm = 4 * 8, measured = 32 * warm, batches = warm + measured;
constexpr std::size_t total = std::size_t(batches) * words;

void check(cudaError_t rc, int line) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at line %d. %s\n", line, cudaGetErrorString(rc));
        std::exit(2);
    }
}
#define CUDA(op) check((op), __LINE__)

__global__ void update(Word *slice, Word j) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    slice[i] = 1664525u * slice[i] + 1013904223u + j;
}

struct Row {
    char condition, label;
    int slot, calls, records;
    long long begin_ns, end_ns;
    float event_ms;
};

long long ns(Clock::duration dt) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count();
}

int main() {
    int id, runtime, driver;
    cudaDeviceProp prop{};
    CUDA(cudaGetDevice(&id));
    CUDA(cudaGetDeviceProperties(&prop, id));
    CUDA(cudaRuntimeGetVersion(&runtime));
    CUDA(cudaDriverGetVersion(&driver));

    Row rows[measured]{};
    std::vector<Word> results(total);
    Word *storage;
    cudaStream_t stream;
    cudaEvent_t marks[launches + 1];
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (auto &mark : marks) CUDA(cudaEventCreate(&mark));
    CUDA(cudaMalloc(&storage, total * sizeof(Word)));
    CUDA(cudaMemsetAsync(storage, 0, total * sizeof(Word), stream));
    CUDA(cudaStreamSynchronize(stream));

    Clock::time_point origin{};
    for (int slot = 0; slot < batches; ++slot) {
        const int row = slot - warm;
        const char condition = conditions[(slot / 8) % 4];
        const char label = labels[slot % 8];
        const bool dense = condition == 'T' && label == 'B';
        Word *slice = storage + std::size_t(slot) * words;
        int j = 0, next = 1;
        Clock::time_point begin{}, end{};

        // One launch loop for both labels. No intermediate queries or waits.
        if (row >= 0) begin = Clock::now();
        CUDA(cudaEventRecord(marks[0], stream));
        for (; j < launches; ++j) {
            update<<<blocks, threads, 0, stream>>>(slice, Word(j));
            if (dense && j + 1 < launches) CUDA(cudaEventRecord(marks[next++], stream));
        }
        CUDA(cudaEventRecord(marks[launches], stream));
        CUDA(cudaEventSynchronize(marks[launches]));
        if (row >= 0) end = Clock::now();

        CUDA(cudaGetLastError());
        const int records = next + 1;
        if (j != launches || records != (dense ? launches + 1 : 2)) {
            std::fprintf(stderr, "Schedule error in slice %d\n", slot);
            return 3;
        }
        if (row < 0) continue;
        if (row == 0) origin = begin;
        float ms;
        CUDA(cudaEventElapsedTime(&ms, marks[0], marks[launches]));
        const long long left = ns(begin - origin), right = ns(end - origin);
        if (!std::isfinite(ms) || ms <= 0 || left >= right ||
            (row && left < rows[row-1].end_ns)) {
            std::fprintf(stderr, "Invalid time in slice %d\n", slot);
            return 4;
        }
        rows[row] = {condition, label, slot, j, records, left, right, ms};
    }

    // One copy after all batches. Check the complete output of each distinct slice.
    CUDA(cudaMemcpy(results.data(), storage, total * sizeof(Word), cudaMemcpyDeviceToHost));
    std::uint64_t expected = 0;
    for (int j = 0; j < launches; ++j)
        expected = (1664525ULL * expected + 1013904223ULL + j) & 0xffffffffULL;
    for (std::size_t i = 0; i < total; ++i) {
        if (results[i] != expected) {
            std::fprintf(stderr, "Wrong value in slice %zu at word %zu\n", i / words, i % words);
            return 5;
        }
    }
    for (auto mark : marks) CUDA(cudaEventDestroy(mark));
    CUDA(cudaFree(storage));
    CUDA(cudaStreamDestroy(stream));

    std::printf("GPU %d.%d %d %d %d %s\n", prop.major, prop.minor, prop.multiProcessorCount,
                runtime, driver, prop.name);
    std::printf("RUN %s %s %d %d %d %d %d\n", conditions, labels, warm, measured, blocks, threads, launches);
    for (int i = 0; i < measured; ++i) {
        const Row &r = rows[i];
        std::printf("B %d %c %c %d %d %d %lld %lld %.9g\n", i, r.condition, r.label,
                    r.slot, r.calls, r.records, r.begin_ns, r.end_ns, double(r.event_ms));
    }
    std::printf("PASS %d %zu %u\n", batches, total, unsigned(expected));
    return (std::fflush(stdout) == 0 && !std::ferror(stdout)) ? 0 : 6;
}
