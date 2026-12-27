// Three strong CUDA entries. Keep a second, fixed call in the target caller.
// ROUTE=0 and ROUTE=1 change only the selected call. ROUTE=2 is a negative test.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#if !defined(ROUTE) || ROUTE < 0 || ROUTE > 2
#error "Choose ROUTE=0, 1 or 2"
#endif

extern "C" __global__ void mark_old(unsigned *out) { *out = 17u; }
extern "C" __global__ void mark_new(unsigned *out) { *out = 29u; }

extern "C" __global__ void mark_peer(unsigned *out) { *out = 43u; }

extern "C" __attribute__((noinline)) void submit_old(unsigned *out) {
    mark_old<<<1, 1>>>(out);
}
extern "C" __attribute__((noinline)) void submit_new(unsigned *out) {
    mark_new<<<1, 1>>>(out + 1);
}
extern "C" __attribute__((noinline, section(".text.fixture"))) void submit_target(unsigned *out) {
    mark_peer<<<1, 1>>>(out + 3);
#if ROUTE != 1
    mark_old<<<1, 1>>>(out + 2);
#endif
#if ROUTE != 0
    mark_new<<<1, 1>>>(out + 2);
#endif
}

static void check(cudaError_t code) {
    if (code != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(code));
        std::exit(2);
    }
}

int main() {
    unsigned *d, h[4]{};
    cudaFuncAttributes attr{};
    check(cudaFuncGetAttributes(&attr, mark_old));
    check(cudaFuncGetAttributes(&attr, mark_new));
    check(cudaFuncGetAttributes(&attr, mark_peer));
    check(cudaMalloc(&d, sizeof h));
    check(cudaMemset(d, 0, sizeof h));
    submit_old(d);
    check(cudaGetLastError());
    submit_new(d);
    check(cudaGetLastError());
    submit_target(d);
    check(cudaGetLastError());
    check(cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost));
    check(cudaFree(d));
    std::printf("route %d old %u new %u target %u peer %u\n", ROUTE, h[0], h[1], h[2], h[3]);
    return h[3] == 43 && h[0] == 17 && h[1] == 29 && h[2] == (ROUTE ? 29u : 17u) ? 0 : 1;
}
