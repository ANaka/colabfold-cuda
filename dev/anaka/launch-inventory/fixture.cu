#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <climits>
#include <vector>
#define CHECK(expr) do { cudaError_t code = (expr); if (code != cudaSuccess) { \
    fprintf(stderr,"CUDA line %d: %s\n",__LINE__,cudaGetErrorString(code)); return 2; } } while (0)

__global__ void launch_inventory_u32(unsigned *out, unsigned n, unsigned step) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) out[j] = j + step;
}

int main(int argc, char **argv) {
    static_assert(sizeof(unsigned) == 4);
    if (argc != 2) return 2;
    int devices = 0;
    CHECK(cudaGetDeviceCount(&devices));
    if (devices != 1) { fprintf(stderr,"Expected one GPU\n"); return 3; }
    cudaDeviceProp gpu{};
    CHECK(cudaGetDeviceProperties(&gpu,0));
    if (strcmp(gpu.name,"Tesla T4") || gpu.major != 7 || gpu.minor != 5 || gpu.multiProcessorCount != 40) {
        return 3;
    }
    cudaFuncAttributes attr{};
    CHECK(cudaFuncGetAttributes(&attr,reinterpret_cast<const void*>(launch_inventory_u32)));
    if (attr.binaryVersion != 75) return 4;
    constexpr unsigned width=256, capacity=131072, launches=16;
    struct Job { unsigned n, step; };
    constexpr Job A{65535,1}, B{65536,1}, C{131072,1}, D{131072,2};
    constexpr Job plan[] = {A,B,C,D, A,B,B,D, A,A,C,D, A,B,C,C};
    static_assert(sizeof(plan) / sizeof(Job) == launches);
    std::vector<unsigned> h(capacity * launches, UINT_MAX);
    const size_t bytes = h.size() * sizeof(unsigned);
    unsigned *d = nullptr;
    CHECK(cudaMalloc(&d,bytes));
    CHECK(cudaMemcpy(d,h.data(),bytes,cudaMemcpyHostToDevice));
    for (unsigned i=0; i<launches; ++i) {
        unsigned n=plan[i].n;
        launch_inventory_u32<<<(n+width-1)/width,width>>>(d+i*capacity,n,plan[i].step);
        CHECK(cudaGetLastError());
    }
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(h.data(),d,bytes,cudaMemcpyDeviceToHost));
    CHECK(cudaFree(d));

    FILE *out = fopen(argv[1],"wx");
    if (!out) return 5;
    // Decode only the resulting words. The independent Python check compares to the launch plan.
    for (unsigned i=0; i<launches; ++i) {
        const unsigned *row = h.data()+i*capacity;
        unsigned n=0, step=row[0];
        while (n<capacity && row[n]!=UINT_MAX) ++n;
        if (n==0 || (step!=1 && step!=2)) return 6;
        unsigned long long sum=0;
        for (unsigned j=0; j<capacity; ++j) {
            if (row[j] != (j<n ? j+step : UINT_MAX)) {
                fprintf(stderr,"bad output launch %u word %u\n",i,j); return 7;
            }
            sum+=row[j];
        }
        fprintf(out,"RESULT i=%u n=%u step=%u checked=%u sum=%llu\n",i,n,step,capacity,sum);
    }
    bool ok = !ferror(out);
    return fclose(out) || !ok;
}
