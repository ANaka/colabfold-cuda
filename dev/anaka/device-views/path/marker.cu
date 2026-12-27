// Keep the two numeric edits independent and the number of source lines fixed.
extern "C" __attribute__((noinline)) unsigned host_tag(unsigned x) {
    return x + 11u;
}

#if ANONYMOUS
namespace {
#endif
__device__ __noinline__ unsigned adjust(unsigned x) {
    return x + 17u;
}
#if ANONYMOUS
}
#endif

__global__ void write_marker(unsigned *out, unsigned x) {
    *out = adjust(x);
}
