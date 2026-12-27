// Insert blank lines after the standalone anchor below.
// Device edit changes the unsigned addend from 17 to 19.
// Launch edit changes the unsigned argument from 41 to 43.
extern "C" __attribute__((noinline)) unsigned host_stamp(unsigned x) { return x + 73u; }
// BLANK_ANCHOR
__device__ __noinline__ unsigned toy_adjust(unsigned x) {
    enum class Factor : unsigned { odd = 3u, even = 5u };
    const Factor factor = (x & 1u) ? Factor::odd : Factor::even;
    const unsigned &input = x;
    unsigned value = input + 17u;
    unsigned &result = value;
    result ^= input * static_cast<unsigned>(factor);
    return result;
}

__global__ void toy_write(unsigned *out, unsigned x) {
    unsigned &destination = *out;
    destination = toy_adjust(x);
}

extern "C" __attribute__((noinline)) void toy_launch(unsigned *out) {
    toy_write<<<1, 1>>>(out, 41u);
}
