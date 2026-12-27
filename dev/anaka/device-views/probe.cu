#include "marker.cuh"
__global__ void write_marker(unsigned *marker_out) {
    marker_out[0] = TOY_CONTEXT;
    marker_out[1] = TOY_NESTED;
}
