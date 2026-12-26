#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define CP_INLINE __host__ __device__ __forceinline__
#else
#define CP_INLINE inline
#endif

namespace copy16 {
constexpr int Row = 0, Group = 1, Join = 2;
constexpr int Words = 8192, Bytes = 2 * Words;
struct Shape {
    int n, channels, transpose, flat;
    CP_INLINE int body() const { return n * (n / 64); }
    CP_INLINE int tiles() const { return body() + n / 4; }
    CP_INLINE int groups() const { return channels == 512 ? 3 : 1; }
    CP_INLINE int size() const { return n * n * channels; }
};

// The flat case has a different body descriptor, with the same natural addresses.
inline Shape shape(int n, int which) {
    return {n, which >= 3 ? 512 : 128, which == 1 || which == 4, which == 2};
}
inline const char* label(int which) {
    const char* labels[] = {"direct128", "swap128", "flat128", "direct512", "swap512"};
    return labels[which];
}

struct Box {
    unsigned rank;
    unsigned long long dims[4], stride[3]; // bytes, outer dimensions only
    unsigned box[4];
};

inline Box descriptor(Shape s, int mode, bool edge) {
    const unsigned w = edge ? 16 : 64, h = 64 / w;
    const unsigned long long n = s.n, c = s.channels, p = 2 * c, q = p * n;
    if (mode == Join) {
        return {4, {64, n, n, c / 64}, {s.transpose ? q : p, s.transpose ? p : q, 128},
                {64, w, h, 2}};
    }
    if (s.flat && !edge)
        return {3, {c, n*n, 1, 1}, {p, q*n, 0}, {64, 64, 1, 1}};
    if (mode == Group && edge)
        return {3, {c, n, n, 1}, {s.transpose ? q : p, s.transpose ? p : q, 0},
                {64, w, h, 1}};
    return {3, {c, n, n, 1}, {p, q, 0}, {64, s.transpose ? 1u : w, s.transpose ? w : 1u, 1}};
}

struct Tile {
    int a, b;
    bool edge;
};
CP_INLINE Tile tile(Shape s, int id) {
    const int cols = s.n / 64;
    if (id >= s.body()) return {4 * (id - s.body()), 64 * cols, true};
    return {id / cols, 64 * (id % cols), false};
}

// One command per callback, with shared BYTE displacement and tensor coordinates.
// The host enumerator and device issuer consume this same command stream.
template<int Mode, class Emit>
CP_INLINE void commands(Shape s, Tile t, int group, Emit& emit) {
    if constexpr (Mode == Join) {
        emit(0, 0, t.b, t.a, group * 2);
    } else {
        if (t.edge && Mode == Row) {
#ifdef __CUDACC__
#pragma unroll
#endif
            for (int i = 0; i < 4; ++i) {
                const int y = s.transpose ? t.a + i : t.b;
                const int z = s.transpose ? t.b : t.a + i;
                emit(i*2048,        group*128,      y, z, 0);
                emit(i*2048 + 8192, group*128 + 64, y, z, 0);
            }
        } else {
            const bool flat = s.flat && !t.edge;
            const bool swapped = s.transpose && !t.edge;
            const int y = flat ? t.a*s.n+t.b : swapped ? t.a : t.b;
            const int z = flat ? 0 : swapped ? t.b : t.a;
            emit(0,    group*128,      y, z, 0);
            emit(8192, group*128 + 64, y, z, 0);
        }
    }
}
} // namespace copy16
#undef CP_INLINE
