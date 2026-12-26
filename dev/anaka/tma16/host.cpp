// Standalone C++17 address proof. Does not include any CUDA headers.
#include "layout.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>
using namespace copy16;

static void require(bool valid, const char* detail) {
    if (!valid) throw std::runtime_error(detail);
}

template<int Mode>
static void test(Shape s, int fault = 0) {
    std::vector<unsigned char> seen(s.n*s.n);
    int requests = 0, skipped = 0;
    const int body = (s.n - s.n%64)*s.n / 64;
    const int tiles = body + s.n/4;
    require(tiles == s.tiles(), "tile count");
    for (int id = 0; id < tiles; ++id) {
        const bool edge = id >= body;
        Tile t = tile(s, id);
        Box d = descriptor(s, Mode, edge);
        require(d.rank == (Mode == Join ? 4u : 3u), "rank");
        if (fault == 1) d.stride[2] = 64;
        if (fault == 2) std::swap(d.stride[0], d.stride[1]);
        if (fault == 3) d.dims[1] += 8;
        if (fault == 4) d.box[3] = 1;
        if (fault == 5 && edge) ++t.b;
        for (int g = 0; g < s.groups(); ++g) {
            // Every 128-byte row covered here has exactly one contiguous sequence of 64 words.
            std::array<bool,128> lines{};
            auto issue = [&](unsigned disp, unsigned x, unsigned y, unsigned z, unsigned u) {
                ++requests;
                require(d.box[0] == 64 && !(disp % 1024) && x + 64 <= d.dims[0], "misaligned line");
                int line = disp / 128;
                for (unsigned q = u; q < u + d.box[3]; ++q)
                for (unsigned k = z; k < z + d.box[2]; ++k)
                for (unsigned j = y; j < y + d.box[1]; ++j, ++line) {
                    require(line < 128 && !lines[line], "duplicate/oversize");
                    lines[line] = true;
                    int r = line % 64;
                    int a = edge ? 4*(id-body) + r/16 : id/(s.n/64);
                    int b = edge ? s.n - s.n%64 + r%16 : (id%(s.n/64))*64 + r;
                    int channel = g*128 + 64*(line/64);
                    bool valid = j < d.dims[1] && k < d.dims[2] && q < d.dims[3];
                    require(valid == (a<s.n && b<s.n), "wrong OOB");
                    if (!valid) { ++skipped; continue; }
                    unsigned long long actual = 2*x + j*d.stride[0] + k*d.stride[1] + q*d.stride[2];
                    int correct = 2*((s.transpose ? b*s.n+a : a*s.n+b)*s.channels + channel);
                    require(actual == (unsigned)correct && actual+128 <= (unsigned)s.size()*2, "wrong global address");
                    if (!g && line<64) require(++seen[a*s.n+b] == 1, "overlap");
                }
            };
            commands<Mode>(s, t, g, issue);
            require(std::all_of(lines.begin(), lines.end(), [](bool x){return x;}), "missing shared row");
        }
    }
    for (auto x : seen) require(x == 1, "position omitted");
    require(skipped == (s.n == 200 ? 1600 : 0) * 2 * s.groups(), "zero fill");
    int expected = (Mode == Join ? tiles : 2*tiles + (Mode == Row ? 6*(tiles-body) : 0)) * s.groups();
    require(requests == expected, "request count");
}

int main() {
    // Independent SW128 bit check. A 1024-aligned tile start has zero base offset.
    std::array<bool,Words> seen{};
    for (int ch=0; ch<128; ++ch) for (int r=0; r<64; ++r) {
        int linear = 4096*(ch/64) + 64*r + ch%64;
        int actual = linear ^ (((linear >> 6) & 7) << 3);
        int correct = (ch/64)*4096 + r*64 + (((ch/8)%8) ^ (r%8))*8 + ch%8;
        require(actual == correct && !seen[actual], "bad swizzle");
        seen[actual] = true;
    }
    for (int n : {200,400}) for (int i=0; i<5; ++i) {
        auto s=shape(n,i);
        test<Row>(s); test<Group>(s); test<Join>(s);
        std::printf("PASS n=%d case=%s tiles=%d groups=%d\n", n, label(i), s.tiles(), s.groups());
    }
    for (int m=1; m<=5; ++m) {
        bool rejected=false;
        try { test<Join>(shape(200,4),m); }
        catch (const std::runtime_error& err) {
            std::printf("reject mutation %d %s\n", m, err.what());
            rejected=true;
        }
        require(rejected, "missed mutation");
    }
    std::puts("PASS host geometries=30 mutations=5");
}
