// CUDA 13 host fixture for a paired, synthetic QT16 screen. Include after both kernels.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstring>
#include <vector>

namespace qt16host {
inline bool ok(cudaError_t status, const char *op) {
    if (status == cudaSuccess) return true;
    std::fprintf(stderr, "QT16 %s failed (%s)\n", op, cudaGetErrorString(status));
    return false;
}

struct Buffer {
    static constexpr size_t guard = 512 * 1024;  // over one 64-row QKVG tile
    unsigned char *raw = nullptr;
    size_t size = 0;
    std::vector<unsigned char> original;
    unsigned char *data() const { return raw + guard; }
    bool allocate(size_t bytes) {
        if (raw) return size == bytes;
        size = bytes;
        return ok(cudaMalloc(&raw, size + 2*guard), "allocate") &&
               ok(cudaMemset(raw, 0xa5, guard), "leading guard") &&
               ok(cudaMemset(data() + size, 0x5a, guard), "trailing guard");
    }
    bool upload(const void *host) {
        original.resize(size);
        std::memcpy(original.data(), host, size);
        return ok(cudaMemcpy(data(), original.data(), size, cudaMemcpyHostToDevice), "upload");
    }
    bool inspect(const char *name, unsigned char *scratch) const {
        for (int side = 0; side < 2; ++side) {
            const unsigned char *g = side ? data() + size : raw;
            if (!ok(cudaMemcpy(scratch, g, guard, cudaMemcpyDeviceToHost), "guard read")) return false;
            for (size_t i = 0; i < guard; ++i) {
                if (scratch[i] == (side ? 0x5a : 0xa5)) continue;
                std::fprintf(stderr, "QT16 %s %s guard changed at %zu\n",
                             name, side ? "trailing" : "leading", i);
                return false;
            }
        }
        if (!original.empty()) {
            if (!ok(cudaMemcpy(scratch, data(), size, cudaMemcpyDeviceToHost), "input read")) return false;
            if (std::memcmp(scratch, original.data(), size)) {
                std::fprintf(stderr, "QT16 %s input changed\n", name);
                return false;
            }
        }
        return true;
    }
    bool release() {
        auto *ptr = raw;
        raw = nullptr;
        std::vector<unsigned char>().swap(original);
        return !ptr || ok(cudaFree(ptr), "free");
    }
};

struct Fixture {
    static constexpr int tokens = 1000, samples = 5, heads = 16, width = heads * 48;
    static constexpr int pitch = 4 * width, stride8 = 1024, items = 128;
    static constexpr size_t out_bytes = samples * tokens * width * sizeof(__half);
    static constexpr unsigned normal_seed = 10243u, mask_seed = 982451653u;
    __half *out = nullptr;  // contiguous [5][1000][16][48], all elements live

    Fixture() = default;
    Fixture(const Fixture &) = delete;
    Fixture &operator=(const Fixture &) = delete;
    ~Fixture() { release(); }

    bool setup(unsigned seed = normal_seed) {
        ready = false;
        if (!ok(cudaDeviceSynchronize(), "before setup") ||
            !packed.allocate(4*out_bytes) || !bias.allocate(heads*tokens*stride8) ||
            !offset.allocate(width*sizeof(float)) || !result.allocate(out_bytes)) return false;
        out = reinterpret_cast<__half *>(result.data());
        if (!initialize(seed) || !descriptors()) return false;
        if (!ok(cudaFuncSetAttribute(tk90::tok90_5s2qK<false,48,true,2,true>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, tk90::Lay5s2qB8::BYTES), "base smem") ||
            !ok(cudaFuncSetAttribute(tk90::tok90_QT16K, cudaFuncAttributeMaxDynamicSharedMemorySize,
                    tk90::LayQT16::BYTES), "candidate smem") ||
            !ok(cudaGetSymbolAddress(&flags[0], fl90::LF_FL_PVOVF), "PV flag") ||
            !ok(cudaGetSymbolAddress(&flags[1], tk90::TOK_S192_OVF_MASK), "S192 mask") ||
            !ok(cudaGetSymbolAddress(&flags[2], tk90::TOK_S192_OVF_MAX), "S192 max")) return false;
        ready = reset_output() && clear_overflow() && ok(cudaDeviceSynchronize(), "finish setup");
        return ready;
    }

    bool reset_output(cudaStream_t stream = nullptr) const {
        return out && ok(cudaMemsetAsync(out, 0xff, out_bytes, stream), "poison output");
    }
    bool clear_overflow(cudaStream_t stream = nullptr) const {
        for (void *f : flags)
            if (!f || !ok(cudaMemsetAsync(f, 0, sizeof(unsigned), stream), "clear overflow")) return false;
        return true;
    }
    bool check_overflow() const {
        if (!ready || !ok(cudaDeviceSynchronize(), "overflow sync")) return false;
        unsigned v[3]{};
        for (int i = 0; i < 3; ++i)
            if (!ok(cudaMemcpy(v+i, flags[i], sizeof(unsigned), cudaMemcpyDeviceToHost), "overflow read"))
                return false;
        if (!(v[0] | v[1] | v[2])) return true;
        std::fprintf(stderr, "QT16 overflow PV=%u S192 mask=%#x max=%u\n", v[0], v[1], v[2]);
        return false;
    }
    bool check_guards() const {
        std::vector<unsigned char> scratch(packed.size); // QKVG is the largest allocation
        return ready && ok(cudaDeviceSynchronize(), "guard sync") &&
               packed.inspect("QKVG", scratch.data()) && bias.inspect("B8", scratch.data()) &&
               offset.inspect("query bias", scratch.data()) && result.inspect("output", scratch.data());
    }
    bool release() {
        ready = false;
        out = nullptr;
        for (void *&f : flags) f = nullptr;
        bool success = true;
        for (auto *b : {&result, &offset, &bias, &packed}) success &= b->release();
        return success;
    }

    // Both kernels retain the device hooks. These graph launches use ordinary dependencies.
    bool launch(bool alt, bool prefetch, cudaStream_t stream = nullptr) const {
        if (!ready) return false;
        auto p = params[alt];
        p.biasPre = prefetch;
        // Demand completion between repeated launches reusing each output.
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(items);
        cfg.blockDim = dim3(alt ? tk90::LayQT16::THREADS : tk90::Lay5s2qB8::THREADS);
        cfg.dynamicSmemBytes = alt ? tk90::LayQT16::BYTES : tk90::Lay5s2qB8::BYTES;
        cfg.stream = stream;
        if (alt) return ok(cudaLaunchKernelEx(&cfg, tk90::tok90_QT16K, p, g2), "candidate launch");
        return ok(cudaLaunchKernelEx(&cfg, tk90::tok90_5s2qK<false,48,true,2,true>, p), "base launch");
    }

private:
    bool ready = false;
    Buffer packed, bias, offset, result;
    void *flags[3]{};
    alignas(128) tk90::Params params[2]{};
    alignas(128) CUtensorMap g2{};

    bool initialize(unsigned seed) {
        unsigned state = seed ? seed : 1;
        auto random = [&]() {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            return state;
        };
        auto unit = [&]() { return (2 * int(random() >> 21) - 2047) * (1.f / 2048.f); };
        std::vector<__half> data(samples * tokens * pitch);
        constexpr float amplitude[] = {0.625f, 0.625f, 0.75f, 2.f};
        for (int row = 0; row < samples*tokens; ++row)
            for (int c = 0; c < pitch; ++c)
                data[row*pitch + c] = __float2half_rn(unit() * amplitude[c/width]);
        float qb[width];
        for (float &x : qb) x = unit() * 0.125f;

        // Within each group of 16 keys, pack (0,1,8,9), (2,3,10,11), ...
        // Mask stress makes padded keys attractive. One in four maxima is in the last tile.
        std::vector<unsigned char> codes(bias.size);
        for (int row = 0; row < heads*tokens; ++row) {
            int peak = row % 4 == 0 ? 960 + random()%40 : random()%tokens;
            for (int k = 0; k < stride8; ++k) {
                const int c = (k & ~15) + 2*(k & 6) + ((k & 8) >> 2) + (k & 1);
                const int live = k == peak ? 0 : 112 + random()%96;
                codes[row*stride8 + c] = k < tokens ? live : (seed == mask_seed ? 0 : 255);
            }
        }
        return packed.upload(data.data()) && bias.upload(codes.data()) && offset.upload(qb);
    }

    bool descriptors() {
        void *ptr = nullptr;
        cudaDriverEntryPointQueryResult query{};
        if (!ok(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000,
                    cudaEnableDefault, &query), "get encoder")) return false;
        if (!ptr || query != cudaDriverEntryPointSuccess) {
            std::fprintf(stderr, "QT16 tensor map encoder unavailable\n");
            return false;
        }
        auto encode = reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(ptr);
        auto map = [&](CUtensorMap &m, unsigned x, unsigned y, unsigned z, CUtensorMapSwizzle sw) {
            const bool bytes = sw == CU_TENSOR_MAP_SWIZZLE_64B;
            const cuuint64_t dims[] = {cuuint64_t(bytes ? stride8 : pitch), tokens,
                                       cuuint64_t(bytes ? heads : samples)};
            const cuuint64_t step = bytes ? stride8 : pitch * sizeof(__half);
            const cuuint64_t strides[] = {step, tokens*step};
            const cuuint32_t box[] = {x,y,z}, elem[] = {1,1,1};
            CUresult rc = encode(&m, bytes ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
                3, bytes ? bias.data() : packed.data(), dims, strides, box, elem,
                CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            if (rc == CUDA_SUCCESS) return true;
            std::fprintf(stderr, "QT16 map %ux%ux%u sw=%d failed (%d)\n", x, y, z, int(sw), int(rc));
            return false;
        };
        for (int alt = 0; alt < 2; ++alt) {
            auto &p = params[alt];
            p.out = out;
            p.qBias = reinterpret_cast<const float *>(offset.data());
            p.outRowStride = tokens * width;
            p.outPosStride = width;
            p.n = tokens;
            p.heads = heads;
            p.rows = samples;
            p.items = items;
            p.scale = 0.14433756729740644f; // 1/sqrt(48)
            p.e8 = 0.f;
            p.halfEpi = true;
            p.s192D = 10.f;
            p.rem = 1;
            if (!map(p.mq32, 48, 64, alt ? 3 : 5, CU_TENSOR_MAP_SWIZZLE_128B) ||
                !map(p.mg, 48, 64, alt ? 3 : 5, CU_TENSOR_MAP_SWIZZLE_NONE) ||
                !map(p.mb, 64, alt ? 256 : 64, 1, CU_TENSOR_MAP_SWIZZLE_64B)) return false;
        }
        return map(params[0].mq, 16, 64, 1, CU_TENSOR_MAP_SWIZZLE_32B) &&
               map(params[1].mq, 48, 64, 2, CU_TENSOR_MAP_SWIZZLE_128B) &&
               map(g2, 48, 64, 2, CU_TENSOR_MAP_SWIZZLE_NONE);
    }
};
} // namespace qt16host
