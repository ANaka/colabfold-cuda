// Optional, one concurrent-kernel activity window per process. Linux, C++17, -ldl.
#pragma once
#include <cuda_runtime.h>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <new>
#if __has_include(<cupti.h>)
#include <cupti.h>
#endif

namespace graph_trace {
#if CUDART_VERSION == 13000 && defined(CUPTI_API_VERSION) && CUPTI_API_VERSION == 130001
namespace detail {
struct Row {
    uint64_t start, end, node;
    uint32_t graph, corr, device, ctx, stream;
    int gx, gy, gz, bx, by, bz;
    char name[96];
};
struct Session {
    void *lib = nullptr;
    const char *path = nullptr;
    decltype(&cuptiGetVersion) version = nullptr;
    decltype(&cuptiActivityRegisterCallbacks) callbacks = nullptr;
    decltype(&cuptiActivityGetNextRecord) next = nullptr;
    decltype(&cuptiActivityGetNumDroppedRecords) drops = nullptr;
    decltype(&cuptiActivityEnable) enable = nullptr;
    decltype(&cuptiActivityDisable) disable = nullptr;
    decltype(&cuptiActivityFlushAll) flush = nullptr;
    std::mutex lock;
    std::atomic<bool> bad{false};
    std::unique_ptr<Row[]> rows;
    size_t limit = 0, seen = 0, zero = 0, graph = 0, graphZero = 0, untimed = 0;
    bool ready = false, active = false;
};
// CUPTI retains both callbacks. Keep their state and the loaded library until process exit.
inline Session& session() { static auto *s = new Session; return *s; }

template<class Fn>
bool load(Fn& f, const char *key) {
    f = reinterpret_cast<Fn>(dlsym(session().lib, key));
    return f != nullptr;
}
inline void CUPTIAPI request(uint8_t **buf, size_t *size, size_t *maxRecords) {
    *maxRecords = 0;
    *size = 8u << 20;
    *buf = static_cast<uint8_t*>(std::malloc(*size));
    if (!*buf) { *size = 0; session().bad = true; }
}
inline void CUPTIAPI complete(CUcontext, uint32_t, uint8_t *buf, size_t size, size_t valid) {
    std::unique_ptr<uint8_t, decltype(&std::free)> storage(buf, std::free);
    if (!valid) return;
    auto& s = session();
    std::lock_guard<std::mutex> guard(s.lock);
    if (!buf || valid > size || !s.rows) { s.bad = true; return; }
    CUpti_Activity *a = nullptr;
    CUptiResult status;
    while ((status = s.next(buf, valid, &a)) == CUPTI_SUCCESS) {
        if (!a) { s.bad = true; return; }
        if (a->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL &&
            a->kind != CUPTI_ACTIVITY_KIND_KERNEL) continue;
        if (a->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) s.bad = true;
        auto *k = reinterpret_cast<const CUpti_ActivityKernel10*>(a);
        // Neither correlation ID nor graph metadata determines inclusion.
        const size_t index = s.seen++;
        s.zero += k->correlationId == 0;
        s.graph += k->graphId != 0;
        s.graphZero += k->graphId != 0 && k->correlationId == 0;
        s.untimed += k->start == 0 || k->end <= k->start;
        if (index >= s.limit) { s.bad = true; continue; }
        auto& r = s.rows[index];
        r = {k->start,k->end,k->graphNodeId,k->graphId,k->correlationId,
             k->deviceId,k->contextId,k->streamId,k->gridX,k->gridY,k->gridZ,
             k->blockX,k->blockY,k->blockZ,{}};
        if (!k->name || !*k->name || std::strlen(k->name) >= sizeof(r.name) ||
            std::strpbrk(k->name, " \t\n\r")) {
            s.bad = true;
            std::strcpy(r.name, "?");
        } else std::strcpy(r.name, k->name);
    }
    if (status != CUPTI_ERROR_MAX_LIMIT_REACHED) s.bad = true;
}
} // namespace detail

inline const char *provider() { return detail::session().path; }
inline int init() {
    auto& s = detail::session();
    if (s.lib) return 1;
    s.lib = dlopen("libcupti.so.13", RTLD_NOW | RTLD_LOCAL);
    using detail::load;
    uint32_t version = 0;
    Dl_info info{};
    if (!s.lib || !load(s.version,"cuptiGetVersion") ||
        s.version(&version) != CUPTI_SUCCESS || version != CUPTI_API_VERSION ||
        !load(s.callbacks,"cuptiActivityRegisterCallbacks") ||
        !load(s.next,"cuptiActivityGetNextRecord") ||
        !load(s.drops,"cuptiActivityGetNumDroppedRecords") ||
        !load(s.enable,"cuptiActivityEnable") || !load(s.disable,"cuptiActivityDisable") ||
        !load(s.flush,"cuptiActivityFlushAll") ||
        !dladdr(reinterpret_cast<void*>(s.next), &info) || !info.dli_fname ||
        s.callbacks(detail::request, detail::complete) != CUPTI_SUCCESS) return 77;
    s.path = info.dli_fname;
    s.ready = true;
    return 0;
}
inline int start(size_t expected) {
    auto& s = detail::session();
    if (!s.ready || s.rows || !expected || expected > (1u << 20)) return 1;
    s.rows.reset(new(std::nothrow) detail::Row[expected]);
    s.limit = expected;
    size_t drops = 0;
    if (!s.rows || cudaDeviceSynchronize() != cudaSuccess ||
        s.flush(0) != CUPTI_SUCCESS || s.drops(nullptr,0,&drops) != CUPTI_SUCCESS ||
        drops || s.bad || s.seen) return 1;
    if (s.enable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) != CUPTI_SUCCESS) return 77;
    s.active = true;
    return 0;
}
inline int stop(FILE *out) {
    auto& s = detail::session();
    if (!s.active) return 1;
    s.active = false;
    // Never hold the callback lock while flushing or disabling.
    if (cudaDeviceSynchronize() != cudaSuccess) s.bad = true;
    if (s.flush(0) != CUPTI_SUCCESS) s.bad = true;
    if (s.disable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) != CUPTI_SUCCESS) s.bad = true;
    if (s.flush(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED) != CUPTI_SUCCESS) s.bad = true;
    size_t drops = 0;
    if (s.drops(nullptr,0,&drops) != CUPTI_SUCCESS) s.bad = true;
    std::lock_guard<std::mutex> guard(s.lock);
    if (!out) return 1;
    const bool invalid = s.bad || s.seen != s.limit || drops || s.untimed;
    if (std::fprintf(out,"T 1 %zu %zu %zu %zu %zu %zu %zu %d\n",
            s.limit,s.seen,s.zero,s.graph,s.graphZero,s.untimed,drops,int(invalid)) < 0) return 1;
    for (size_t i = 0; i < s.seen && i < s.limit; ++i) {
        const auto& r = s.rows[i];
        if (std::fprintf(out,"K %" PRIu64 " %" PRIu64 " %" PRIu64
                " %u %u %u %u %u %d %d %d %d %d %d %s\n",
                r.start,r.end,r.node,r.graph,r.corr,r.device,r.ctx,r.stream,
                r.gx,r.gy,r.gz,r.bx,r.by,r.bz,r.name) < 0) return 1;
    }
    if (std::fflush(out) || std::ferror(out)) return 1;
    return invalid ? 1 : 0;
}
#else
inline const char *provider() { return nullptr; }
inline int init() { return 77; }
inline int start(size_t) { return 77; }
inline int stop(FILE*) { return 77; }
#endif
} // namespace graph_trace
