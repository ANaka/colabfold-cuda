#include <cupti.h>
#include <cstdlib>
#include <cstdio>
#include <map>
#include <string>
#include <mutex>
namespace {
std::map<std::string, unsigned long long> counts;
std::mutex guard;
void check(CUptiResult rc) {
  if (rc != CUPTI_SUCCESS) {
    const char* message = nullptr;
    cuptiGetResultString(rc, &message);
    std::fprintf(stderr, "ops trace failed: %s\n", message);
    std::abort();
  }
}
void CUPTIAPI request(uint8_t** ptr, size_t* size, size_t* limit) {
  *size = 8 << 20;
  *ptr = static_cast<uint8_t*>(std::aligned_alloc(8, *size));
  if (!*ptr) std::abort();
  *limit = 0;
}
void CUPTIAPI done(CUcontext ctx, uint32_t stream, uint8_t* buf, size_t, size_t valid) {
  CUpti_Activity* record = nullptr;
  CUptiResult rc;
  std::lock_guard<std::mutex> lock(guard);
  while ((rc = cuptiActivityGetNextRecord(buf, valid, &record)) == CUPTI_SUCCESS) {
    if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)
      ++counts[reinterpret_cast<CUpti_ActivityKernel5*>(record)->name];
  }
  if (rc != CUPTI_ERROR_MAX_LIMIT_REACHED) check(rc);
  size_t dropped = 0;
  check(cuptiActivityGetNumDroppedRecords(ctx, stream, &dropped));
  if (dropped) { std::fprintf(stderr, "lost %zu activity records\n", dropped); std::abort(); }
  std::free(buf);
}
void CUPTIAPI loaded(void*, CUpti_CallbackDomain, CUpti_CallbackId, const void* data) {
  auto* resource = static_cast<const CUpti_ResourceData*>(data);
  auto* module = static_cast<const CUpti_ModuleResourceData*>(resource->resourceDescriptor);
  if (!module || !module->pCubin || !module->cubinSize) std::abort();
  std::string path = std::string(std::getenv("LF_OPS_LOG")) + "." + std::to_string(module->moduleId) + ".cubin";
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f || std::fwrite(module->pCubin, 1, module->cubinSize, f) != module->cubinSize || std::fclose(f))
    std::abort();
}
void finish() {
  check(cuptiActivityFlushAll(0));
  std::lock_guard<std::mutex> lock(guard);
  FILE* f = std::fopen(std::getenv("LF_OPS_LOG"), "w");
  if (!f) std::abort();
  for (auto& [name, calls] : counts) std::fprintf(f, "%llu %s\n", calls, name.c_str());
  if (std::fclose(f)) std::abort();
}
}
extern "C" int InitializeInjection() {
  if (!std::getenv("LF_OPS_LOG")) return 0;
  std::atexit(finish);
  CUpti_SubscriberHandle sub;
  check(cuptiSubscribe(&sub, loaded, nullptr));
  check(cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_LOADED));
  check(cuptiActivityRegisterCallbacks(request, done));
  check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
  return 1;
}
