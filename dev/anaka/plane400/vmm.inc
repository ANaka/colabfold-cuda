#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

// Include at file scope. Keep the same CUDA context current throughout.
// Reserve before capture. Drain all users and destroy graphs before release.
namespace testplane {
namespace plane_vmm {
template<class Fn> inline bool bind(Fn& fn, const char* symbol) {
  void* p = nullptr;
  cudaDriverEntryPointQueryResult state{};
  if (cudaGetDriverEntryPointByVersion(symbol, &p, 12000, cudaEnableDefault, &state)
        != cudaSuccess || state != cudaDriverEntryPointSuccess || !p) return false;
  fn = reinterpret_cast<Fn>(p);
  return true;
}

inline bool device(CUdevice& dev, int& generic) {
  decltype(&cuCtxGetDevice) current{};
  decltype(&cuDeviceGetAttribute) attr{};
  int vmm = 0;
  return bind(current, "cuCtxGetDevice") && bind(attr, "cuDeviceGetAttribute") &&
         current(&dev) == CUDA_SUCCESS &&
         attr(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) == CUDA_SUCCESS &&
         vmm && attr(&generic, CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, dev) == CUDA_SUCCESS;
}
} // namespace plane_vmm

inline bool compression_supported() {
  CUdevice dev{};
  int generic = 0;
  return plane_vmm::device(dev, generic) && generic;
}

class PlaneMemory {
  decltype(&cuMemUnmap) unmap_{};
  decltype(&cuMemAddressFree) free_{};
  decltype(&cuMemRelease) drop_{};
  CUmemGenericAllocationHandle handle_{};
  CUdeviceptr base_{};
  size_t span_ = 0;
  bool held_ = false, reserved_ = false, mapped_ = false;

public:
  PlaneMemory() = default;
  PlaneMemory(const PlaneMemory&) = delete;
  PlaneMemory& operator=(const PlaneMemory&) = delete;
  ~PlaneMemory() { release(); }
  void* data() const { return mapped_ ? reinterpret_cast<void*>(base_) : nullptr; }

  bool reserve(int byteCount, bool compressed) {
    if (held_ || byteCount <= 0) return false;
    CUdevice dev{};
    int generic = 0;
    if (!plane_vmm::device(dev, generic) || (compressed && !generic)) return false;
    using plane_vmm::bind;
    decltype(&cuMemGetAllocationGranularity) gran{};
    decltype(&cuMemCreate) create{};
    decltype(&cuMemGetAllocationPropertiesFromHandle) properties{};
    decltype(&cuMemAddressReserve) address{};
    decltype(&cuMemMap) mapHandle{};
    decltype(&cuMemSetAccess) access{};
    if (!bind(gran, "cuMemGetAllocationGranularity") || !bind(create, "cuMemCreate") ||
        !bind(properties, "cuMemGetAllocationPropertiesFromHandle") ||
        !bind(address, "cuMemAddressReserve") || !bind(mapHandle, "cuMemMap") ||
        !bind(access, "cuMemSetAccess") || !bind(unmap_, "cuMemUnmap") ||
        !bind(free_, "cuMemAddressFree") || !bind(drop_, "cuMemRelease")) return false;

    // One common, power-of-two alignment and physical size for both arms.
    CUmemAllocationProp prop{}, actual{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    size_t align = 0;
    for (int i = 0; i <= int(generic != 0); ++i) {
      prop.allocFlags.compressionType = i ? CU_MEM_ALLOCATION_COMP_GENERIC : CU_MEM_ALLOCATION_COMP_NONE;
      size_t g = 0;
      if (gran(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
          !g || (g & (g - 1))) return false;
      if (g > align) align = g;
    }
    span_ = (size_t(byteCount - 1) / align + 1) * align;
    prop.allocFlags.compressionType = compressed ? CU_MEM_ALLOCATION_COMP_GENERIC : CU_MEM_ALLOCATION_COMP_NONE;
    if (create(&handle_, span_, &prop, 0) != CUDA_SUCCESS) return false;
    held_ = true;
    auto reject = [&]() { release(); return false; };
    if (properties(&actual, handle_) != CUDA_SUCCESS || actual.type != prop.type ||
        actual.location.type != prop.location.type || actual.location.id != dev ||
        actual.allocFlags.compressionType != prop.allocFlags.compressionType) return reject();
    if (address(&base_, span_, align, 0, 0) != CUDA_SUCCESS) return reject();
    reserved_ = true;
    if (!base_ || base_ % align || mapHandle(base_, span_, 0, handle_, 0) != CUDA_SUCCESS) return reject();
    mapped_ = true;
    CUmemAccessDesc rw{};
    rw.location = prop.location;
    rw.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (access(base_, span_, &rw, 1) != CUDA_SUCCESS) return reject();
    return true;
  }

  void release() {
    if (!held_) return;
    // Do not free a still-mapped address range. Retire on any cleanup error.
    bool ok = !mapped_ || unmap_(base_, span_) == CUDA_SUCCESS;
    if (ok && reserved_) ok = free_(base_, span_) == CUDA_SUCCESS;
    if (drop_(handle_) != CUDA_SUCCESS || !ok) {
      std::fprintf(stderr, "FAIL PlaneMemory VMM cleanup\n");
      std::exit(11);
    }
    held_ = reserved_ = mapped_ = false;
  }
};
} // namespace testplane
