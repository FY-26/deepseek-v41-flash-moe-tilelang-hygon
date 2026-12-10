#include <hip/hip_ext.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstring>

// Argument layout used by the BF16 contiguous mode 1000 code object at 3910d3a.
struct __attribute__((packed)) DeviceArguments {
  uint32_t m, n, batch, k;
  void *d;
  const void *c, *a, *b;
  uint32_t stride_d1, stride_d2, stride_c1, stride_c2;
  uint32_t stride_a1, stride_a2, stride_b1, stride_b2;
  float alpha[4], beta[4];
  const float *scale_a, *scale_b;
};

struct __attribute__((packed)) LaunchArguments {
  uint32_t gemm_count;
  const void *device_arguments, *args;
  uint32_t workgroup_mapping, global_split_k;
  const int32_t *expert_ids;
  void *debug;
};

static_assert(sizeof(DeviceArguments) == 128);
static_assert(sizeof(LaunchArguments) == 44);

extern "C" hipError_t load_asm(const char *path, hipModule_t *module, hipFunction_t *kernel) {
  hipError_t result = hipModuleLoad(module, path);
  if (result != hipSuccess) {
    return result;
  }
  result = hipModuleGetFunction(kernel, *module, "DeepGemm_W16A16_BF16_PERCHANNEL_ASM_TN_MT256X256X64_BF16");
  if (result != hipSuccess) {
    (void)hipModuleUnload(*module);
  }
  return result;
}

extern "C" void init_args(
    void *host, uint32_t m, uint32_t n, uint32_t k, const void *x, const void *w,
    void *y, const float *x_scale, const float *w_scale) {
  // The NT kernel's A and B roles are swapped by the DAS contiguous launcher.
  const DeviceArguments payload{
      n, m, 1, k, y, y, w, x, n, m * n, n, m * n, k, n * k, k, m * k,
      {1.0f, 0, 0, 0}, {0, 0, 0, 0}, w_scale, x_scale};
  std::memcpy(host, &payload, sizeof(payload));
  return;
}

extern "C" hipError_t launch_asm(
    hipFunction_t kernel, const void *prepared, const int32_t *meta, uint32_t m, uint32_t n,
    hipStream_t stream) {
  constexpr uint32_t block_threads = 768;
  const uint32_t groups = ((m + 255) / 256) * ((n + 255) / 256);
  LaunchArguments args{1, prepared, nullptr, 1, 1, meta, nullptr};
  size_t size = sizeof(args);
  void *config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args,
                    HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  return hipExtModuleLaunchKernel(
      kernel, groups * block_threads, 1, 1, block_threads, 1, 1,
      0, stream, nullptr, config, nullptr, nullptr, 0);
}
