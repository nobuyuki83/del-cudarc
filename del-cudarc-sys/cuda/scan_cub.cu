#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>
#include <stdint.h>

// If "tmp" is null, only the required size is written to "tmp_bytes" and nothing is computed.
// The return value is cudaError_t (0: success)
extern "C" int cub_exclusive_sum_u32(
    void* tmp,
    size_t* tmp_bytes,
    const uint32_t* vals_in,
    uint32_t* vals_out,
    uint32_t n,
    cudaStream_t stream)
{
    return static_cast<int>(cub::DeviceScan::ExclusiveSum(
        tmp, *tmp_bytes, vals_in, vals_out, n, stream));
}
