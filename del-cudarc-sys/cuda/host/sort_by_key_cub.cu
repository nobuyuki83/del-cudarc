#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

// If "tmp" is null, only the required size is written to "tmp_bytes" and nothing is sorted.
// The return value is cudaError_t (0: success)
template <typename KEY>
int sort_by_key(
    void* tmp,
    size_t* tmp_bytes,
    const KEY* keys_in,
    KEY* keys_out,
    const uint32_t* vals_in,
    uint32_t* vals_out,
    uint32_t n,
    uint32_t begin_bit,
    uint32_t end_bit,
    cudaStream_t stream)
{
    return static_cast<int>(cub::DeviceRadixSort::SortPairs(
        tmp, *tmp_bytes,
        keys_in, keys_out, vals_in, vals_out,
        n, static_cast<int>(begin_bit), static_cast<int>(end_bit), stream));
}

}  // namespace

extern "C" int cub_sort_by_key_u64_u32(
    void* tmp,
    size_t* tmp_bytes,
    const uint64_t* keys_in,
    uint64_t* keys_out,
    const uint32_t* vals_in,
    uint32_t* vals_out,
    uint32_t n,
    uint32_t begin_bit,
    uint32_t end_bit,
    cudaStream_t stream)
{
    return sort_by_key(
        tmp, tmp_bytes, keys_in, keys_out, vals_in, vals_out, n, begin_bit, end_bit, stream);
}

extern "C" int cub_sort_by_key_u32_u32(
    void* tmp,
    size_t* tmp_bytes,
    const uint32_t* keys_in,
    uint32_t* keys_out,
    const uint32_t* vals_in,
    uint32_t* vals_out,
    uint32_t n,
    uint32_t begin_bit,
    uint32_t end_bit,
    cudaStream_t stream)
{
    return sort_by_key(
        tmp, tmp_bytes, keys_in, keys_out, vals_in, vals_out, n, begin_bit, end_bit, stream);
}
