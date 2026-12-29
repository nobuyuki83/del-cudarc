#include <stdint.h>



extern "C" __global__
void set_consecutive_sequence(
    uint32_t num_d_out,
    uint32_t* d_out)
{
    int i_d_out = blockDim.x * blockIdx.x + threadIdx.x;
    if( i_d_out >= num_d_out ){ return; }
    //
    d_out[i_d_out] = i_d_out;
}

extern "C" __global__
void shift_array_right(
    uint32_t n,
    const uint32_t* din,
    uint32_t* dout
)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if( i >= n ){ return; }
    //
    if( i == 0 ){ return; }
    dout[i] = din[i-1];
}

extern "C" __global__
void permute(
    unsigned int num_new,
    uint32_t* new2data,
    const uint32_t* new2old,
    const uint32_t* old2data)
{
    int i_new = blockDim.x * blockIdx.x + threadIdx.x;
    if( i_new >= num_new ){ return; }
    //
    int i_old = new2old[i_new];
    new2data[i_new] = old2data[i_old];
}

extern "C" __global__
void set_value_at_mask(
    unsigned int n,
    float* elem2value,
    float set_value,
    const uint32_t* elem2mask,
    uint32_t mask,
    bool is_set_value_at_mask_value_equal)
{
    int i_elem = blockDim.x * blockIdx.x + threadIdx.x;
    if( i_elem >= n ){ return; }
    //
    if( (elem2mask[i_elem] == mask) == is_set_value_at_mask_value_equal) {
        elem2value[i_elem] = set_value;
    }
}

extern "C" __global__
void fill_f32(
    unsigned int n,
    float* elem2val,
    float val)
{
    int i_elem = blockDim.x * blockIdx.x + threadIdx.x;
    if( i_elem >= n ){ return; }
    //
    elem2val[i_elem] = val;
}

extern "C" __global__
void compaction_u32(
  uint32_t n,
  const uint32_t* idx2jdx,
  uint32_t num_dim,
  const uint32_t* idx2val,
  uint32_t* jdx2val)
{
    int i_idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (i_idx >= n ){ return; }
    //
    const auto jdx0 = idx2jdx[i_idx];
    const auto jdx1 = idx2jdx[i_idx+1];
    if (jdx0 == jdx1){ return; }
    for (unsigned int i_dim = 0; i_dim < num_dim; ++i_dim) {
        jdx2val[jdx0 * num_dim + i_dim] = idx2val[i_idx * num_dim + i_dim];
    }
}