use crate::{CuVecMut, cu};

/// Sort `keys` in the ascending order in place, and reorder `vals` in the same way.
/// The sort is stable. To avoid the allocation at every call,
/// use [`crate::sort_by_key_cub::sort_by_key_u64_u32`] instead.
pub fn radix_sort_by_key_u64(
    stream: cu::CUstream,
    keys: &CuVecMut<u64>,
    vals: &CuVecMut<u32>,
) -> Result<(), String> {
    crate::sort_by_key_cub::sort_inplace(
        crate::sort_by_key_cub::sort_by_key_u64_u32,
        stream,
        keys,
        vals,
    )
}

pub fn radix_sort_by_key_u64_u32(
    stream: cu::CUstream,
    keys: &CuVecMut<u64>,
    vals: &CuVecMut<u32>,
) -> Result<(), String> {
    radix_sort_by_key_u64(stream, keys, vals)
}

#[test]
fn test_u64() -> Result<(), String> {
    crate::cache_func::clear();
    let (dev, _ctx) = crate::init_cuda_and_make_context(0).unwrap();
    let ns = [
        13usize,
        1023,
        1024,
        1024 * 1024 - 1,
        1024 * 1024,
        1024 * 1024 + 1,
    ];
    use rand::RngExt;
    use rand_chacha::rand_core::SeedableRng;
    for n in ns {
        let mut rng = rand_chacha::ChaChaRng::from_seed([0; 32]);
        let keys = {
            let mut vin: Vec<u64> = vec![];
            (0..n).for_each(|_| vin.push(rng.random()));
            vin
        };
        let vals: Vec<u32> = (0u32..n as u32).collect::<Vec<_>>();
        let keys_out_cpu = {
            // naive cpu computation
            let mut vout0 = keys.clone();
            vout0.sort();
            vout0
        };
        let vals_out_cpu = {
            let mut vals_out0 = vals.clone();
            vals_out0.sort_by(|&a, &b| keys[a as usize].cmp(&keys[b as usize]));
            vals_out0
        };
        {
            let stream = crate::create_stream_in_current_context().unwrap();
            let keys_dev = CuVecMut::<u64>::from_slice(&keys).unwrap();
            let vals_dev = CuVecMut::<u32>::from_slice(&vals).unwrap();
            radix_sort_by_key_u64_u32(stream, &keys_dev, &vals_dev).unwrap();
            let keys_out = keys_dev.copy_to_host().unwrap();
            let vals_out = vals_dev.copy_to_host().unwrap();
            keys_out.iter().zip(keys_out_cpu.iter()).for_each(|(a, b)| {
                assert_eq!(a, b, "{} {}", a, b);
            });
            for jdx in 1..vals_out.len() {
                assert!(keys[vals_out[jdx - 1] as usize] <= keys[vals_out[jdx] as usize]);
            }
            vals_out
                .iter()
                .zip(vals_out_cpu.iter())
                .for_each(|(&a, &b)| {
                    assert_eq!(a, b);
                });
            crate::cuda_check!(cu::cuStreamDestroy_v2(stream)).unwrap();
        }
    }
    crate::cuda_check!(cu::cuDevicePrimaryCtxRelease_v2(dev)).unwrap();
    Ok(())
}
