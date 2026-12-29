use crate::{CuVecMut, cu};

/// Sort `keys` in the ascending order in place, and reorder `vals` in the same way.
/// The sort is stable. To avoid the allocation at every call,
/// use [`crate::sort_by_key_cub::sort_by_key_u32_u32`] instead.
pub fn radix_sort_by_key_u32(
    stream: cu::CUstream,
    keys: &CuVecMut<u32>,
    vals: &CuVecMut<u32>,
) -> Result<(), String> {
    crate::sort_by_key_cub::sort_inplace(
        crate::sort_by_key_cub::sort_by_key_u32_u32,
        stream,
        keys,
        vals,
    )
}

#[test]
fn test_u32() -> Result<(), String> {
    crate::cache_func::clear();
    let (dev, _ctx) = crate::init_cuda_and_make_context(0).unwrap();
    let ns = [
        13usize,
        1023,
        1024,
        1025,
        1024 * 1024 - 1,
        1024 * 1024,
        1024 * 1024 + 1,
    ];
    use rand::RngExt;
    use rand_chacha::rand_core::SeedableRng;
    for n in ns {
        let stream = crate::create_stream_in_current_context().unwrap();
        let mut rng = rand_chacha::ChaChaRng::from_seed([0; 32]);
        let vin = {
            let mut vin: Vec<u32> = vec![];
            (0..n).for_each(|_| vin.push(rng.random()));
            vin
        };
        let idxin: Vec<u32> = (0u32..n as u32).collect::<Vec<_>>();
        let idxin_dev = crate::CuVecMut::<u32>::from_slice(&idxin).unwrap();
        // dbg!(dev.dtoh_sync_copy(&idxin_dev));
        // let mut idxout_dev = dev.alloc_zeros(idxin_dev.len())?;
        let vio_dev = crate::CuVecMut::<u32>::from_slice(&vin).unwrap();
        radix_sort_by_key_u32(stream, &vio_dev, &idxin_dev)?;
        let vout0 = {
            // naive cpu computation
            let mut vout0 = vin.clone();
            vout0.sort();
            vout0
        };
        let vout = vio_dev.copy_to_host().unwrap();
        vout.iter().zip(vout0.iter()).for_each(|(a, b)| {
            // println!("{} {}",a,b);
            assert_eq!(a, b, "{} {}", a, b);
        });
        let idxout = idxin_dev.copy_to_host().unwrap();
        for jdx in 1..idxout.len() {
            assert!(
                vin[idxout[jdx - 1] as usize] <= vin[idxout[jdx] as usize],
                "{} {} {}",
                n,
                1024 * 1024 - 1,
                jdx
            );
        }
        let mut idxout0 = idxin.clone();
        idxout0.sort_by(|&a, &b| vin[a as usize].cmp(&vin[b as usize]));
        idxout.iter().zip(idxout0.iter()).for_each(|(&a, &b)| {
            // println!("{} {}",a,b);
            assert_eq!(a, b);
        });
        crate::cuda_check!(cu::cuStreamDestroy_v2(stream)).unwrap();
    }
    crate::cuda_check!(cu::cuDevicePrimaryCtxRelease_v2(dev)).unwrap();
    Ok(())
}
