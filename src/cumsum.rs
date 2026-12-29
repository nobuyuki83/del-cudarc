use crate::{CuVec, CuVecMut, cu};
use std::ffi::{c_int, c_void};

unsafe extern "C" {
    fn cub_exclusive_sum_u32(
        tmp: *mut c_void,
        tmp_bytes: *mut usize,
        vals_in: *const u32,
        vals_out: *mut u32,
        n: u32,
        stream: *mut c_void,
    ) -> c_int;
}

/// exclusive scan using CUB
/// `vout` does not need to be zeros
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn exclusive_scan(stream: cu::CUstream, vin: &CuVec<u32>, vout: &CuVecMut<u32>) {
    assert_eq!(vout.n, vin.n);
    let n = u32::try_from(vin.n).unwrap();
    if n == 0 {
        return;
    }
    let call = |tmp: cu::CUdeviceptr, tmp_bytes: &mut usize| {
        let res = unsafe {
            cub_exclusive_sum_u32(
                tmp as usize as *mut c_void,
                tmp_bytes,
                vin.dptr as usize as *const u32,
                vout.dptr as usize as *mut u32,
                n,
                stream as *mut c_void,
            )
        };
        assert_eq!(res, 0, "CUB exclusive sum failed. cudaError_t: {res}");
    };
    let mut tmp_bytes = 0usize;
    call(0, &mut tmp_bytes); // get the size of the temporary memory
    let tmp = CuVecMut::<u8>::with_capacity(tmp_bytes.max(1)).unwrap();
    call(tmp.dptr, &mut tmp_bytes);
    // "tmp" must be alive until the computation finishes
    crate::cuda_check!(cu::cuStreamSynchronize(stream)).unwrap();
}

#[test]
fn test_exclusive_scan() {
    crate::cache_func::clear();
    let (dev, _ctx) = crate::init_cuda_and_make_context(0).unwrap();
    let stream = crate::create_stream_in_current_context().unwrap();
    let nvs = [
        (1024, 1024),
        (1023, 1),
        (1024, 1),
        (1025, 1),
        (1024 * 1024 - 1, 1),
        (1024 * 1024, 1),
        (1024 * 1024 + 1, 1),
        (1024 * 1024 + 1, 2),
    ];
    for (n, v) in nvs {
        let h_vin: Vec<u32> = {
            let mut vin = vec![v; n];
            vin.push(0u32); // push 0 at the end
            vin
        };
        let d_vin = CuVec::from_slice(&h_vin).unwrap();
        let d_vout = CuVecMut::with_capacity(d_vin.n).unwrap();
        let d_buff = CuVecMut::<u32>::with_capacity(1000).unwrap();
        d_buff.set_zeros(stream).unwrap();
        exclusive_scan(stream, &d_vin, &d_vout);
        let h_vout = d_vout.copy_to_host().unwrap();
        assert_eq!(h_vout[0], 0);
        assert_eq!(h_vout.len(), n + 1);
        for i in 0..n {
            assert_eq!(
                h_vout[i + 1] as i64 - h_vout[i] as i64,
                h_vin[i] as i64,
                "{}-->{} {}",
                i,
                h_vout[i],
                h_vout[i + 1]
            );
        }
        assert_eq!(h_vout[n], (n as u32) * v);
        assert_eq!(
            d_buff.copy_to_host().unwrap(),
            vec!(0; 1000),
            "illegal memory access"
        );
    }
    // random values, compared with CPU. The sum wraps around
    use rand::RngExt;
    use rand_chacha::rand_core::SeedableRng;
    let mut rng = rand_chacha::ChaChaRng::from_seed([0; 32]);
    for n in [1usize, 2, 1000, 3_000_000] {
        let h_vin: Vec<u32> = (0..n).map(|_| rng.random()).collect();
        let h_trg: Vec<u32> = h_vin
            .iter()
            .scan(0u32, |sum, &v| {
                let out = *sum;
                *sum = sum.wrapping_add(v);
                Some(out)
            })
            .collect();
        let d_vin = CuVec::from_slice(&h_vin).unwrap();
        let d_vout = CuVecMut::<u32>::with_capacity(n).unwrap();
        exclusive_scan(stream, &d_vin, &d_vout);
        assert!(d_vout.copy_to_host().unwrap() == h_trg, "{n}");
        assert!(d_vin.copy_to_host().unwrap() == h_vin, "{n}");
    }
    crate::cuda_check!(cu::cuDevicePrimaryCtxRelease_v2(dev)).unwrap();
}
