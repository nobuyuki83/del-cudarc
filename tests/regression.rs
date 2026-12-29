use del_cudarc::{Builder, CuVec, CuVecMut, cu, cuda_check};

fn with_stream(f: impl FnOnce(cu::CUstream)) {
    let (dev, _ctx) = del_cudarc::init_cuda_and_make_context(0).unwrap();
    let stream = del_cudarc::create_stream_in_current_context().unwrap();
    f(stream);
    cuda_check!(cu::cuStreamDestroy_v2(stream)).unwrap();
    cuda_check!(cu::cuDevicePrimaryCtxRelease_v2(dev)).unwrap();
}

/// the pointers in `args` must be valid after many arguments are added
#[test]
fn builder_args_stay_valid() {
    const N: usize = 100;
    let mut b = Builder::new(std::ptr::null_mut());
    for i in 0..N {
        b.arg_u32(i as u32);
        b.arg_f32(i as f32);
        b.arg_bool(i % 2 == 1);
    }
    for i in 0..N {
        // compare the addresses first, not to read a dangling pointer
        assert_eq!(b.args[i * 3] as *const u32, &*b.vec_u32[i] as *const u32);
        assert_eq!(
            b.args[i * 3 + 1] as *const f32,
            &*b.vec_f32[i] as *const f32
        );
        assert_eq!(b.args[i * 3 + 2] as *const u8, &*b.vec_u8[i] as *const u8);
        assert_eq!(*b.vec_u32[i], i as u32);
        assert_eq!(*b.vec_f32[i], i as f32);
        assert_eq!(*b.vec_u8[i], (i % 2) as u8);
    }
}

#[test]
fn last_returns_element_type() {
    with_stream(|_| {
        let v = CuVec::from_slice(&[1u64, u64::MAX - 1]).unwrap();
        assert_eq!(v.last().unwrap(), u64::MAX - 1);
        let v = CuVec::from_slice(&[1f32, -2.5]).unwrap();
        assert_eq!(v.last().unwrap(), -2.5);
        let v = CuVec::from_slice(&[1u8, 200]).unwrap();
        assert_eq!(v.last().unwrap(), 200);
        assert!(CuVecMut::<u32>::with_capacity(0).unwrap().last().is_err());
    });
}

#[test]
fn empty_array() {
    use del_cudarc::*;
    with_stream(|s| {
        let e = CuVecMut::<u32>::from_slice(&[]).unwrap();
        let e1 = CuVecMut::<u32>::alloc_zeros(0, s).unwrap();
        let e64 = CuVecMut::<u64>::with_capacity(0).unwrap();
        let ef = CuVecMut::<f32>::with_capacity(0).unwrap();
        assert!(e.copy_to_host().unwrap().is_empty());
        memset_zeros_32(e.dptr, 0, s).unwrap();
        memcpy_d2d_32(e.dptr, e1.dptr, 0, s).unwrap();
        array1d::set_consecutive_sequence(s, &e);
        assert_eq!(array1d::shift_array_right(s, &e).n, 0);
        array1d::permute(s, &e, &e1, &e1);
        array1d::fill_f32(s, &ef, 1.0);
        array1d::sort_u64_inplace(s, &e64);
        cumsum::exclusive_scan(s, &e, &e1);
        assert!(!sorted_array1d::has_duplicates(s, &e));
        sorted_array1d::unique(s, &e, &e1);
        sort::sort_u64_inplace(s, &e64);
        sort_by_key_u32::radix_sort_by_key_u32(s, &e, &e1).unwrap();
        sort_by_key_u64::radix_sort_by_key_u64(s, &e64, &e).unwrap();
        sort_by_key_thrust::sort_u64_by_u32_key(s, &e64, &e).unwrap();
        sort_by_key_thrust::sort_u32_by_u32_key(s, &e, &e1).unwrap();
        let mut ws = sort_by_key_cub::Workspace::new();
        sort_by_key_cub::sort_by_key_u32_u32(s, &e, &e1, &e, &e1, 0..32, &mut ws).unwrap();
        // no group
        let offset = CuVec::from_slice(&[0u32]).unwrap();
        offset_array::sort(s, &offset, &e);
        // no element in all the groups
        let offset = CuVecMut::from_slice(&[9u32; 4]).unwrap();
        offset_array::inverse_map(s, &e, &offset);
        assert_eq!(offset.copy_to_host().unwrap(), [0; 4]);
    });
}

#[test]
fn compaction() {
    with_stream(|s| {
        let val = CuVec::from_slice(&[7u32, 8, 9, 10, 11, 12]).unwrap();
        let run = |flag: &[u32], val: &CuVec<u32>| {
            let flag = CuVec::from_slice(flag).unwrap();
            del_cudarc::array1d::compaction_u32(s, &flag, 2, val)
                .copy_to_host()
                .unwrap()
        };
        assert_eq!(run(&[1, 0, 1, 0], &val), [7, 8, 11, 12]);
        assert!(run(&[0, 0, 0, 0], &val).is_empty()); // nothing is flagged
        assert!(run(&[0], &CuVecMut::with_capacity(0).unwrap()).is_empty()); // no input
    });
}
