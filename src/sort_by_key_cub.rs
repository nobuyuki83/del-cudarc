//! Stable radix sort using CUB.
//! Compared to [`crate::sort_by_key_thrust`], this can sort by a part of the bits of the key,
//! and can reuse the temporary memory. Both make the sort faster.

use crate::{CuVec, CuVecMut, cu};
use std::ffi::{c_int, c_void};
use std::ops::Range;

unsafe extern "C" {
    fn cub_sort_by_key_u64_u32(
        tmp: *mut c_void,
        tmp_bytes: *mut usize,
        keys_in: *const u64,
        keys_out: *mut u64,
        vals_in: *const u32,
        vals_out: *mut u32,
        n: u32,
        begin_bit: u32,
        end_bit: u32,
        stream: *mut c_void,
    ) -> c_int;

    fn cub_sort_by_key_u32_u32(
        tmp: *mut c_void,
        tmp_bytes: *mut usize,
        keys_in: *const u32,
        keys_out: *mut u32,
        vals_in: *const u32,
        vals_out: *mut u32,
        n: u32,
        begin_bit: u32,
        end_bit: u32,
        stream: *mut c_void,
    ) -> c_int;
}

type FncSort<K> = unsafe extern "C" fn(
    *mut c_void,
    *mut usize,
    *const K,
    *mut K,
    *const u32,
    *mut u32,
    u32,
    u32,
    u32,
    *mut c_void,
) -> c_int;

/// Temporary device memory for the sort.
/// It grows when necessary. Keep it to avoid the allocation at every sort.
#[derive(Default)]
pub struct Workspace {
    buf: Option<CuVecMut<u8>>,
}

impl Workspace {
    pub fn new() -> Self {
        Self::default()
    }

    fn reserve(&mut self, num_byte: usize) -> Result<cu::CUdeviceptr, String> {
        if let Some(buf) = &self.buf
            && buf.n >= num_byte
        {
            return Ok(buf.dptr);
        }
        self.buf = None; // free the old memory first
        let buf = CuVecMut::<u8>::with_capacity(num_byte.max(1))?;
        let dptr = buf.dptr;
        self.buf = Some(buf);
        Ok(dptr)
    }
}

#[allow(clippy::too_many_arguments)]
fn sort<K>(
    fnc: FncSort<K>,
    stream: cu::CUstream,
    keys_in: &CuVec<K>,
    keys_out: &CuVecMut<K>,
    vals_in: &CuVec<u32>,
    vals_out: &CuVecMut<u32>,
    bits: Range<u32>,
    workspace: &mut Workspace,
) -> Result<(), String> {
    let n = keys_in.n;
    if keys_out.n != n || vals_in.n != n || vals_out.n != n {
        return Err(format!(
            "the lengths are different. keys_in: {n}, keys_out: {}, vals_in: {}, vals_out: {}",
            keys_out.n, vals_in.n, vals_out.n
        ));
    }
    let num_bit = 8 * size_of::<K>() as u32;
    if bits.start > bits.end || bits.end > num_bit {
        return Err(format!(
            "invalid range of bits {bits:?} for {num_bit}-bit key"
        ));
    }
    let n = u32::try_from(n).map_err(|e| e.to_string())?;
    if n == 0 {
        return Ok(());
    }
    let call = |tmp: cu::CUdeviceptr, tmp_bytes: &mut usize| -> Result<(), String> {
        let res = unsafe {
            fnc(
                tmp as usize as *mut c_void,
                tmp_bytes,
                keys_in.dptr as usize as *const K,
                keys_out.dptr as usize as *mut K,
                vals_in.dptr as usize as *const u32,
                vals_out.dptr as usize as *mut u32,
                n,
                bits.start,
                bits.end,
                stream as *mut c_void,
            )
        };
        if res == 0 {
            Ok(())
        } else {
            Err(format!("CUB radix sort failed. cudaError_t: {res}"))
        }
    };
    let mut tmp_bytes = 0usize;
    call(0, &mut tmp_bytes)?; // get the size of the temporary memory
    let tmp = workspace.reserve(tmp_bytes)?;
    call(tmp, &mut tmp_bytes)?;
    crate::cuda_check!(cu::cuStreamSynchronize(stream))
}

/// Sort `keys_in` in the ascending order, and reorder `vals_in` in the same way.
/// - The sort is stable, and the input is not changed. The output must not overlap with the input.
/// - `bits`: the range of the bits to compare (`0..64` for all the bits).
///   Elements whose bits in this range are the same keep their order.
pub fn sort_by_key_u64_u32(
    stream: cu::CUstream,
    keys_in: &CuVec<u64>,
    keys_out: &CuVecMut<u64>,
    vals_in: &CuVec<u32>,
    vals_out: &CuVecMut<u32>,
    bits: Range<u32>,
    workspace: &mut Workspace,
) -> Result<(), String> {
    sort(
        cub_sort_by_key_u64_u32,
        stream,
        keys_in,
        keys_out,
        vals_in,
        vals_out,
        bits,
        workspace,
    )
}

/// Same as [`sort_by_key_u64_u32`] for the 32-bit key (`0..32` for all the bits)
pub fn sort_by_key_u32_u32(
    stream: cu::CUstream,
    keys_in: &CuVec<u32>,
    keys_out: &CuVecMut<u32>,
    vals_in: &CuVec<u32>,
    vals_out: &CuVecMut<u32>,
    bits: Range<u32>,
    workspace: &mut Workspace,
) -> Result<(), String> {
    sort(
        cub_sort_by_key_u32_u32,
        stream,
        keys_in,
        keys_out,
        vals_in,
        vals_out,
        bits,
        workspace,
    )
}

type FncSortSafe<K> = fn(
    cu::CUstream,
    &CuVec<K>,
    &CuVecMut<K>,
    &CuVec<u32>,
    &CuVecMut<u32>,
    Range<u32>,
    &mut Workspace,
) -> Result<(), String>;

/// Sort by all the bits of the key, and write the result back to the input
pub(crate) fn sort_inplace<K>(
    fnc: FncSortSafe<K>,
    stream: cu::CUstream,
    keys: &CuVecMut<K>,
    vals: &CuVecMut<u32>,
) -> Result<(), String> {
    let n = keys.n;
    let keys_out = CuVecMut::<K>::with_capacity(n)?;
    let vals_out = CuVecMut::<u32>::with_capacity(n)?;
    let bits = 0..8 * size_of::<K>() as u32;
    let mut ws = Workspace::new();
    fnc(stream, keys, &keys_out, vals, &vals_out, bits, &mut ws)?;
    crate::memcpy_d2d_32(keys.dptr, keys_out.dptr, n * size_of::<K>() / 4, stream)?;
    crate::memcpy_d2d_32(vals.dptr, vals_out.dptr, n, stream)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::RngExt;
    use rand_chacha::rand_core::SeedableRng;

    /// compare with the stable sort on CPU
    fn check<K: Copy + PartialEq + std::fmt::Debug>(
        stream: cu::CUstream,
        fnc: FncSortSafe<K>,
        keys: &[K],
        bits: Range<u32>,
        to_u64: impl Fn(K) -> u64,
        workspace: &mut Workspace,
    ) {
        let n = keys.len();
        let vals: Vec<u32> = (0..n as u32).collect();
        let keys_in = CuVec::<K>::from_slice(keys).unwrap();
        let vals_in = CuVec::<u32>::from_slice(&vals).unwrap();
        let keys_out = CuVecMut::<K>::with_capacity(n).unwrap();
        let vals_out = CuVecMut::<u32>::with_capacity(n).unwrap();
        fnc(
            stream,
            &keys_in,
            &keys_out,
            &vals_in,
            &vals_out,
            bits.clone(),
            workspace,
        )
        .unwrap();
        let vals_cpu = {
            let mask = ((1u128 << (bits.end - bits.start)) - 1) as u64;
            let mut v = vals.clone();
            // "sort_by_key" of the slice is stable
            v.sort_by_key(|&i| (to_u64(keys[i as usize]) as u128 >> bits.start) as u64 & mask);
            v
        };
        let keys_cpu: Vec<K> = vals_cpu.iter().map(|&i| keys[i as usize]).collect();
        assert!(vals_out.copy_to_host().unwrap() == vals_cpu, "{n} {bits:?}");
        assert!(keys_out.copy_to_host().unwrap() == keys_cpu, "{n} {bits:?}");
        // the input is not changed
        assert!(keys_in.copy_to_host().unwrap() == keys, "{n} {bits:?}");
        assert!(vals_in.copy_to_host().unwrap() == vals, "{n} {bits:?}");
    }

    #[test]
    fn test_sort_by_key_cub() {
        let (dev, _ctx) = crate::init_cuda_and_make_context(0).unwrap();
        let stream = crate::create_stream_in_current_context().unwrap();
        {
            // the workspace is shared to test both the growth and the reuse
            let mut ws = Workspace::new();
            let mut rng = rand_chacha::ChaChaRng::from_seed([0; 32]);
            for n in [1usize, 13, 1024, 1024 * 1024 + 1, 1023] {
                let keys: Vec<u64> = (0..n).map(|_| rng.random()).collect();
                for bits in [0..64, 0..45, 32..45, 63..64, 0..0] {
                    check(stream, sort_by_key_u64_u32, &keys, bits, |k| k, &mut ws);
                }
                let keys: Vec<u32> = (0..n).map(|_| rng.random()).collect();
                for bits in [0..32, 0..13, 7..20, 0..0] {
                    check(
                        stream,
                        sort_by_key_u32_u32,
                        &keys,
                        bits,
                        |k| k as u64,
                        &mut ws,
                    );
                }
            }
        }
        crate::cuda_check!(cu::cuStreamDestroy_v2(stream)).unwrap();
        crate::cuda_check!(cu::cuDevicePrimaryCtxRelease_v2(dev)).unwrap();
    }

    #[test]
    fn test_sort_by_key_cub_invalid_input() {
        let (dev, _ctx) = crate::init_cuda_and_make_context(0).unwrap();
        let stream = crate::create_stream_in_current_context().unwrap();
        {
            let mut ws = Workspace::new();
            let k = CuVec::<u32>::from_slice(&[2, 1]).unwrap();
            let v = CuVec::<u32>::from_slice(&[0, 1]).unwrap();
            let o = CuVecMut::<u32>::with_capacity(2).unwrap();
            let p = CuVecMut::<u32>::with_capacity(2).unwrap();
            let short = CuVecMut::<u32>::with_capacity(1).unwrap();
            assert!(sort_by_key_u32_u32(stream, &k, &o, &v, &p, 0..33, &mut ws).is_err());
            assert!(sort_by_key_u32_u32(stream, &k, &o, &v, &short, 0..32, &mut ws).is_err());
        }
        crate::cuda_check!(cu::cuStreamDestroy_v2(stream)).unwrap();
        crate::cuda_check!(cu::cuDevicePrimaryCtxRelease_v2(dev)).unwrap();
    }
}
