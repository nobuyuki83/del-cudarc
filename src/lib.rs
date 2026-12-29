use cudarc::driver::sys::CUfunction;
use std::marker::PhantomData;

pub mod array1d;
pub mod cumsum;

pub mod cache_func;
pub mod kernels;
pub mod offset_array;
pub mod sort;
pub mod sort_by_key_cub;
pub mod sort_by_key_thrust;
pub mod sort_by_key_u32;
pub mod sort_by_key_u64;
pub mod sorted_array1d;

pub mod cu {
    pub use cudarc::driver::sys::*;
}

/*
#[macro_export]
macro_rules! cuda_check {
    ($e:expr) => {
        #[allow(clippy::macro_metavars_in_unsafe)]
        let res = unsafe { $e };d
        if res != cu::CUresult::CUDA_SUCCESS {
            panic!("CUDA Error: {:?}", res);
        }
    };
}
 */

/// put "use del_cudarc::cu" before using this macro
#[macro_export]
macro_rules! cuda_check {
    ($e:expr) => {{
        #[allow(clippy::macro_metavars_in_unsafe)]
        let res = unsafe { $e };
        if res != cu::CUresult::CUDA_SUCCESS {
            // エラーならErr(String)を返す
            Err(format!("CUDA Error: {:?}", res))
        } else {
            // 成功ならOk(())
            Ok(())
        }
    }};
}

pub fn load_get_function(file_name: &str, function_name: &str) -> Result<CUfunction, String> {
    let fatbin = crate::kernels::get(file_name).ok_or("missing add.fatbin in kernels")?;
    let mut module: cu::CUmodule = std::ptr::null_mut();
    cuda_check!(cu::cuModuleLoadData(
        &mut module as *mut _,
        fatbin.as_ptr() as *const _
    ))?;
    let cname = std::ffi::CString::new(function_name).unwrap();
    let mut f: cu::CUfunction = std::ptr::null_mut();
    cuda_check!(cu::cuModuleGetFunction(&mut f, module, cname.as_ptr()))?;
    Ok(f)
}

pub fn create_stream_in_current_context() -> Result<cu::CUstream, String> {
    let mut stream: cu::CUstream = std::ptr::null_mut();
    cuda_check!(cu::cuStreamCreate(&mut stream, 0))?;
    Ok(stream)
}

pub fn stream_from_u64(stream_ptr: u64) -> cu::CUstream {
    assert_eq!(size_of::<usize>(), 8);
    stream_ptr as usize as *mut std::ffi::c_void as cu::CUstream
}

pub fn get_current_context() -> Result<cu::CUcontext, String> {
    let mut raw: cu::CUcontext = std::ptr::null_mut();
    cuda_check!(cu::cuCtxGetCurrent(&mut raw))?;
    assert!(!raw.is_null(), "no current CUDA context");
    Ok(raw)
}

pub fn init_cuda_and_make_context(device_id: i32) -> Result<(cu::CUdevice, cu::CUcontext), String> {
    cuda_check!(cu::cuInit(0))?;
    let mut dev: cu::CUdevice = 0;
    cuda_check!(cu::cuDeviceGet(&mut dev, device_id))?;
    let mut ctx: cu::CUcontext = std::ptr::null_mut();
    cuda_check!(cu::cuDevicePrimaryCtxRetain(&mut ctx, dev))?;
    // cuda_check!(cu::cuCtxCreate_v2(&mut ctx, 0, dev))?;
    cuda_check!(cu::cuCtxSetCurrent(ctx))?;
    Ok((dev, ctx))
}

/// Read-only device array. A function takes `&CuVec` for the array it does not change,
/// and [`&CuVecMut`](CuVecMut) for the array it writes.
///
/// do not implement "Copy" trait.
pub struct CuVec<T> {
    pub dptr: cu::CUdeviceptr,
    pub n: usize,
    pub is_free_at_drop: bool,
    pub phantom: PhantomData<T>,
}

impl<T> CuVec<T> {
    pub fn new(dptr: cu::CUdeviceptr, n: usize, is_free_at_drop: bool) -> Self {
        Self {
            dptr,
            n,
            is_free_at_drop,
            phantom: PhantomData,
        }
    }

    pub fn from_slice(s: &[T]) -> Result<Self, String> {
        let a = CuVecMut::<T>::with_capacity(s.len())?;
        let bytes = size_of_val(s);
        if bytes > 0 {
            cuda_check!(cu::cuMemcpyHtoD_v2(
                a.dptr,
                s.as_ptr() as *const std::ffi::c_void,
                bytes,
            ))?;
        }
        Ok(a.into())
    }

    pub fn from_dptr(dptr: cu::CUdeviceptr, n: usize) -> Self {
        crate::CuVec::<T> {
            dptr,
            n,
            is_free_at_drop: false,
            phantom: PhantomData,
        }
    }

    pub fn copy_to_host(&self) -> Result<Vec<T>, String>
    where
        T: Copy,
    {
        let mut v: Vec<T> = Vec::with_capacity(self.n);
        let bytes = self.n * size_of::<T>();
        if bytes > 0 {
            cuda_check!(cu::cuMemcpyDtoH_v2(
                v.as_mut_ptr() as *mut std::ffi::c_void,
                self.dptr,
                bytes,
            ))?;
        }
        unsafe { v.set_len(self.n) };
        Ok(v)
    }

    /// The last element. It is an error if the array is empty
    pub fn last(&self) -> Result<T, String>
    where
        T: Copy,
    {
        if self.n == 0 {
            return Err("the array is empty".to_string());
        }
        let dptr0 = self.dptr + ((self.n - 1) * size_of::<T>()) as u64;
        let mut last = std::mem::MaybeUninit::<T>::uninit();
        cuda_check!(cu::cuMemcpyDtoH_v2(
            last.as_mut_ptr() as *mut std::ffi::c_void,
            dptr0,
            size_of::<T>(),
        ))?;
        Ok(unsafe { last.assume_init() })
    }
}

/// Writable device array. `&CuVecMut<T>` coerces to `&CuVec<T>`, and `CuVecMut<T>` is converted to
/// `CuVec<T>` with `into()`. There is no conversion in the opposite direction.
///
/// This only shows the intention in the signature. Unlike `&mut`, writing needs only a shared reference,
/// so it is not detected when the same array is passed as both the input and the output.
pub struct CuVecMut<T>(CuVec<T>);

impl<T> std::ops::Deref for CuVecMut<T> {
    type Target = CuVec<T>;
    fn deref(&self) -> &CuVec<T> {
        &self.0
    }
}

impl<T> From<CuVecMut<T>> for CuVec<T> {
    fn from(v: CuVecMut<T>) -> Self {
        v.0
    }
}

impl<T> CuVecMut<T> {
    pub fn new(dptr: cu::CUdeviceptr, n: usize, is_free_at_drop: bool) -> Self {
        Self(CuVec::new(dptr, n, is_free_at_drop))
    }

    /// If `n` is zero, no memory is allocated and `dptr` is null
    pub fn with_capacity(n: usize) -> Result<Self, String> {
        let dptr = malloc_device::<T>(n)?;
        Ok(Self(CuVec::new(dptr, n, true)))
    }

    pub fn from_slice(s: &[T]) -> Result<Self, String> {
        CuVec::from_slice(s).map(Self)
    }

    pub fn from_dptr(dptr: cu::CUdeviceptr, n: usize) -> Self {
        Self(CuVec::from_dptr(dptr, n))
    }

    pub fn alloc_zeros(n: usize, stream: cu::CUstream) -> Result<Self, String> {
        let a = Self::with_capacity(n)?;
        a.set_zeros(stream)?;
        Ok(a)
    }

    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn set_zeros(&self, stream: cu::CUstream) -> Result<(), String> {
        if self.n * size_of::<T>() == 0 {
            return Ok(());
        }
        cuda_check!(cu::cuMemsetD8Async(
            self.dptr,
            0u8,
            self.n * size_of::<T>(),
            stream
        ))?;
        cuda_check!(cu::cuStreamSynchronize(stream))?;
        Ok(())
    }
}

impl<T> Drop for CuVec<T> {
    fn drop(&mut self) {
        // "dptr" is null for the empty array
        if self.is_free_at_drop && self.dptr != 0 {
            cuda_check!(cu::cuMemFree_v2(self.dptr)).unwrap();
            self.dptr = 0;
        }
    }
}

/// Returns null if the size is zero, because `cuMemAlloc` does not accept it
pub fn malloc_device<T>(n: usize) -> Result<cu::CUdeviceptr, String> {
    if n * size_of::<T>() == 0 {
        return Ok(0);
    }
    let mut dptr: cu::CUdeviceptr = 0;
    cuda_check!(cu::cuMemAlloc_v2(&mut dptr, n * size_of::<T>()))?;
    Ok(dptr)
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn memset_zeros_32(
    dptr: cu::CUdeviceptr,
    n: usize,
    stream: cu::CUstream,
) -> Result<(), String> {
    if n == 0 {
        return Ok(());
    }
    cuda_check!(cu::cuMemsetD8Async(dptr, 0u8, n * 4, stream))?;
    cuda_check!(cu::cuStreamSynchronize(stream))?;
    Ok(())
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn memcpy_d2d_32(
    d_dst: cu::CUdeviceptr,
    d_src: cu::CUdeviceptr,
    n: usize,
    stream: cu::CUstream,
) -> Result<(), String> {
    if n == 0 {
        return Ok(());
    }
    // ---- Device→Device コピー（非同期）----
    cuda_check!(cu::cuMemcpyDtoDAsync_v2(d_dst, d_src, n * 4, stream))?;
    // 必要に応じて同期
    cuda_check!(cu::cuStreamSynchronize(stream))?;
    Ok(())
}

pub struct Builder {
    pub cu_stream: cu::CUstream,
    pub args: Vec<*mut std::ffi::c_void>,
    // "args" points to the values below. They are boxed so that their addresses are stable
    pub vec_u32: Vec<Box<u32>>,
    pub vec_f32: Vec<Box<f32>>,
    pub vec_u8: Vec<Box<u8>>,
    pub vec_dptr: Vec<Box<cu::CUdeviceptr>>,
}

impl Builder {
    pub fn new(cu_stream: cudarc::driver::sys::CUstream) -> Builder {
        Builder {
            cu_stream,
            args: vec![],
            vec_u32: vec![],
            vec_f32: vec![],
            vec_u8: vec![],
            vec_dptr: vec![],
        }
    }

    pub fn arg_data(&mut self, ptr: *const *mut std::ffi::c_void) {
        let ptr = (ptr as *const _) as *mut std::ffi::c_void;
        self.args.push(ptr);
    }

    pub fn arg_dptr(&mut self, dptr: cu::CUdeviceptr) {
        let mut slot = Box::new(dptr); // put dptr on the heap (the address won't change)
        let ptr: *mut std::ffi::c_void =
            (&mut *slot as *mut cu::CUdeviceptr) as *mut std::ffi::c_void;
        self.args.push(ptr);
        self.vec_dptr.push(slot);
    }

    pub fn arg_u32(&mut self, val: u32) {
        let mut slot = Box::new(val); // put the value on the heap (the address won't change)
        let ptr = (&mut *slot as *mut u32) as *mut std::ffi::c_void;
        self.args.push(ptr);
        self.vec_u32.push(slot);
    }

    pub fn arg_f32(&mut self, val: f32) {
        let mut slot = Box::new(val); // put the value on the heap (the address won't change)
        let ptr = (&mut *slot as *mut f32) as *mut std::ffi::c_void;
        self.args.push(ptr);
        self.vec_f32.push(slot);
    }

    pub fn arg_bool(&mut self, val: bool) {
        assert_eq!(size_of::<bool>(), 1);
        let mut slot = Box::new(val as u8); // put the value on the heap (the address won't change)
        let ptr = (&mut *slot as *mut u8) as *mut std::ffi::c_void;
        self.args.push(ptr);
        self.vec_u8.push(slot);
    }

    /// # Safety
    /// unde
    /// fined if function is invalid
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn launch_kernel(
        &mut self,
        function: cu::CUfunction,
        cfg: LaunchConfig,
    ) -> Result<(), String> {
        cuda_check!(cu::cuLaunchKernel(
            function,
            cfg.grid_dim.0,
            cfg.grid_dim.1,
            cfg.grid_dim.2,
            cfg.block_dim.0,
            cfg.block_dim.1,
            cfg.block_dim.2,
            cfg.shared_mem_bytes,
            self.cu_stream,
            self.args.as_mut_ptr(),
            std::ptr::null_mut(),
        ))?;
        cuda_check!(cu::cuStreamSynchronize(self.cu_stream))?;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LaunchConfig {
    /// (width, height, depth) of grid in blocks
    pub grid_dim: (u32, u32, u32),

    /// (x, y, z) dimension of each thread block
    pub block_dim: (u32, u32, u32),

    /// Dynamic shared-memory size per thread block in bytes
    pub shared_mem_bytes: u32,
}

impl LaunchConfig {
    /// Launches at least `num_thread` threads in total, `block_size` threads per block
    pub fn for_num_threads_with_block_size(num_thread: u32, block_size: u32) -> Self {
        assert!(block_size > 0);
        let num_blocks = num_thread.div_ceil(block_size);
        Self {
            grid_dim: (num_blocks, 1, 1),
            block_dim: (block_size, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    /// Launches at least `num_thread` threads in total, with the block size that maximizes
    /// occupancy for `function` (chosen by `cuOccupancyMaxPotentialBlockSize`).
    /// - `shared_mem_bytes`: dynamic shared memory per block (bytes)
    /// - `maximum_block_size`: max block size to consider (`0` means no limit)
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn from_num_thread_for_max_occupancy(
        num_thread: u32,
        function: cu::CUfunction,
        shared_mem_bytes: u32,
        maximum_block_size: u32,
    ) -> Result<Self, String> {
        let mut min_grid_size: std::ffi::c_int = 0;
        let mut block_size: std::ffi::c_int = 0;
        cuda_check!(cu::cuOccupancyMaxPotentialBlockSize(
            &mut min_grid_size,
            &mut block_size,
            function,
            None,
            shared_mem_bytes as usize,
            maximum_block_size as std::ffi::c_int,
        ))?;
        assert!(block_size > 0);
        let block_size = block_size as u32;
        let num_blocks = num_thread.div_ceil(block_size).max(1);
        Ok(Self {
            grid_dim: (num_blocks, 1, 1),
            block_dim: (block_size, 1, 1),
            shared_mem_bytes,
        })
    }
}

pub fn get_ptx_compiler_version() -> (i32, i32, i32) {
    let (dev, _ctx) = crate::init_cuda_and_make_context(0).unwrap();
    let stream = crate::create_stream_in_current_context().unwrap();
    let a = {
        let func = load_get_function("util", "get_version").unwrap();
        let a = CuVecMut::<i32>::with_capacity(3).unwrap();
        let mut builder = crate::Builder::new(stream);
        builder.arg_dptr(a.dptr);
        builder
            .launch_kernel(
                func,
                LaunchConfig::from_num_thread_for_max_occupancy(1, func, 0, 0).unwrap(),
            )
            .unwrap();
        a.copy_to_host().unwrap()
    };
    cuda_check!(cu::cuStreamDestroy_v2(stream)).unwrap();
    cuda_check!(cu::cuDevicePrimaryCtxRelease_v2(dev)).unwrap();
    (a[0], a[1], a[2])
}

#[test]
fn test_get_ptx_compiler_version() {
    let (major, minor, build) = get_ptx_compiler_version();
    dbg!(major, minor, build);
}

pub fn check_cu_error(res: cu::CUresult, context: &str) {
    use std::{ffi::CStr, os::raw::c_char};
    if res == cu::CUresult::CUDA_SUCCESS {
        return;
    }

    // エラー名とメッセージを取得
    let mut name_ptr: *const c_char = std::ptr::null();
    let mut msg_ptr: *const c_char = std::ptr::null();

    unsafe {
        cu::cuGetErrorName(res, &mut name_ptr);
        cu::cuGetErrorString(res, &mut msg_ptr);

        let name = if !name_ptr.is_null() {
            CStr::from_ptr(name_ptr).to_string_lossy()
        } else {
            "<null name>".into()
        };
        let msg = if !msg_ptr.is_null() {
            CStr::from_ptr(msg_ptr).to_string_lossy()
        } else {
            "<null msg>".into()
        };
        eprintln!("[CUDA ERROR] {}: {:?} ({}) - {}", context, res, name, msg);
    }
}
