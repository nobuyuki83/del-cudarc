use std::{
    env, fs,
    path::{Path, PathBuf},
    process::{Child, Command},
};

/// list the ".cu" files in the directory in alphabetical order
fn cu_files(dir: &Path) -> Vec<PathBuf> {
    // rebuild also when a file is added to the directory
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut paths: Vec<PathBuf> = fs::read_dir(dir)
        .expect("failed to read cuda dir")
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "cu"))
        .collect();
    paths.sort();
    for path in &paths {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    paths
}

fn nvcc_command(cuda_path: &Path) -> Command {
    let name = if cfg!(target_os = "windows") {
        "nvcc.exe"
    } else {
        "nvcc"
    };
    let mut cmd = Command::new(cuda_path.join("bin").join(name));
    if let Ok(value) = env::var("NVCC_CCBIN") {
        cmd.arg("-ccbin").arg(value);
    }
    cmd
}

/// "cuda/host": host functions calling Thrust and CUB. They are compiled into a static library
fn spawn_host_lib(cuda_path: &Path, cuda_dir: &Path, out_dir: &Path) -> Child {
    let lib_name = if cfg!(target_os = "windows") {
        "del-cudarc-thrust.lib"
    } else {
        "libdel-cudarc-thrust.a"
    };
    let mut cmd = nvcc_command(cuda_path);
    cmd.arg("-std=c++17");
    if cfg!(target_os = "windows") {
        cmd.args(["-Xcompiler", "/MD"]);
    } else {
        cmd.args(["-Xcompiler", "-fPIC"]);
    }
    cmd.arg("--lib");
    cmd.args(cu_files(&cuda_dir.join("host")));
    cmd.arg("-o").arg(out_dir.join(lib_name));
    cmd.args([
        "-gencode",
        "arch=compute_75,code=sm_75", // Turing (e.g., T4)
        "-gencode",
        "arch=compute_80,code=sm_80",
        "-gencode",
        "arch=compute_80,code=compute_80",
        "-gencode",
        "arch=compute_89,code=sm_89",
        "-gencode",
        "arch=compute_89,code=compute_89",
    ]);
    cmd.spawn().expect("failed to run nvcc")
}

/// "cuda/kernel": kernels launched through the driver API. Each file is compiled into a fatbin,
/// which is embedded in the crate through the generated "fatbins.rs"
fn spawn_fatbins(cuda_path: &Path, cuda_dir: &Path, out_dir: &Path) -> Vec<Child> {
    let mut children = vec![];
    let mut rs = String::from("static FATBINS: &[(&str, &[u8])] = &[\n");
    for path in cu_files(&cuda_dir.join("kernel")) {
        let name = path.file_stem().unwrap().to_str().unwrap();
        let mut cmd = nvcc_command(cuda_path);
        cmd.arg("-fatbin").arg(&path);
        cmd.arg("-o").arg(out_dir.join(format!("{name}.fatbin")));
        cmd.args([
            "-gencode=arch=compute_70,code=sm_70",
            "-gencode=arch=compute_75,code=sm_75",
            "-gencode=arch=compute_80,code=sm_80",
            "-gencode=arch=compute_86,code=sm_86",
            "-gencode=arch=compute_89,code=sm_89",
            "-gencode=arch=compute_89,code=compute_89", // PTX for newer GPUs
        ]);
        children.push(cmd.spawn().expect("failed to run nvcc"));
        rs += &format!(
            "    (\"{name}\", include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{name}.fatbin\"))),\n"
        );
    }
    rs += "];\n";
    fs::write(out_dir.join("fatbins.rs"), rs).unwrap();
    children
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=NVCC_CCBIN");

    let cuda_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("cuda");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    let cuda_path = env::var("CUDA_PATH").unwrap_or_else(|_| {
        #[cfg(not(target_os = "linux"))]
        {
            panic!("CUDA_PATH is not set.");
        }
        #[cfg(target_os = "linux")]
        {
            "/usr/local/cuda".to_string()
        }
    });
    let cuda_path = PathBuf::from(cuda_path);

    // the nvcc processes run in parallel
    let mut children = spawn_fatbins(&cuda_path, &cuda_dir, &out_dir);
    children.push(spawn_host_lib(&cuda_path, &cuda_dir, &out_dir));
    for mut child in children {
        let status = child.wait().expect("failed to wait for nvcc");
        assert!(status.success(), "nvcc failed");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=del-cudarc-thrust");
    if cfg!(target_os = "linux") {
        // Thrust and CUB need the C++ standard library, which rustc does not link by default
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }

    let cuda_lib = if cfg!(target_os = "windows") {
        cuda_path.join("lib").join("x64")
    } else {
        cuda_path.join("lib64")
    };
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    println!("cargo:rustc-link-lib=dylib=cudart");
}
