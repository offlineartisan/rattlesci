use std::path::PathBuf;
use std::process::Command;

fn main() {
    if std::env::var_os("CARGO_FEATURE_RATTLE").is_none() {
        return;
    }
    println!("cargo:rerun-if-env-changed=RATTLE_BAZEL_DISK_CACHE");
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let rattle_opt = manifest_dir.join("rattle_opt");

    for sub in [
        "base",
        "opt",
        "src",
        "proofs",
        "BUILD.bazel",
        "MODULE.bazel",
    ] {
        println!("cargo:rerun-if-changed={}", rattle_opt.join(sub).display());
    }

    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_owned());
    let cache = std::env::var("RATTLE_BAZEL_DISK_CACHE")
        .unwrap_or_else(|_| format!("{home}/.cache/rattle-bazel-disk-cache"));
    let cache_flag = format!("--disk_cache={cache}");

    // Always verify proofs (`bazel test`) in addition to building the joined `.so`.
    let test_status = Command::new("bazel")
        .current_dir(&rattle_opt)
        .args([
            "test",
            &cache_flag,
            "@rattle_dsp_proofs//dsp_core:dsp_core_test",
            "//base:rattle_signal_base_test",
            "//opt:rattle_signal_opt_test",
        ])
        .status()
        .expect("Bazel is required for --features rattle");
    assert!(test_status.success(), "Rattle proof verification failed");

    let build_status = Command::new("bazel")
        .current_dir(&rattle_opt)
        .args([
            "build",
            &cache_flag,
            "//:rattle_signal_bridge",
            "//:librattle_signal_rattle.so",
        ])
        .status()
        .expect("Bazel build failed for --features rattle");
    assert!(build_status.success(), "Rattle bridge build failed");

    let bin_dir = rattle_opt.join("bazel-bin");
    println!("cargo:rustc-link-search=native={}", bin_dir.display());
    println!("cargo:rustc-link-lib=dylib=rattle_signal_rattle");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", bin_dir.display());
}
