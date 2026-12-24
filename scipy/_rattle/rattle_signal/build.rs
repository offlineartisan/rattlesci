use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const COMPILER_WRAPPERS: &[&str] = &["ccache", "sccache", "distcc", "icecc", "env"];

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var_os("CARGO_FEATURE_RATTLE").is_none() {
        return;
    }
    for var in ["RATTLE_BAZEL", "RATTLE_BAZEL_DISK_CACHE", "RATTLE_ROOT"] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let rattle_opt = manifest_dir.join("rattle_opt");
    emit_rerun_tree(&rattle_opt);

    let mut args = vec!["test".to_owned(), "--nobuild_tests_only".to_owned()];

    if let Some(cache) = resolve_disk_cache() {
        args.push(format!("--disk_cache={cache}"));
    }

    if let Some(root) = non_empty_env("RATTLE_ROOT") {
        let root = PathBuf::from(root);
        args.push(format!(
            "--override_module=rattle={}",
            root.join("rattle").display()
        ));
        args.push(format!(
            "--override_module=rattle_dsp_proofs={}",
            root.join("proofs").display()
        ));
    }

    // Verify all Rattle proofs and build the joined shared library in one Bazel invocation.
    args.extend([
        "@rattle_dsp_proofs//dsp_core:dsp_core_test".to_owned(),
        "//base:rattle_signal_base_test".to_owned(),
        "//opt:rattle_signal_opt_test".to_owned(),
        "//:rattle_signal_bridge".to_owned(),
        "//:librattle_signal_rattle.so".to_owned(),
    ]);

    let status = bazel_command()
        .current_dir(&rattle_opt)
        .args(&args)
        .status()
        .unwrap_or_else(|err| {
            panic!("failed to launch Bazel for --features rattle: {err}");
        });
    assert!(
        status.success(),
        "Bazel proof verification / build failed (exit {status})"
    );

    let bin_dir = rattle_opt.join("bazel-bin");
    println!("cargo:rustc-link-search=native={}", bin_dir.display());
    println!("cargo:rustc-link-lib=dylib=rattle_signal_rattle");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", bin_dir.display());
}

fn non_empty_env(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|v| !v.trim().is_empty())
}

fn resolve_disk_cache() -> Option<String> {
    match non_empty_env("RATTLE_BAZEL_DISK_CACHE") {
        Some(val) if matches!(val.to_ascii_lowercase().as_str(), "off" | "none") => None,
        Some(val) => Some(val),
        None => {
            let home = non_empty_env("HOME").unwrap_or_else(|| "/tmp".to_owned());
            Some(format!("{home}/.cache/rattle-bazel-disk-cache"))
        }
    }
}

/// Emit `cargo:rerun-if-changed` for every directory and file in `rattle_opt/`,
/// skipping Bazel output symlinks (`bazel-*`) and local `build/`.
fn emit_rerun_tree(dir: &Path) {
    println!("cargo:rerun-if-changed={}", dir.display());
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .collect();
    paths.sort();

    for path in paths {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with("bazel-") || name == "build" || name == ".git" {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.is_dir() {
            emit_rerun_tree(&path);
        } else if meta.is_file() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}

/// Extract the compiler executable from an env var such as `ccache /path/to/cc -m64`.
fn unwrap_compiler(value: &str) -> Option<&str> {
    for token in value.split_whitespace() {
        if token.contains('=') && !token.starts_with('/') && !token.starts_with('.') {
            continue;
        }
        if token.starts_with('-') {
            continue;
        }
        let basename = Path::new(token)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(token);
        if COMPILER_WRAPPERS.contains(&basename) {
            continue;
        }
        return Some(token);
    }
    None
}

/// Bazel `rules_cc` calls `which()` on compiler env vars and rejects wrapper forms like
/// `ccache /path/to/cc`. Strip any leading launcher wrapper and trailing flags.
fn bazel_command() -> Command {
    let bazel = non_empty_env("RATTLE_BAZEL").unwrap_or_else(|| "bazel".to_owned());
    let mut cmd = Command::new(bazel);
    for key in ["CC", "CXX", "CPP", "FC"] {
        if let Ok(value) = std::env::var(key) {
            match unwrap_compiler(&value) {
                Some(compiler) => {
                    cmd.env(key, compiler);
                }
                None => {
                    cmd.env_remove(key);
                }
            }
        }
    }
    cmd
}
