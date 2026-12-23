"""Builds the vendored rattle-signal C ABI library for Meson and writes a depfile."""
import argparse
import os
import shutil
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--cargo", required=True)
parser.add_argument("--crate", required=True, type=Path)
parser.add_argument("--out-dir", required=True, type=Path)
parser.add_argument("--depfile", required=True, type=Path)
parser.add_argument("--linker", required=True)
parser.add_argument("--proved", action="store_true",
                    help="link the proved AVX2 kernels; needs Bazel and the Rattle toolchain")
args = parser.parse_args()

target_dir = args.out_dir.resolve() / "cargo-target"
command = [args.cargo, "build", "--release", "--offline", "-p", "scipy-rattle",
           "--manifest-path", str(args.crate / "Cargo.toml"),
           "--target-dir", str(target_dir)]
if args.proved:
    command += ["--features", "rattle"]
# Link with the compiler Meson uses, so that the library and the extensions that load it
# agree on the C runtime.
subprocess.run(command, check=True, env={**os.environ, "RUSTFLAGS": " ".join(
    filter(None, [os.environ.get("RUSTFLAGS"), f"-Clinker={args.linker}"]))})

name = "libscipy_rattle.so"
shutil.copyfile(target_dir / "release" / name, args.out_dir / name)
if args.proved:
    proved = "librattle_signal_rattle.so"
    # Bazel outputs are read-only.
    shutil.copyfile(args.crate / "rattle_opt" / "bazel-bin" / proved, args.out_dir / proved)

_, _, sources = (target_dir / "release" / "libscipy_rattle.d").read_text().partition(":")
manifests = [args.crate / "Cargo.toml", args.crate / "capi" / "Cargo.toml"]
args.depfile.write_text(
    f"{args.out_dir / name}: {sources.strip()} {' '.join(map(str, manifests))}\n")
