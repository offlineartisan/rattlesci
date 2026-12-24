"""Builds the in-tree rattle-signal C ABI library for Meson and writes a depfile."""
import argparse
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

COMPILER_WRAPPERS = frozenset({"ccache", "sccache", "distcc", "icecc", "env"})


def unwrap_compiler(value: str) -> str | None:
    """Return the executable from a compiler env var like ``ccache /path/to/cc -m64``."""
    try:
        tokens = shlex.split(value)
    except ValueError:
        tokens = value.split()
    for token in tokens:
        if "=" in token and not token.startswith(("/", ".")):
            continue
        if token.startswith("-"):
            continue
        if os.path.basename(token) in COMPILER_WRAPPERS:
            continue
        return token
    return None


def install_shared_lib(src: Path, dst: Path) -> None:
    """Copy a shared library atomically with executable permissions (0755)."""
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    try:
        shutil.copyfile(src, tmp)
        os.chmod(tmp, 0o755)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def parse_cargo_depfile(depfile: Path) -> list[str]:
    """Extract prerequisite paths from a Cargo-generated Makefile depfile."""
    text = depfile.read_text().replace("\\\n", " ")
    deps: list[str] = []
    for line in text.splitlines():
        if ":" not in line:
            continue
        _, _, rhs = line.partition(":")
        # Preserve escaped spaces inside paths.
        deps.extend(shlex.split(rhs))
    return deps


def iter_rattle_opt_sources(rattle_opt: Path) -> list[str]:
    """Collect all source/config files under ``rattle_opt/`` for Ninja incremental builds."""
    if not rattle_opt.is_dir():
        return []
    sources: list[str] = []
    for dirpath, dirnames, filenames in os.walk(rattle_opt, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames
            if not d.startswith("bazel-") and d not in {"build", ".git"}
        )
        for filename in sorted(filenames):
            path = Path(dirpath) / filename
            if not path.is_symlink():
                sources.append(str(path))
    return sources


def escape_depfile_path(path: str) -> str:
    return path.replace(" ", "\\ ")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cargo", required=True)
    parser.add_argument("--crate", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--depfile", required=True, type=Path)
    parser.add_argument("--linker", required=True)
    parser.add_argument(
        "--proved",
        action="store_true",
        help="link the proved AVX2 kernels; needs Bazel and the Rattle toolchain",
    )
    args = parser.parse_args()

    linker = unwrap_compiler(args.linker) or args.linker
    target_dir = args.out_dir.resolve() / "cargo-target"
    command = [
        args.cargo,
        "build",
        "--release",
        "--offline",
        "-p",
        "scipy-rattle",
        "--manifest-path",
        str(args.crate / "Cargo.toml"),
        "--target-dir",
        str(target_dir),
    ]
    if args.proved:
        command += ["--features", "rattle"]

    # Link with the compiler Meson uses, so that the library and the extensions that load it
    # agree on the C runtime.
    env = {
        **os.environ,
        "RUSTFLAGS": " ".join(
            filter(None, [os.environ.get("RUSTFLAGS"), f"-Clinker={linker}"])
        ),
    }
    if args.proved:
        # Meson/dev wrap compilers as `ccache /path/to/cc`. Bazel `which()` rejects that form.
        env["CC"] = linker
        for key in ("CXX", "CPP", "FC"):
            if key in env:
                compiler = unwrap_compiler(env[key])
                if compiler:
                    env[key] = compiler
                else:
                    env.pop(key, None)

    subprocess.run(command, check=True, env=env)

    name = "libscipy_rattle.dylib" if sys.platform == "darwin" else "libscipy_rattle.so"
    install_shared_lib(target_dir / "release" / name, args.out_dir / name)
    if args.proved:
        proved = "librattle_signal_rattle.so"
        install_shared_lib(
            args.crate / "rattle_opt" / "bazel-bin" / proved,
            args.out_dir / proved,
        )

    prereqs = parse_cargo_depfile(target_dir / "release" / "libscipy_rattle.d")
    for manifest in (
        args.crate / "Cargo.toml",
        args.crate / "Cargo.lock",
        args.crate / "capi" / "Cargo.toml",
    ):
        if manifest.exists():
            prereqs.append(str(manifest))
    if args.proved:
        prereqs.extend(iter_rattle_opt_sources(args.crate / "rattle_opt"))

    seen: set[str] = set()
    unique_prereqs = [p for p in prereqs if not (p in seen or seen.add(p))]
    target = escape_depfile_path(str(args.out_dir / name))
    deps_str = " ".join(escape_depfile_path(p) for p in unique_prereqs)
    args.depfile.write_text(f"{target}: {deps_str}\n")


if __name__ == "__main__":
    main()
