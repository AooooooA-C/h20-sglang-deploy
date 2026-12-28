"""Create LMCache environments using the image's existing SGLang and CUDA stack."""
import importlib.metadata as meta
from pathlib import Path
import subprocess
import sys
import sysconfig
import venv


def python_bin(folder):
    return folder / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python3")


def version(name):
    try:
        return meta.version(name)
    except meta.PackageNotFoundError:
        raise SystemExit(f"{name} missing in {sys.executable}. Check SGLANG_PYTHON.") from None


def prepare(root):
    base = Path(sysconfig.get_path("purelib")).resolve()
    if root == Path("/") or Path(sys.prefix).resolve() in (root, root / "client"):
        raise SystemExit("LMCACHE_VENV must be separate from the SGLang environment")
    if version("sglang").split("+")[0] != "1.0.0":
        raise SystemExit("Expected SGLang 1.0.0")
    print("SGLang Python:", sys.executable, "site-packages:", base)
    pins = {name: version(name) for name in ("torch", "transformers", "sglang")}
    for name in ("torchaudio", "torchvision", "triton", "cuda-bindings", "cuda-python", "cuda-toolkit"):
        if dist := next(meta.distributions(name=name), None):
            pins[name] = dist.version

    def create(folder, extra=()):
        marker = folder / ".sglang-base"
        if folder.exists() and any(folder.iterdir()) and (
            not marker.exists() or marker.read_text() != str(base)
        ):
            raise SystemExit(f"Refusing to change unrelated environment: {folder}")
        folder.mkdir(parents=True, exist_ok=True)
        marker.write_text(str(base))
        venv.EnvBuilder(with_pip=False, symlinks=sys.platform != "win32").create(folder)
        python = python_bin(folder)
        site = Path(subprocess.check_output(
            [str(python), "-c", "import sysconfig;print(sysconfig.get_path('purelib'))"],
            text=True).strip())
        # addsitedir also processes the image's editable SGLang installation.
        (site / "sglang_base.pth").write_text("".join(
            f"import site, sys; {str(path)!r} in sys.path or site.addsitedir({str(path)!r})\n"
            for path in (base, *extra)))
        return site

    # Daemon: its own gRPC takes precedence. Client: the original gRPC comes first.
    daemon = create(root)
    create(root / "client", (daemon,))
    constraints = "".join(f"{name}=={v}\n" for name, v in pins.items())
    (root / "engine.constraints").write_text(constraints)
    print(constraints, end="")
    for env in (root, root / "client"):
        subprocess.run([str(python_bin(env)), "-c",
                        "from importlib.metadata import version; "
                        "assert version('sglang').split('+')[0]=='1.0.0'; import pip"], check=True)
    subprocess.run([str(python_bin(root / "client")), "-c",
                    "from importlib.metadata import version; "
                    f"assert version('grpcio') == {version('grpcio')!r}, 'gRPC version mismatch'"],
                   check=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]).resolve())
