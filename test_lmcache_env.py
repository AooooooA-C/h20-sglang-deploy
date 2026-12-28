"""Offline regression test for SGLang venv inheritance, without installing packages."""
import subprocess
import sys
import tempfile
import unittest
import venv
from pathlib import Path

from lmcache_env import python_bin


def purelib(folder):
    return Path(subprocess.check_output(
        [str(python_bin(folder)), "-c", "import sysconfig;print(sysconfig.get_path('purelib'))"],
        text=True).strip())


def package(site, name, version):
    dist = site / f"{name}-{version}.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n")


class TestInstall(unittest.TestCase):
    def test_inherit_and_isolate(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, mp = Path(tmp)/"base", Path(tmp)/"mp"
            venv.EnvBuilder(with_pip=False).create(base)
            site = purelib(base)
            (site/"pip.py").touch()
            for name, ver in (("sglang", "1.0.0"), ("torch", "2.14.1"),
                              ("transformers", "5.19.0"), ("grpcio", "1.81.1")):
                package(site, name, ver)
            cmd = [str(python_bin(base)), str(Path(__file__).with_name("lmcache_env.py")), str(mp)]
            subprocess.run(cmd, check=True)
            package(purelib(mp), "grpcio", "1.78.0")
            package(purelib(mp), "lmcache", "0.5.9")
            subprocess.run(cmd, check=True)
            for folder, grpc in ((mp, "1.78.0"), (mp/"client", "1.81.1")):
                subprocess.run([str(python_bin(folder)), "-c",
                                "from importlib.metadata import version; "
                                "assert version('lmcache') == '0.5.9'; "
                                "assert version('torch') == '2.14.1'; "
                                f"assert version('grpcio') == {grpc!r}"], check=True)
            self.assertFalse(list(site.glob("lmcache*")))
