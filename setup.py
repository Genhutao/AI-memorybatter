"""Bundle the Rust shared library in platform-specific Python wheels."""
from pathlib import Path
import shutil
import subprocess
import sys
from setuptools import Distribution, setup
from setuptools.command.build_py import build_py


class NativeDistribution(Distribution):
    def has_ext_modules(self):
        return True


class BuildNative(build_py):
    def run(self):
        root = Path(__file__).resolve().parent
        target = root / "target"
        subprocess.run(["cargo", "build", "--release", "--locked", "--lib",
                        "--target-dir", str(target)], cwd=root, check=True)
        super().run()
        lib = {"win32": "memorybatter.dll", "darwin": "libmemorybatter.dylib"}.get(
            sys.platform, "libmemorybatter.so"
        )
        shutil.copy2(target / "release" / lib, Path(self.build_lib) / "memorybatter" / lib)
        shutil.copy2(root / "docs" / "THIRD_PARTY_NOTICES.txt", Path(self.build_lib) / "memorybatter")


setup(cmdclass={"build_py": BuildNative}, distclass=NativeDistribution)
