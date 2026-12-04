from pathlib import Path
import subprocess
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class CMakeExtension(Extension):
    def __init__(self, name):
        super().__init__(name, sources=[])


class CMakeBuild(build_ext):
    def build_extension(self, extension):
        source_dir = Path(__file__).parent.resolve()
        build_dir = Path(self.build_temp) / "exampleai"
        output_dir = Path(self.get_ext_fullpath(extension.name)).parent.resolve()
        build_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        subprocess.check_call([
            "cmake", "-S", str(source_dir), "-B", str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={output_dir}",
            f"-DPython3_EXECUTABLE={sys.executable}",
        ])
        subprocess.check_call([
            "cmake", "--build", str(build_dir), "--config", "Release",
            "--target", "exampleai", "--parallel",
        ])


setup(
    name="exampleai-wb",
    version="1.1.0",
    description="C++ AI research and persistent-memory library",
    ext_modules=[CMakeExtension("exampleai")],
    cmdclass={"build_ext": CMakeBuild},
    zip_safe=False,
)
