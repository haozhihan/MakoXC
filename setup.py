import os, subprocess
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

class Make(build_ext):
    """Compile libmakoxc.so with nvcc through the Makefile."""
    def get_ext_filename(self, name): return os.path.join(*name.split('.')) + '.so'
    def build_extension(self, ext):
        out = os.path.abspath(self.get_ext_fullpath(ext.name))
        cmd = ['make', f'-j{min(4, os.cpu_count() or 1)}', f'OUT={out}', f'BUILD={os.path.abspath(self.build_temp)}']
        cmd += [f'{k}={os.environ[k]}' for k in ('CUDA_HOME', 'NVCC', 'ARCH') if os.environ.get(k)]
        subprocess.check_call(cmd, cwd=os.path.dirname(os.path.abspath(__file__)))

setup(ext_modules=[Extension('makoxc.libmakoxc', [])], cmdclass={'build_ext': Make})
