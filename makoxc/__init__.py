"""MakoXC: matrix-aligned exchange-correlation engine for tensor-core GPUs."""
__version__ = '0.2.0'
from .core import MakoXC, Options
__all__ = ['MakoXC', 'Options', 'accelerate', 'install', 'uninstall']

def accelerate(mf, **options):
    """Make one GPU4PySCF Kohn-Sham object use MakoXC. Returns mf."""
    from .gpu4pyscf import accelerate as f
    return f(mf, **options)

def install(**options):
    """Make every GPU4PySCF RKS / UKS / ROKS object created from now on use MakoXC."""
    from .gpu4pyscf import install as f
    f(**options)

def uninstall():
    from .gpu4pyscf import uninstall as f
    f()
