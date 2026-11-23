"""primos_prob: probabilidade de números primos."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("primos-probabilidade")
except PackageNotFoundError:  # pacote não instalado
    __version__ = "0+unknown"

__all__ = ["__version__"]
