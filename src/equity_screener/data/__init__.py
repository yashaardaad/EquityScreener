"""Data loaders for WRDS datasets."""

from .compustat import CompustatLoader
from .crsp import CRSPLoader
from .ibes import IBESLoader
from .insider import InsiderLoader
from .linker import CRSPCompustatLinker

__all__ = [
    "CompustatLoader",
    "CRSPLoader",
    "IBESLoader",
    "InsiderLoader",
    "CRSPCompustatLinker",
]
