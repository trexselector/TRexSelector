"""
Core C++ bindings for TRexSelector
"""
from __future__ import annotations
import numpy
import typing
from . import metrics
from . import ml_methods
from . import trex_selector_methods
from . import tsolvers
from . import utils
__all__: list[str] = ['metrics', 'ml_methods', 'trex_selector_methods', 'tsolvers', 'utils']
def _require_design(X: typing.Any, name: str = 'X') -> numpy.ndarray:
    """
    Return X if the library can read it without a copy: a float64 array in Fortran order. Raise TypeError for another object, with the text that names the conversion.
    """
