"""EpiC: fast detection of abrupt changes in epidemiological models.

Pein, Rimella and Romano, *Fast Detection of Abrupt Changes in Epidemiological Models*.
"""

from importlib.metadata import PackageNotFoundError, version as _version

from .detection import epic, epic_single_change, pre_tuning
from .likelihoods import PAL
from .model import SEIR, SEIRAH, SIR, AsymptoticSIR
from .simulation import simulate
from .utils import plot_epidemic

try:
    __version__ = _version("epic-changepoint")
except PackageNotFoundError:  # imported from a source tree that was not installed
    __version__ = "unknown"

__all__ = [
    "epic",
    "epic_single_change",
    "pre_tuning",
    "PAL",
    "SIR",
    "SEIR",
    "SEIRAH",
    "AsymptoticSIR",
    "simulate",
    "plot_epidemic",
]
