"""Liga MX Pipeline — Data, Features, Models, Trading, Monitoring."""

__version__ = "0.3.0"
__author__ = "Armando Sánchez Cendejas"

from .config import get_config, load_config
from .data import master, sources, team_names
from .features import StateBuilder, add_advanced_features, build_features_master
from .models import BTTSModel, OneXTwoModel, Over25Model, BenterModel
from .monitoring import DecayDetector, MonthlyBacktest
from .trading import KellyStakeCalculator, PaperTrader

__all__ = [
    "get_config",
    "load_config",
    "team_names",
    "sources",
    "master",
    "StateBuilder",
    "build_features_master",
    "add_advanced_features",
    "BTTSModel",
    "Over25Model",
    "OneXTwoModel",
    "BenterModel",
    "PaperTrader",
    "KellyStakeCalculator",
    "DecayDetector",
    "MonthlyBacktest",
]
