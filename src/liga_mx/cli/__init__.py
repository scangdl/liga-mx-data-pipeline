"""Liga MX Pipeline - CLI module."""

from .commands import (
    backtest,
    decay,
    fetch,
    predict,
    trade,
    train,
    update,
)

__all__ = [
    "update",
    "predict",
    "train",
    "trade",
    "decay",
    "backtest",
    "fetch",
]
