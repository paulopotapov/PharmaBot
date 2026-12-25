"""Small helpers for tables in Markdown."""

from __future__ import annotations

NAME = {
    "ensemble": "Networks averaged",
    "hybrid": "Networks and boosting averaged",
    "pair": "GRU and boosting averaged",
    "mixture": "GRU and boosting, weighted by component",
    "gbm": "Gradient boosting",
    "lstm": "LSTM",
    "lstm_physics": "LSTM with physics loss",
    "gru": "GRU",
    "tcn": "Temporal convolutional network",
    "transformer": "Transformer",
    "survival": "Weibull survival network",
    "random_forest": "Random forest",
    "ridge": "Linear (ridge) regression",
    "weibull": "Weibull by age",
    "age": "Replacement by age",
    "autoencoder": "Autoencoder",
    "pca": "PCA",
    "zscore": "Per-channel z-score",
    "isolation_forest": "Isolation forest",
}


def model_name(key: str) -> str:
    """`gbm` is the model of version 2, `gbm_varied` the same kind trained on varied robots."""
    base = key.removesuffix("_varied")
    return NAME.get(base, base) + (", varied robots" if base != key else "")


def percent(v: float | None, digits: int = 1) -> str:
    return "n/a" if v is None else f"{100 * v:.{digits}f}%"


def table(head: list[str], rows: list[list[str]]) -> str:
    line = "|" + "|".join(["---", *["---:"] * (len(head) - 1)]) + "|"
    body = ["| " + " | ".join(r) + " |" for r in [head, *rows]]
    return "\n".join([body[0], line, *body[1:]]) + "\n"
