"""PyTorch to ONNX, with a numerical check that both give the same answer."""

from __future__ import annotations

import io
import logging
import warnings

import numpy as np
import onnx
import onnxruntime as ort
import torch
from pharmabot_sim.spec import N_CHANNELS, WINDOW
from torch import nn

from .dataset import N_FEATURES
from .models import Autoencoder


class WithProbability(nn.Module):
    """Serving wrapper: returns the risk as a probability instead of a logit."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, window: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rul, logit = self.model(window)
        return rul, torch.sigmoid(logit)


def to_onnx(model: nn.Module, tolerance: float = 1e-3) -> bytes:
    anomaly = isinstance(model, Autoencoder)
    wrapped = (model if anomaly else WithProbability(model)).eval()
    features = N_CHANNELS if anomaly else N_FEATURES
    example = torch.randn(3, WINDOW, features)
    logging.getLogger("onnxscript").setLevel(logging.ERROR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        program = torch.onnx.export(
            wrapped,
            (example,),
            dynamo=True,
            verbose=False,
            input_names=["window"],
            output_names=["residual"] if anomaly else ["rul", "risk"],
            dynamic_shapes=({0: torch.export.Dim("batch", min=1)},),
        )
    buffer = io.BytesIO()
    onnx.save_model(program.model_proto, buffer)
    blob = buffer.getvalue()
    session = ort.InferenceSession(blob, providers=["CPUExecutionProvider"])
    for batch in (1, 5):
        x = torch.randn(batch, WINDOW, features)
        with torch.no_grad():
            expected = wrapped(x)
        expected = [expected] if anomaly else list(expected)
        for a, b in zip(expected, session.run(None, {"window": x.numpy()}), strict=True):
            if not np.allclose(a.numpy(), b, atol=tolerance):
                raise RuntimeError("ONNX output differs from PyTorch")
    return blob
