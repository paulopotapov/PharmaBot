"""Builds ONNX graphs out of other ONNX graphs.

* `trees_to_onnx` makes gradient boosting deployable behind the same contract as the networks.
* `average` merges any number of models into one graph that returns their mean.
"""

from __future__ import annotations

import io

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, compose, helper
from pharmabot_sim.spec import N_CHANNELS, N_COMPONENTS, RUL_CAP_H, WINDOW
from skl2onnx import to_onnx as sklearn_to_onnx
from torch import nn

from .dataset import N_FEATURES, summary

OPSET = 18
OUTPUTS = ("rul", "risk")
DECIMALS = 4  # of the statistics that trees see. A channel usually spreads over about 1


class SummaryFeatures(nn.Module):
    """Same statistics as `pharmabot_features.pipeline.summary`, rounded, as a graph."""

    def forward(self, window: torch.Tensor) -> torch.Tensor:
        ch, half = window[..., :N_CHANNELS], WINDOW // 2
        age = window[:, -1, N_CHANNELS : N_CHANNELS + N_COMPONENTS]
        mean = ch.mean(1)
        std = (ch - mean.unsqueeze(1)).pow(2).mean(1).sqrt()
        trend = ch[:, half:].mean(1) - ch[:, :half].mean(1)
        missing = window[..., -1:].mean(1)
        out = torch.cat([mean, std, ch.amax(1), trend, age, missing], 1)
        return torch.round(out * 10**DECIMALS) / 10**DECIMALS


def _prepare(model: onnx.ModelProto, prefix: str, ir_version: int) -> onnx.ModelProto:
    model = compose.add_prefix(model, prefix)
    model.ir_version = ir_version
    return model


def _join(
    models: list[onnx.ModelProto],
    nodes: list,
    initializers: list,
    outputs: list,
    tie_input: list[str],
) -> bytes:
    """One graph with all `models`, their inputs fed by `window`, plus the closing `nodes`."""
    opsets: dict[str, int] = {}
    for m in models:
        for o in m.opset_import:
            opsets[o.domain] = max(opsets.get(o.domain, 0), o.version)
    window = helper.make_tensor_value_info(
        "window", TensorProto.FLOAT, ["batch", WINDOW, N_FEATURES]
    )
    graph = helper.make_graph(
        [helper.make_node("Identity", ["window"], [name]) for name in tie_input]
        + [n for m in models for n in m.graph.node]
        + nodes,
        "pharmabot",
        [window],
        outputs,
        initializer=[i for m in models for i in m.graph.initializer] + initializers,
    )
    functions = [f for m in models for f in m.functions]
    model = helper.make_model(
        graph,
        functions=functions,
        ir_version=models[0].ir_version,
        opset_imports=[helper.make_opsetid(d, v) for d, v in opsets.items()],
    )
    onnx.checker.check_model(model)
    return model.SerializeToString()


def _output_infos() -> list:
    return [
        helper.make_tensor_value_info(k, TensorProto.FLOAT, ["batch", N_COMPONENTS])
        for k in OUTPUTS
    ]


def tree_inputs(statistics: np.ndarray) -> np.ndarray:
    """Trees split between single values, and many statistics repeat, for example the mean of a
    counter. NumPy and ONNX disagree on their last digits, which sent 1% of the windows to another
    leaf and moved single forecasts by up to a day. Rounded numbers are the same for both."""
    return np.round(statistics, DECIMALS)


def trees_to_onnx(regressors: list, classifiers: list, sample: np.ndarray) -> bytes:
    """`sample` is a batch of windows used to check the conversion."""
    example = torch.from_numpy(sample[:3])
    program = torch.onnx.export(
        SummaryFeatures().eval(),
        (example,),
        dynamo=True,
        verbose=False,
        input_names=["window"],
        output_names=["features"],
        opset_version=OPSET,
        dynamic_shapes=({0: torch.export.Dim("batch", min=1)},),
    )
    buffer = io.BytesIO()
    onnx.save_model(program.model_proto, buffer)
    front = onnx.load_from_string(buffer.getvalue())
    models, nodes = [_prepare(front, "f_", front.ir_version)], []
    x = tree_inputs(summary(sample[:2])).astype(np.float32)
    rul, risk = [], []
    for i, (r, c) in enumerate(zip(regressors, classifiers, strict=True)):
        for kind, est, options in (("r", r, None), ("c", c, {"zipmap": False})):
            part = sklearn_to_onnx(
                est,
                x,
                target_opset={"": OPSET, "ai.onnx.ml": 3},
                options={id(est): options} if options else None,
            )
            prefix = f"{kind}{i}_"
            part = _prepare(part, prefix, front.ir_version)
            models.append(part)
            nodes.append(helper.make_node("Identity", ["f_features"], [part.graph.input[0].name]))
            (rul if kind == "r" else risk).append(part.graph.output[-1].name)
    one = helper.make_tensor("take_one", TensorProto.INT64, [1], [1])
    cap = helper.make_tensor("cap", TensorProto.FLOAT, [], [RUL_CAP_H])
    zero = helper.make_tensor("zero", TensorProto.FLOAT, [], [0.0])
    unit = helper.make_tensor("unit", TensorProto.FLOAT, [], [1.0])
    tail = [
        helper.make_node("Concat", rul, ["hours"], axis=1),
        helper.make_node("Div", ["hours", "cap"], ["share"]),
        helper.make_node("Clip", ["share", "zero", "unit"], ["rul"]),
        *[
            helper.make_node("Gather", [p, "take_one"], [f"p{i}"], axis=1)
            for i, p in enumerate(risk)
        ],
        helper.make_node("Concat", [f"p{i}" for i in range(len(risk))], ["risk"], axis=1),
    ]
    # the feature graph must come before the identities that feed the trees
    head, trees = models[0], models[1:]
    head.graph.node.extend(nodes)
    blob = _join(
        [head, *trees], tail, [one, cap, zero, unit], _output_infos(), [head.graph.input[0].name]
    )
    flat = tree_inputs(summary(sample))
    expected = np.column_stack([m.predict(flat) for m in regressors]).clip(0, RUL_CAP_H)
    got = run(blob, sample)[0] * RUL_CAP_H
    # a statistic right between two rounded values may still go either way, about 1 in 10,000
    if np.mean(np.abs(expected - got)) > 0.02:
        raise RuntimeError("converted trees differ from scikit-learn")
    return blob


def average(blobs: list[bytes]) -> bytes:
    """Networks clip nothing themselves, so every member is clipped before averaging."""
    models = []
    for i, blob in enumerate(blobs):
        m = onnx.load_from_string(blob)
        models.append(
            _prepare(m, f"m{i}_", max(onnx.load_from_string(b).ir_version for b in blobs))
        )
    n = len(blobs)
    nodes = [helper.make_node("Clip", [f"m{i}_rul", "lo", "hi"], [f"rul{i}"]) for i in range(n)]
    nodes += [
        helper.make_node("Mean", [f"rul{i}" for i in range(n)], ["rul"]),
        helper.make_node("Mean", [f"m{i}_risk" for i in range(n)], ["risk"]),
    ]
    lo = helper.make_tensor("lo", TensorProto.FLOAT, [], [0.0])
    hi = helper.make_tensor("hi", TensorProto.FLOAT, [], [1.0])
    return _join(models, nodes, [lo, hi], _output_infos(), [f"m{i}_window" for i in range(n)])


def run(blob: bytes, windows: np.ndarray, batch: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    session = ort.InferenceSession(blob, providers=["CPUExecutionProvider"])
    parts = [
        session.run(None, {"window": windows[i : i + batch]}) for i in range(0, len(windows), batch)
    ]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
