"""Abertura de modelos ONNX, sempre na CPU."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, cast

import numpy.typing as npt

from separador import config


class InferenceSession(Protocol):
    """O que se usa de uma sessão do onnxruntime (os testes injetam uma falsa)."""

    def run(
        self, output_names: Sequence[str], input_feed: Mapping[str, npt.NDArray[Any]]
    ) -> Sequence[npt.NDArray[Any]]: ...


def cpu_session(model: Path) -> InferenceSession:
    """Sessão do modelo. O onnxruntime só é importado aqui, para não atrasar a abertura."""
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = config.DIARIZATION_CPU_THREADS
    options.log_severity_level = 3  # só erros: os avisos de otimização não interessam
    session = onnxruntime.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    return cast(InferenceSession, session)
