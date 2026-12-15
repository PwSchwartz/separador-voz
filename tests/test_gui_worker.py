"""Testes das threads da interface: sinais do PipelineWorker e da BackgroundTask."""

from collections.abc import Callable
from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot

from separador.cancellation import CancelToken
from separador.errors import SeparadorError
from separador.gui.worker import BackgroundTask, PipelineWorker, unexpected_error
from separador.models import JobConfig, JobResult, ProgressEvent
from separador.pipeline import UNEXPECTED_ERROR_MESSAGE
from tests.gui_fakes import PROGRESS, FakePipeline, make_result

JOB = JobConfig(input_path=Path("C:/videos/partida.mkv"), output_dir=Path("C:/videos"))
TIMEOUT_MS = 10_000


class Outcomes:
    """Registra os sinais de um PipelineWorker."""

    def __init__(self, worker: PipelineWorker) -> None:
        self.progress: list[ProgressEvent] = []
        self.results: list[JobResult] = []
        self.errors: list[SeparadorError] = []
        self.cancelled = 0
        worker.progressed.connect(self.progress.append)
        worker.succeeded.connect(self.results.append)
        worker.failed.connect(self.errors.append)
        worker.cancelled.connect(self._on_cancelled)

    def _on_cancelled(self) -> None:
        self.cancelled += 1

    @property
    def finals(self) -> int:
        return len(self.results) + len(self.errors) + self.cancelled


# Os sinais emitidos na thread de trabalho são observados por conexões fixas (Outcomes,
# TaskOutcome). O qtbot.waitSignal desconecta o sinal ao recebê-lo, e desconectar um
# sinal enquanto outra thread o emite pode derrubar o PySide6.


def run_worker(qtbot: QtBot, pipeline: FakePipeline, cancel: CancelToken | None = None) -> Outcomes:
    worker = PipelineWorker(pipeline, JOB, cancel or CancelToken())
    outcomes = Outcomes(worker)
    worker.start()
    worker.wait(TIMEOUT_MS)
    qtbot.waitUntil(lambda: outcomes.finals > 0, timeout=TIMEOUT_MS)
    return outcomes


def test_success_emits_progress_and_result(qtbot: QtBot) -> None:
    outcomes = run_worker(qtbot, FakePipeline())
    assert outcomes.progress == list(PROGRESS)
    assert outcomes.results == [make_result(JOB)]
    assert (outcomes.errors, outcomes.cancelled) == ([], 0)


def test_project_error_emits_failed(qtbot: QtBot) -> None:
    outcomes = run_worker(qtbot, FakePipeline("fail"))
    assert [error.user_message for error in outcomes.errors] == ["Não foi possível separar a voz."]
    assert outcomes.errors[0].detail == "CUDA error 999"
    assert (outcomes.results, outcomes.cancelled) == ([], 0)


def test_unexpected_exception_becomes_generic_error(qtbot: QtBot) -> None:
    outcomes = run_worker(qtbot, FakePipeline("bug"))
    [error] = outcomes.errors
    assert error.user_message == UNEXPECTED_ERROR_MESSAGE
    assert error.detail == "RuntimeError: bug interno"


def test_processing_cancelled_emits_cancelled(qtbot: QtBot) -> None:
    outcomes = run_worker(qtbot, FakePipeline("cancel"))
    assert outcomes.cancelled == 1
    assert (outcomes.results, outcomes.errors) == ([], [])


@pytest.mark.parametrize(
    "after_cancel",
    [None, SeparadorError("O FFmpeg foi interrompido.", "exit code 255")],
    ids=["cancelado", "erro-depois-de-cancelar"],
)
def test_cancel_token_stops_the_job(qtbot: QtBot, after_cancel: SeparadorError | None) -> None:
    pipeline = FakePipeline("wait")
    if after_cancel is not None:
        pipeline.after_cancel = after_cancel
    cancel = CancelToken()
    worker = PipelineWorker(pipeline, JOB, cancel)
    outcomes = Outcomes(worker)
    worker.start()
    qtbot.waitUntil(lambda: bool(outcomes.progress), timeout=TIMEOUT_MS)
    cancel.cancel()
    assert worker.wait(TIMEOUT_MS)
    qtbot.waitUntil(lambda: outcomes.finals > 0, timeout=TIMEOUT_MS)
    assert outcomes.cancelled == 1
    assert (outcomes.results, outcomes.errors) == ([], [])


def test_unexpected_error_keeps_type_and_message() -> None:
    error = unexpected_error(ValueError("valor ruim"))
    assert error.user_message == UNEXPECTED_ERROR_MESSAGE
    assert error.detail == "ValueError: valor ruim"


class TaskOutcome:
    """Registra os sinais de uma BackgroundTask."""

    def __init__(self, task: BackgroundTask) -> None:
        self.values: list[object] = []
        self.errors: list[object] = []
        task.succeeded.connect(self.values.append)
        task.failed.connect(self.errors.append)


def run_task(qtbot: QtBot, action: Callable[[], object]) -> TaskOutcome:
    task = BackgroundTask(action)
    outcome = TaskOutcome(task)
    task.start()
    assert task.wait(TIMEOUT_MS)
    qtbot.waitUntil(lambda: bool(outcome.values or outcome.errors), timeout=TIMEOUT_MS)
    return outcome


def test_background_task_emits_the_value(qtbot: QtBot) -> None:
    outcome = run_task(qtbot, lambda: 42)
    assert (outcome.values, outcome.errors) == ([42], [])


def test_background_task_emits_project_errors(qtbot: QtBot) -> None:
    error = SeparadorError("O arquivo não é um vídeo válido.")

    def fail() -> object:
        raise error

    outcome = run_task(qtbot, fail)
    assert (outcome.values, outcome.errors) == ([], [error])


def test_background_task_wraps_unexpected_errors(qtbot: QtBot) -> None:
    def fail() -> object:
        raise OSError("disco cheio")

    [error] = run_task(qtbot, fail).errors
    assert isinstance(error, SeparadorError)
    assert error.detail == "OSError: disco cheio"
