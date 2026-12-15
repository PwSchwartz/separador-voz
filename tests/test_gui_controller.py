"""Testes do controller da interface: estado da tela → JobConfig, validação e trabalhos."""

import gc
import threading
import weakref
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from pytestqt.qtbot import QtBot

from separador.errors import InvalidInputError, SeparadorError
from separador.gui.controller import (
    ALL_TRACKS_LABEL,
    NO_OUTPUT_MESSAGE,
    NO_VIDEO_MESSAGE,
    Controller,
    ScreenState,
    build_job,
    release_thread,
    steps_to_run,
    track_label,
    track_options,
    validation_problem,
)
from separador.gui.worker import BackgroundTask, PipelineWorker
from separador.models import (
    Device,
    HardwareInfo,
    JobConfig,
    JobResult,
    OutputSelection,
    Precision,
    ProgressEvent,
    StepName,
    SubtitleRules,
)
from tests.gui_fakes import (
    GPU_REASON,
    HARDWARE,
    PROGRESS,
    FakeMedia,
    FakePipeline,
    fake_choose_device,
    one_track,
    two_tracks,
)

VIDEO = Path("C:/videos/partida.mkv")
TIMEOUT_MS = 10_000


# --- Estado da tela → JobConfig -------------------------------------------------------


def test_default_state_becomes_default_job() -> None:
    job = build_job(ScreenState(video=VIDEO))
    assert job == JobConfig(input_path=VIDEO, output_dir=VIDEO.parent)


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"track": 1}, {"audio_track": 1}),
        ({"track": None}, {"audio_track": None}),
        ({"language": "pt"}, {"source_language": "pt"}),
        ({"language": None}, {"source_language": None}),
        ({"precision": Precision.FAST}, {"precision": Precision.FAST}),
        ({"precision": Precision.MAX}, {"precision": Precision.MAX}),
        ({"device": Device.CUDA}, {"device": Device.CUDA}),
        ({"device": Device.CPU}, {"device": Device.CPU}),
        ({"output_dir": Path("D:/saida")}, {"output_dir": Path("D:/saida")}),
        (
            {"max_chars": 32, "max_lines": 1},
            {"subtitle_rules": SubtitleRules(max_chars_per_line=32, max_lines=1)},
        ),
        (
            {"voice": False, "background": True, "subtitles": False},
            {"outputs": OutputSelection(voice=False, background=True, subtitles=False)},
        ),
        (
            {"voice": True, "background": False, "subtitles": True},
            {"outputs": OutputSelection(voice=True, background=False, subtitles=True)},
        ),
    ],
)
def test_each_screen_option_reaches_the_job(
    changes: dict[str, Any], expected: dict[str, Any]
) -> None:
    job = build_job(replace(ScreenState(video=VIDEO), **changes))
    assert job == replace(JobConfig(input_path=VIDEO, output_dir=VIDEO.parent), **expected)


def test_translation_is_never_requested() -> None:
    assert build_job(ScreenState(video=VIDEO)).target_language is None


def test_no_video_is_a_validation_problem() -> None:
    assert validation_problem(ScreenState()) == NO_VIDEO_MESSAGE
    with pytest.raises(InvalidInputError) as caught:
        build_job(ScreenState())
    assert caught.value.user_message == NO_VIDEO_MESSAGE


def test_no_output_checked_is_a_validation_problem() -> None:
    state = ScreenState(video=VIDEO, voice=False, background=False, subtitles=False)
    assert validation_problem(state) == NO_OUTPUT_MESSAGE
    with pytest.raises(InvalidInputError) as caught:
        build_job(state)
    assert caught.value.user_message == NO_OUTPUT_MESSAGE


def test_valid_state_has_no_problem() -> None:
    assert validation_problem(ScreenState(video=VIDEO, voice=False, background=False)) is None


def test_invalid_subtitle_rules_become_invalid_input() -> None:
    with pytest.raises(InvalidInputError):
        build_job(ScreenState(video=VIDEO, max_lines=0))


# --- Faixas e etapas ----------------------------------------------------------------


def test_track_options_list_each_track_and_the_mix() -> None:
    assert track_options(two_tracks()) == [
        ("Faixa 0: Jogo", 0),
        ("Faixa 1", 1),
        (ALL_TRACKS_LABEL, None),
    ]


def test_single_track_has_only_one_option() -> None:
    assert track_options(one_track()) == [("Faixa 0", None)]


def test_track_label_uses_title_when_present() -> None:
    assert track_label(2, "Microfone") == "Faixa 2: Microfone"
    assert track_label(2, None) == "Faixa 2"
    assert track_label(2, "") == "Faixa 2"


def test_steps_to_run_follow_the_outputs() -> None:
    every = (
        StepName.EXTRACT_AUDIO,
        StepName.SEPARATE,
        StepName.TRANSCRIBE,
        StepName.BUILD_SUBTITLES,
        StepName.EXPORT,
    )
    audio_only = (StepName.EXTRACT_AUDIO, StepName.SEPARATE, StepName.EXPORT)
    assert steps_to_run(ScreenState(video=VIDEO)) == every
    assert steps_to_run(ScreenState(video=VIDEO, subtitles=False)) == audio_only
    assert steps_to_run(ScreenState(voice=False, background=False, subtitles=False)) == ()


# --- Controller -----------------------------------------------------------------------


class Factory:
    """Conta quantos Pipelines o controller cria."""

    def __init__(self, pipeline: FakePipeline) -> None:
        self.pipeline = pipeline
        self.created = 0

    def __call__(self) -> FakePipeline:
        self.created += 1
        return self.pipeline


@pytest.fixture
def pipeline() -> FakePipeline:
    return FakePipeline()


@pytest.fixture
def factory(pipeline: FakePipeline) -> Factory:
    return Factory(pipeline)


@pytest.fixture
def media() -> FakeMedia:
    return FakeMedia()


@pytest.fixture
def controller(factory: Factory, media: FakeMedia, qtbot: QtBot) -> Iterator[Controller]:
    controller = Controller(
        pipeline_factory=factory,
        hardware_detector=lambda: HARDWARE,
        device_chooser=fake_choose_device,
        media_inspector=media,
    )
    yield controller
    media.release.set()
    controller.shutdown()


def test_hardware_is_detected_in_the_background(controller: Controller, qtbot: QtBot) -> None:
    assert controller.device_decision(Device.AUTO, Precision.BALANCED) is None
    with qtbot.waitSignal(controller.hardware_ready, timeout=TIMEOUT_MS) as signal:
        controller.check_hardware()
    assert signal.args == [HARDWARE]
    decision = controller.device_decision(Device.AUTO, Precision.BALANCED)
    assert decision is not None
    assert (decision.device, decision.reason) == (Device.CUDA, GPU_REASON)


def test_hardware_failure_falls_back_to_cpu(media: FakeMedia, qtbot: QtBot) -> None:
    def broken() -> HardwareInfo:
        raise SeparadorError("Falha ao consultar a GPU.")

    controller = Controller(
        pipeline_factory=FakePipeline,
        hardware_detector=broken,
        device_chooser=fake_choose_device,
        media_inspector=media,
    )
    with qtbot.waitSignal(controller.hardware_ready, timeout=TIMEOUT_MS) as signal:
        controller.check_hardware()
    controller.shutdown()
    assert signal.args == [HardwareInfo(gpus=(), cpu_count=1)]
    decision = controller.device_decision(Device.AUTO, Precision.BALANCED)
    assert decision is not None and decision.device is Device.CPU


def test_load_video_reports_the_tracks(controller: Controller, qtbot: QtBot) -> None:
    with qtbot.waitSignal(controller.media_ready, timeout=TIMEOUT_MS) as signal:
        controller.load_video(VIDEO)
    assert signal.args == [VIDEO, two_tracks()]


def test_load_video_reports_failures(
    controller: Controller, media: FakeMedia, qtbot: QtBot
) -> None:
    error = SeparadorError("O arquivo não é um vídeo válido.")
    media.errors[VIDEO] = error
    with qtbot.waitSignal(controller.media_failed, timeout=TIMEOUT_MS) as signal:
        controller.load_video(VIDEO)
    assert signal.args == [VIDEO, error]


def test_stale_video_results_are_ignored(
    controller: Controller, media: FakeMedia, qtbot: QtBot
) -> None:
    newer = Path("C:/videos/outra.mp4")
    media.held.add(VIDEO)
    media.infos[newer] = one_track()
    received: list[object] = []
    controller.media_ready.connect(lambda path, info: received.append(path))
    controller.load_video(VIDEO)
    with qtbot.waitSignal(controller.media_ready, timeout=TIMEOUT_MS):
        controller.load_video(newer)
    media.release.set()
    controller.shutdown()
    qtbot.wait(50)  # entrega dos sinais enfileirados da primeira leitura
    assert received == [newer]


def test_job_emits_steps_progress_and_result(
    controller: Controller, pipeline: FakePipeline, qtbot: QtBot
) -> None:
    started: list[object] = []
    events: list[ProgressEvent] = []
    busy: list[bool] = []
    controller.job_started.connect(started.append)
    controller.progressed.connect(events.append)
    controller.busy_changed.connect(busy.append)
    with qtbot.waitSignal(controller.succeeded, timeout=TIMEOUT_MS) as signal:
        controller.start(ScreenState(video=VIDEO, subtitles=False))
        assert controller.busy
    qtbot.waitUntil(lambda: not controller.busy, timeout=TIMEOUT_MS)
    result = signal.args[0]
    assert isinstance(result, JobResult)
    assert result.subtitle_path is None
    assert started == [(StepName.EXTRACT_AUDIO, StepName.SEPARATE, StepName.EXPORT)]
    assert events == list(PROGRESS)
    assert busy == [True, False]
    assert pipeline.jobs == [build_job(ScreenState(video=VIDEO, subtitles=False))]


def test_pipeline_is_created_once_and_reused(
    controller: Controller, factory: Factory, pipeline: FakePipeline, qtbot: QtBot
) -> None:
    assert factory.created == 0
    for _ in range(2):
        with qtbot.waitSignal(controller.succeeded, timeout=TIMEOUT_MS):
            controller.start(ScreenState(video=VIDEO))
        qtbot.waitUntil(lambda: not controller.busy, timeout=TIMEOUT_MS)
    assert factory.created == 1
    assert len(pipeline.jobs) == 2


def test_invalid_state_does_not_start(controller: Controller, factory: Factory) -> None:
    with pytest.raises(InvalidInputError):
        controller.start(ScreenState())
    assert not controller.busy
    assert factory.created == 0


def test_second_job_is_refused_while_busy(
    controller: Controller, pipeline: FakePipeline, qtbot: QtBot
) -> None:
    pipeline.mode = "wait"
    controller.start(ScreenState(video=VIDEO))
    with pytest.raises(InvalidInputError):
        controller.start(ScreenState(video=VIDEO))
    pipeline.release.set()
    qtbot.waitUntil(lambda: not controller.busy, timeout=TIMEOUT_MS)
    assert len(pipeline.jobs) == 1


def test_cancel_triggers_the_token(
    controller: Controller, pipeline: FakePipeline, qtbot: QtBot
) -> None:
    pipeline.mode = "wait"
    with qtbot.waitSignal(controller.progressed, timeout=TIMEOUT_MS):
        controller.start(ScreenState(video=VIDEO))
    with qtbot.waitSignal(controller.cancelled, timeout=TIMEOUT_MS):
        controller.cancel()
    qtbot.waitUntil(lambda: not controller.busy, timeout=TIMEOUT_MS)


def test_cancel_without_job_does_nothing(controller: Controller) -> None:
    controller.cancel()
    assert not controller.busy


def test_failure_is_forwarded(controller: Controller, pipeline: FakePipeline, qtbot: QtBot) -> None:
    pipeline.mode = "fail"
    with qtbot.waitSignal(controller.failed, timeout=TIMEOUT_MS) as signal:
        controller.start(ScreenState(video=VIDEO))
    qtbot.waitUntil(lambda: not controller.busy, timeout=TIMEOUT_MS)
    assert isinstance(signal.args[0], SeparadorError)
    assert signal.args[0].detail == "CUDA error 999"


# --- Threads só são apagadas depois de terminar --------------------------------------


def test_release_thread_waits_for_the_thread_to_end() -> None:
    task = BackgroundTask(lambda: threading.Event().wait(0.2))
    task.start()
    release_thread(task)
    assert task.isFinished()


def test_finished_threads_are_not_running_when_released(
    controller: Controller, pipeline: FakePipeline, qtbot: QtBot
) -> None:
    pipeline.mode = "wait"
    controller.start(ScreenState(video=VIDEO))
    worker = controller._worker
    assert isinstance(worker, PipelineWorker)
    finished_when_idle: list[bool] = []
    controller.busy_changed.connect(lambda busy: finished_when_idle.append(worker.isFinished()))
    pipeline.release.set()
    qtbot.waitUntil(lambda: not controller.busy, timeout=TIMEOUT_MS)
    assert finished_when_idle == [True]


def test_releasing_the_controller_before_its_threads_is_safe(
    media: FakeMedia, qapp: QCoreApplication
) -> None:
    """A thread não pode ser filha do controller (antes, isto derrubava o processo)."""
    controller = Controller(
        pipeline_factory=FakePipeline,
        hardware_detector=lambda: HARDWARE,
        device_chooser=fake_choose_device,
        media_inspector=media,
    )
    controller.check_hardware()
    controller.shutdown()  # a thread terminou; o `finished` ainda está na fila
    alive = weakref.ref(controller)
    del controller
    gc.collect()
    for _ in range(3):
        QCoreApplication.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    gc.collect()
    assert alive() is None
