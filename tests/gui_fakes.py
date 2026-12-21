"""Pipeline, hardware, leitura de vídeo e diálogos falsos para os testes da interface."""

import threading
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

from PySide6.QtWidgets import QWidget

from separador.cancellation import CancelToken
from separador.errors import ProcessingCancelled, SeparadorError
from separador.glossaries.store import GlossaryStore
from separador.gui.clip_player import ClipPlayer
from separador.gui.dialogs import Dialogs
from separador.gui.translate_dialog import TranslateOptions
from separador.model_manager import ModelManager
from separador.models import (
    AudioTrack,
    Device,
    DeviceDecision,
    GpuInfo,
    HardwareInfo,
    JobConfig,
    JobResult,
    MediaInfo,
    Precision,
    ProgressCallback,
    ProgressEvent,
    RebuildResult,
    SavedJob,
    SpeakerChoices,
    StepName,
    SubtitleTranslationJob,
    SubtitleTranslationResult,
    UpdateCheck,
)
from separador.subtitle_rebuild import SubtitleRebuildRunner
from separador.translation_job import SubtitleTranslationRunner

WAIT_TIMEOUT = 10.0  # segundos; evita travar a suíte se um teste der errado
GPU = GpuInfo(0, "GPU de teste", 8.0, 7.5, "999.99")
HARDWARE = HardwareInfo(gpus=(GPU,), cpu_count=8)
GPU_REASON = "GPU de teste com VRAM suficiente."

PROGRESS = (
    ProgressEvent(StepName.EXTRACT_AUDIO, 0.5, 0.05, "Extraindo o áudio…"),
    ProgressEvent(StepName.SEPARATE, 0.5, 0.3, "Separando voz e fundo…"),
    ProgressEvent(StepName.TRANSCRIBE, 0.5, 0.6, "Transcrevendo a fala…"),
)


def make_result(job: JobConfig, warnings: tuple[str, ...] = ()) -> JobResult:
    folder = job.output_dir / job.input_path.stem
    target = job.target_language
    return JobResult(
        voice_path=folder / "voz.wav" if job.outputs.voice else None,
        background_path=folder / "fundo.wav" if job.outputs.background else None,
        subtitle_path=folder / "legenda.srt" if job.outputs.subtitles else None,
        translated_subtitle_path=folder / f"legenda.{target}.srt" if target else None,
        detected_language="en",
        elapsed_seconds=7.29,
        output_folder=folder,
        device_used=Device.CUDA,
        warnings=warnings,
        step_seconds={StepName.SEPARATE: 1.0},
    )


def two_tracks() -> MediaInfo:
    return MediaInfo(
        duration=15.0,
        audio_tracks=(
            AudioTrack(0, "aac", 2, 48000, "Jogo"),
            AudioTrack(1, "aac", 2, 48000, None),
        ),
    )


def one_track() -> MediaInfo:
    return MediaInfo(duration=75.0, audio_tracks=(AudioTrack(0, "aac", 2, 48000, None),))


def fake_choose_device(
    requested: Device, precision: Precision, hardware: HardwareInfo
) -> DeviceDecision:
    if requested is Device.CPU or not hardware.gpus:
        return DeviceDecision(Device.CPU, None, "Escolhido pelo usuário.")
    return DeviceDecision(Device.CUDA, hardware.gpus[0], GPU_REASON)


class FakePipeline:
    """Pipeline falso; `mode` escolhe o desfecho.

    "ok" termina com sucesso; "fail" lança SeparadorError; "bug" lança RuntimeError;
    "cancel" lança ProcessingCancelled; "wait" emite o progresso e espera o
    cancelamento (ou `release`), lançando então `after_cancel`.
    """

    def __init__(self, mode: str = "ok") -> None:
        self.mode = mode
        self.jobs: list[JobConfig] = []
        self.warnings: tuple[str, ...] = ()
        self.names_corrected: int | None = None
        self.after_cancel: SeparadorError = ProcessingCancelled("Cancelado.")
        self.release = threading.Event()

    def run(self, job: JobConfig, on_progress: ProgressCallback, cancel: CancelToken) -> JobResult:
        self.jobs.append(job)
        for event in PROGRESS:
            on_progress(event)
        if self.mode == "fail":
            raise SeparadorError("Não foi possível separar a voz.", "CUDA error 999")
        if self.mode == "bug":
            raise RuntimeError("bug interno")
        if self.mode == "cancel":
            raise ProcessingCancelled("Cancelado.")
        if self.mode == "wait":
            while not cancel.is_cancelled and not self.release.is_set():
                threading.Event().wait(0.01)
            if cancel.is_cancelled:
                raise self.after_cancel
        return replace(make_result(job, self.warnings), names_corrected=self.names_corrected)


class FakeSubtitleTranslator:
    """Tradução de .srt falsa; `mode` escolhe o desfecho, como no FakePipeline."""

    def __init__(self, mode: str = "ok") -> None:
        self.mode = mode
        self.jobs: list[SubtitleTranslationJob] = []
        self.warnings: tuple[str, ...] = ()

    def run(
        self, job: SubtitleTranslationJob, on_progress: ProgressCallback, cancel: CancelToken
    ) -> SubtitleTranslationResult:
        self.jobs.append(job)
        on_progress(ProgressEvent(StepName.TRANSLATE, 0.5, 0.5, "Traduzindo a legenda…"))
        if self.mode == "fail":
            raise SeparadorError("Não foi possível traduzir.", "detalhe")
        while self.mode == "wait" and not cancel.is_cancelled:
            threading.Event().wait(0.01)
        cancel.raise_if_cancelled()
        output = job.input_path.with_suffix(f".{job.target_language}.srt")
        skipped = self.mode == "skip"
        return SubtitleTranslationResult(
            None if skipped else output, "en", 2, 3.0, Device.CUDA, self.warnings
        )


class FakeMedia:
    """Leitura de vídeo falsa: devolve `infos[path]` ou lança o erro de `errors[path]`.

    Os caminhos em `held` só respondem depois de `release.set()`.
    """

    def __init__(self) -> None:
        self.infos: dict[Path, MediaInfo] = {}
        self.errors: dict[Path, SeparadorError] = {}
        self.held: set[Path] = set()
        self.release = threading.Event()
        self.calls: list[Path] = []

    def __call__(self, path: Path) -> MediaInfo:
        self.calls.append(path)
        if path in self.held:
            self.release.wait(WAIT_TIMEOUT)
        if path in self.errors:
            raise self.errors[path]
        return self.infos.get(path, two_tracks())


class FakeDialogs(Dialogs):
    """Diálogos simulados: respostas pré-definidas e registro das chamadas."""

    def __init__(self) -> None:
        self.video: Path | None = None
        self.folder: Path | None = None
        self.confirm = True
        self.confirm_restore = True
        self.video_starts: list[Path | None] = []
        self.folder_starts: list[Path | None] = []
        self.restore_questions = 0
        self.errors: list[tuple[SeparadorError, Path | None]] = []
        self.confirmations = 0
        self.opened: list[Path] = []
        self.about_notices: list[Path | None] = []
        self.models_shown = 0
        self.models_with_speakers: list[bool] = []
        self.subtitle: Path | None = None
        self.subtitle_starts: list[Path | None] = []
        self.translate_options: list[TranslateOptions] = []
        self.confirm_delete = True
        self.delete_questions: list[str] = []
        self.glossary_name: str | None = None
        self.csv: Path | None = None
        self.csv_names: list[str] = []
        self.on_edit: Callable[[GlossaryStore, str | None], str | None] = lambda _, name: name
        self.job_folder: Path | None = None
        self.job_folder_starts: list[Path | None] = []
        self.speakers_shown: list[tuple[Path, SavedJob]] = []
        self.update_results: list[UpdateCheck] = []
        self.release_notes: list[tuple[str, str]] = []
        self.download_from_notes = False
        self.urls: list[str] = []

    def choose_video(self, parent: QWidget, start: Path | None) -> Path | None:
        self.video_starts.append(start)
        return self.video

    def choose_folder(self, parent: QWidget, start: Path | None) -> Path | None:
        self.folder_starts.append(start)
        return self.folder

    def confirm_restore_defaults(self, parent: QWidget) -> bool:
        self.restore_questions += 1
        return self.confirm_restore

    def show_error(self, parent: QWidget, error: SeparadorError, log_path: Path | None) -> None:
        self.errors.append((error, log_path))

    def confirm_close(self, parent: QWidget) -> bool:
        self.confirmations += 1
        return self.confirm

    def open_folder(self, folder: Path) -> None:
        self.opened.append(folder)

    def show_about(self, parent: QWidget, notices: Path | None) -> None:
        self.about_notices.append(notices)

    def show_models(
        self, parent: QWidget, manager: ModelManager, log_path: Path | None, speakers: bool
    ) -> None:
        self.models_shown += 1
        self.models_with_speakers.append(speakers)

    def choose_subtitle(self, parent: QWidget, start: Path | None) -> Path | None:
        self.subtitle_starts.append(start)
        return self.subtitle

    def show_translate(
        self,
        parent: QWidget,
        translator: SubtitleTranslationRunner,
        options: TranslateOptions,
        log_path: Path | None,
    ) -> None:
        self.translate_options.append(options)

    def confirm_delete_models(self, parent: QWidget, size: str) -> bool:
        self.delete_questions.append(size)
        return self.confirm_delete

    def edit_glossaries(
        self, parent: QWidget, store: GlossaryStore, active: str | None, log_path: Path | None
    ) -> str | None:
        return self.on_edit(store, active)

    def ask_glossary_name(self, parent: QWidget, title: str, current: str) -> str | None:
        return self.glossary_name

    def confirm_delete_glossary(self, parent: QWidget, name: str) -> bool:
        self.delete_questions.append(name)
        return self.confirm_delete

    def choose_csv(self, parent: QWidget) -> Path | None:
        return self.csv

    def choose_csv_to_save(self, parent: QWidget, filename: str) -> Path | None:
        self.csv_names.append(filename)
        return self.csv

    def open_file(self, path: Path) -> None:
        self.opened.append(path)

    def show_update_result(self, parent: QWidget, check: UpdateCheck) -> None:
        self.update_results.append(check)

    def show_release_notes(self, parent: QWidget, version: str, notes: str) -> bool:
        self.release_notes.append((version, notes))
        return self.download_from_notes

    def open_url(self, url: str) -> None:
        self.urls.append(url)

    def choose_job_folder(self, parent: QWidget, start: Path | None) -> Path | None:
        self.job_folder_starts.append(start)
        return self.job_folder

    def show_speakers(
        self,
        parent: QWidget,
        folder: Path,
        job: SavedJob,
        rebuilder: SubtitleRebuildRunner,
        player: ClipPlayer,
        log_path: Path | None,
    ) -> None:
        self.speakers_shown.append((folder, job))


class FakePlayer:
    """Tocador falso: registra os trechos pedidos, sem fazer som."""

    def __init__(self, available: bool = True) -> None:
        self._available = available
        self.played: list[list[Path]] = []
        self.stops = 0

    @property
    def available(self) -> bool:
        return self._available

    def play(self, clips: Sequence[Path]) -> bool:
        self.played.append(list(clips))
        return True

    def stop(self) -> None:
        self.stops += 1


class FakeRebuilder:
    """Refazer falso; `mode` escolhe o desfecho, como no FakePipeline."""

    def __init__(self, mode: str = "ok") -> None:
        self.mode = mode
        self.calls: list[tuple[Path, SpeakerChoices]] = []
        self.warnings: tuple[str, ...] = ()

    def run(
        self,
        output_folder: Path,
        choices: SpeakerChoices,
        on_progress: ProgressCallback,
        cancel: CancelToken,
    ) -> RebuildResult:
        self.calls.append((output_folder, choices))
        on_progress(ProgressEvent(StepName.BUILD_SUBTITLES, 0.5, 0.5, "Montando as legendas…"))
        if self.mode == "fail":
            raise SeparadorError("Não foi possível gravar a legenda.", "detalhe")
        while self.mode == "wait" and not cancel.is_cancelled:
            threading.Event().wait(0.01)
        cancel.raise_if_cancelled()
        return RebuildResult(output_folder / "legenda.srt", None, 4, 0.5, Device.CPU, self.warnings)
