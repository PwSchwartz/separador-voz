"""Lógica da tela, sem widgets: estado → JobConfig, validação e gestão dos trabalhos.

A janela lê os campos num ScreenState, pergunta ao controller o que mostrar e
reage aos sinais dele. Tudo aqui é testável sem abrir janela.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal

from separador.cancellation import CancelToken
from separador.errors import InvalidDataError, InvalidInputError
from separador.gui.worker import BackgroundTask, PipelineWorker
from separador.hardware import choose_device, detect_hardware, natural_translation_problem
from separador.models import (
    Device,
    DeviceDecision,
    Glossary,
    HardwareInfo,
    JobConfig,
    MediaInfo,
    OutputSelection,
    Precision,
    StepName,
    SubtitleRules,
    TranslationQuality,
    UpdateCheck,
    UpdateStatus,
)
from separador.pipeline import Pipeline, PipelineRunner, inspect_media, planned_steps
from separador.updates import check_for_update

logger = logging.getLogger(__name__)

# Etapas mostradas no cartão de progresso. A de baixar modelos só aparece quando o pipeline
# avisa que ela está rodando; a das falas por pessoa, quando a opção está ligada.
DISPLAYED_STEPS: tuple[StepName, ...] = (
    StepName.DOWNLOAD_MODELS,
    StepName.EXTRACT_AUDIO,
    StepName.SEPARATE,
    StepName.TRANSCRIBE,
    StepName.DIARIZE,
    StepName.BUILD_SUBTITLES,
    StepName.TRANSLATE,
    StepName.EXPORT,
)
NO_VIDEO_MESSAGE = "Escolha um vídeo."
NO_OUTPUT_MESSAGE = "Marque ao menos uma saída: voz, fundo ou legenda."
ALL_TRACKS_LABEL = "Todas misturadas"
_DEFAULT_RULES = SubtitleRules()

HardwareDetector = Callable[[], HardwareInfo]
DeviceChooser = Callable[[Device, Precision, HardwareInfo], DeviceDecision]
MediaInspector = Callable[[Path], MediaInfo]
UpdateChecker = Callable[[], UpdateCheck]


@dataclass(frozen=True, slots=True)
class ScreenState:
    """Valores escolhidos na tela."""

    video: Path | None = None
    track: int | None = None  # None = todas as faixas misturadas
    language: str | None = None  # None = detectar automaticamente
    target_language: str | None = None  # None = não traduzir
    translation_quality: TranslationQuality = TranslationQuality.STANDARD
    glossary: Glossary | None = None
    split_speakers: bool = False
    precision: Precision = Precision.BALANCED
    max_chars: int = _DEFAULT_RULES.max_chars_per_line
    max_lines: int = _DEFAULT_RULES.max_lines
    voice: bool = True
    background: bool = True
    subtitles: bool = True
    output_dir: Path | None = None  # None = a pasta do vídeo
    device: Device = Device.AUTO

    @property
    def translation_target(self) -> str | None:
        """Idioma da tradução, se houver legenda para traduzir."""
        return self.target_language if self.subtitles else None

    @property
    def splits_speakers(self) -> bool:
        """Separar as falas por pessoa, se houver legenda."""
        return self.split_speakers and self.subtitles


def validation_problem(state: ScreenState) -> str | None:
    """O que impede de processar, em português, ou None se está tudo certo."""
    if state.video is None:
        return NO_VIDEO_MESSAGE
    if not (state.voice or state.background or state.subtitles):
        return NO_OUTPUT_MESSAGE
    return None


def build_job(state: ScreenState) -> JobConfig:
    """Converte o estado da tela em JobConfig; lança InvalidInputError se for inválido."""
    problem = validation_problem(state)
    if problem is not None or state.video is None:
        raise InvalidInputError(problem or NO_VIDEO_MESSAGE)
    try:
        outputs = OutputSelection(state.voice, state.background, state.subtitles)
        rules = SubtitleRules(max_chars_per_line=state.max_chars, max_lines=state.max_lines)
    except InvalidDataError as error:
        raise InvalidInputError(error.user_message) from error
    return JobConfig(
        input_path=state.video,
        output_dir=state.output_dir or state.video.parent,
        audio_track=state.track,
        source_language=state.language,
        target_language=state.translation_target,
        translation_quality=state.translation_quality,
        precision=state.precision,
        device=state.device,
        outputs=outputs,
        subtitle_rules=rules,
        glossary=state.glossary if state.subtitles else None,
        split_speakers=state.splits_speakers,
    )


def track_options(info: MediaInfo) -> list[tuple[str, int | None]]:
    """Opções da caixa de faixas: cada faixa (com o título, se houver) e "Todas misturadas".

    Com uma faixa só, a única opção é ela, com valor None (não há o que misturar).
    """
    if len(info.audio_tracks) == 1:
        return [(track_label(info.audio_tracks[0].index, info.audio_tracks[0].title), None)]
    options: list[tuple[str, int | None]] = [
        (track_label(track.index, track.title), track.index) for track in info.audio_tracks
    ]
    return [*options, (ALL_TRACKS_LABEL, None)]


def track_label(index: int, title: str | None) -> str:
    return f"Faixa {index}: {title}" if title else f"Faixa {index}"


def steps_to_run(state: ScreenState) -> tuple[StepName, ...]:
    """Etapas que vão rodar com as saídas marcadas (as demais aparecem como ignoradas)."""
    try:
        outputs = OutputSelection(state.voice, state.background, state.subtitles)
    except InvalidDataError:
        return ()
    return planned_steps(
        outputs,
        translate=state.translation_target is not None,
        split_speakers=state.splits_speakers,
    )


class Controller(QObject):
    """Gerencia hardware, leitura do vídeo e o trabalho em andamento.

    O Pipeline é criado no primeiro trabalho e reaproveitado nos seguintes.
    """

    hardware_ready = Signal(object)  # HardwareInfo
    media_ready = Signal(object, object)  # Path, MediaInfo
    media_failed = Signal(object, object)  # Path, SeparadorError
    job_started = Signal(object)  # tuple[StepName, ...] das etapas que vão rodar
    progressed = Signal(object)  # ProgressEvent
    succeeded = Signal(object)  # JobResult
    failed = Signal(object)  # SeparadorError
    cancelled = Signal()
    busy_changed = Signal(bool)
    update_checked = Signal(object, bool)  # UpdateCheck, pedida pelo usuário

    def __init__(
        self,
        pipeline_factory: Callable[[], PipelineRunner] = Pipeline,
        hardware_detector: HardwareDetector = detect_hardware,
        device_chooser: DeviceChooser = choose_device,
        media_inspector: MediaInspector = inspect_media,
        parent: QObject | None = None,
        update_checker: UpdateChecker = check_for_update,
    ) -> None:
        super().__init__(parent)
        self._pipeline_factory = pipeline_factory
        self._pipeline: PipelineRunner | None = None
        self._detect_hardware = hardware_detector
        self._choose_device = device_chooser
        self._inspect_media = media_inspector
        self._check_for_update = update_checker
        self._checking_updates = False
        self._tasks: set[BackgroundTask] = set()
        self._worker: PipelineWorker | None = None
        self._cancel: CancelToken | None = None
        self._video: Path | None = None
        self.hardware: HardwareInfo | None = None

    # --- Hardware ----------------------------------------------------------------------

    def check_hardware(self) -> None:
        """Detecta as GPUs em segundo plano (o import do torch é lento) e emite hardware_ready."""
        self._run_task(self._detect_and_warm_up, self._on_hardware, self._on_hardware_error)

    def _detect_and_warm_up(self) -> HardwareInfo:
        hardware = self._detect_hardware()
        # A primeira escolha testa o PyTorch na GPU (lento, com cache); as próximas são rápidas.
        self._choose_device(Device.AUTO, Precision.BALANCED, hardware)
        return hardware

    def _on_hardware(self, hardware: object) -> None:
        assert isinstance(hardware, HardwareInfo)
        self.hardware = hardware
        self.hardware_ready.emit(hardware)

    def _on_hardware_error(self, error: object) -> None:
        logger.warning("Falha ao detectar o hardware: %s", error)
        self.hardware = HardwareInfo(gpus=(), cpu_count=1)
        self.hardware_ready.emit(self.hardware)

    def device_decision(self, device: Device, precision: Precision) -> DeviceDecision | None:
        """Decisão de dispositivo para os valores da tela, ou None antes da detecção."""
        if self.hardware is None:
            return None
        return self._choose_device(device, precision, self.hardware)

    def natural_translation_problem(self, device: Device) -> str | None:
        """Por que a tradução natural não está disponível, ou None se está (ou se não se sabe)."""
        if self.hardware is None:
            return None
        return natural_translation_problem(device, self.hardware)

    # --- Versão nova -------------------------------------------------------------------

    @property
    def checking_updates(self) -> bool:
        return self._checking_updates

    def check_updates(self, manual: bool) -> None:
        """Consulta a página de versões em segundo plano; uma consulta por vez."""
        if self._checking_updates:
            return
        self._checking_updates = True

        def done(result: object) -> None:
            self._checking_updates = False
            self.update_checked.emit(result, manual)

        def failed(error: object) -> None:  # o verificador não lança; isto é proteção
            logger.warning("Falha ao verificar a versão nova: %s", error)
            done(UpdateCheck(UpdateStatus.FAILED))

        self._run_task(self._check_for_update, done, failed)

    # --- Vídeo -------------------------------------------------------------------------

    def load_video(self, path: Path) -> None:
        """Lê duração e faixas em segundo plano; resultados de vídeos trocados são ignorados."""
        self._video = path

        def done(info: object) -> None:
            if path == self._video:
                self.media_ready.emit(path, info)

        def failed(error: object) -> None:
            if path == self._video:
                self.media_failed.emit(path, error)

        self._run_task(lambda: self._inspect_media(path), done, failed)

    # --- Trabalho ----------------------------------------------------------------------

    @property
    def busy(self) -> bool:
        return self._worker is not None

    def start(self, state: ScreenState) -> None:
        """Começa o trabalho; lança InvalidInputError se o estado for inválido."""
        if self.busy:
            raise InvalidInputError("Já há um vídeo sendo processado.")
        job = build_job(state)
        if self._pipeline is None:
            self._pipeline = self._pipeline_factory()
        self._cancel = CancelToken()
        worker = PipelineWorker(self._pipeline, job, self._cancel)  # sem pai: ver release_thread
        worker.progressed.connect(self.progressed)
        worker.succeeded.connect(self.succeeded)
        worker.failed.connect(self.failed)
        worker.cancelled.connect(self.cancelled)
        worker.finished.connect(self._on_worker_finished)
        self._worker = worker
        logger.info("Processando %s", job.input_path)
        self.job_started.emit(steps_to_run(state))
        self.busy_changed.emit(True)
        worker.start()

    def cancel(self) -> None:
        """Pede o cancelamento; o sinal `cancelled` chega depois da limpeza."""
        if self._cancel is not None:
            self._cancel.cancel()

    def _on_worker_finished(self) -> None:
        if self._worker is not None:
            release_thread(self._worker)
        self._worker = None
        self._cancel = None
        self.busy_changed.emit(False)

    def shutdown(self) -> None:
        """Espera as threads terminarem (antes de fechar a janela)."""
        if self._worker is not None:
            self._worker.wait()
        for task in list(self._tasks):
            task.wait()

    # --- Tarefas -----------------------------------------------------------------------

    def _run_task(
        self,
        action: Callable[[], object],
        on_success: Callable[[object], None],
        on_failure: Callable[[object], None],
    ) -> None:
        task = BackgroundTask(action)  # sem pai: ver release_thread
        task.succeeded.connect(on_success)
        task.failed.connect(on_failure)
        task.finished.connect(lambda: self._forget(task))
        self._tasks.add(task)
        task.start()

    def _forget(self, task: BackgroundTask) -> None:
        self._tasks.discard(task)
        release_thread(task)


def release_thread(thread: QThread) -> None:
    """Apaga a thread depois que ela termina de fato.

    O sinal `finished` sai de dentro da thread, um instante antes de ela acabar;
    apagar uma QThread ainda em execução derruba o programa, então espera antes
    (o wait volta quase na hora).

    As threads não têm o controller como pai: os closures ligados aos sinais delas
    guardam o controller, e apagar a thread pode liberar o controller, que então
    apagaria de novo a thread que já está sendo destruída.
    """
    thread.wait()
    thread.deleteLater()
