"""Orquestra as etapas: vídeo → separação de voz/fundo → transcrição → legenda → tradução.

Fluxo de um trabalho (Pipeline.run):
1. validação, antes de qualquer trabalho pesado;
2. só se faltar algum modelo de IA no disco: download dele, antes de criar qualquer pasta;
3. pasta de saída `<output_dir>/<nome do vídeo>/` e pasta de trabalho oculta dentro dela;
4. escolha do dispositivo (uma vez), avisada no progresso;
5. extrair → separar → (se a legenda foi marcada) transcrever → (com glossário) corrigir os
   nomes → (se pedido) descobrir quem diz cada fala → montar → (se pedido) traduzir → exportar
   → (com legenda) guardar o trabalho, para refazer as legendas depois sem o áudio;
6. limpeza da pasta de trabalho no fim, no erro e no cancelamento.
"""

import logging
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol, TypeAlias, TypeVar

from separador import config, workspace
from separador.cancellation import CancelToken
from separador.engines.base import Diarizer, ModelStore, Separator, Transcriber, Translator
from separador.engines.defaults import create_model_store, register_default_engines
from separador.engines.registry import (
    EngineRegistry,
    diarizers,
    separators,
    transcribers,
    translators,
)
from separador.errors import (
    DiarizationError,
    InvalidInputError,
    ProcessingCancelled,
    SeparadorError,
    TranslationError,
)
from separador.formatting import MB_PER_GB, format_corrections
from separador.glossaries.translation import translator_terms
from separador.hardware import (
    choose_device,
    choose_translation_device,
    detect_hardware,
    natural_translation_problem,
)
from separador.media.ffmpeg import probe_media
from separador.model_manager import missing_models, required_engines
from separador.models import (
    AiModel,
    Cue,
    Device,
    DeviceDecision,
    DownloadCallback,
    DownloadProgress,
    ExportedFiles,
    FractionCallback,
    Glossary,
    GlossaryTerm,
    JobConfig,
    JobResult,
    MediaInfo,
    OutputSelection,
    Precision,
    ProgressCallback,
    ProgressEvent,
    SavedJob,
    SeparationResult,
    StepName,
    SubtitleRules,
    Transcript,
    TranslatedSubtitles,
    TranslationQuality,
)
from separador.steps.build_subtitles import run_build_subtitles
from separador.steps.correct_names import run_correct_names
from separador.steps.diarize import run_diarization
from separador.steps.download_models import download_message, run_download_models
from separador.steps.export import run_export
from separador.steps.extract_audio import run_extract_audio, validate_input
from separador.steps.save_job import run_save_job
from separador.steps.separate import run_separation
from separador.steps.transcribe import run_transcription
from separador.steps.translate import run_translation

logger = logging.getLogger(__name__)

# Marca registros de log cujo conteúdo também chega a quem chamou o pipeline (o erro
# lançado ou JobResult.warnings): uma interface que já mostra isso pode filtrá-los.
REPORTED_TO_CALLER = "reported_to_caller"
_REPORTED = {REPORTED_TO_CALLER: True}

T = TypeVar("T")
Engine: TypeAlias = Separator | Transcriber | Translator
"""Motores que podem usar a GPU."""

STEP_MESSAGES: dict[StepName, str] = {
    StepName.DOWNLOAD_MODELS: "Baixando os modelos de IA…",
    StepName.EXTRACT_AUDIO: "Extraindo o áudio…",
    StepName.SEPARATE: "Separando a voz…",
    StepName.TRANSCRIBE: "Transcrevendo…",
    StepName.DIARIZE: "Separando as falas por pessoa…",
    StepName.BUILD_SUBTITLES: "Montando as legendas…",
    StepName.TRANSLATE: "Traduzindo a legenda…",
    StepName.EXPORT: "Gravando os arquivos…",
}
STEP_LABELS: dict[StepName, str] = {
    StepName.SEPARATE: "Separação da voz",
    StepName.TRANSCRIBE: "Transcrição",
    StepName.TRANSLATE: "Tradução",
}
RETRY_ON_CPU_MESSAGE = "Refazendo na CPU…"
DONE_MESSAGE = "Concluído."
UNEXPECTED_ERROR_MESSAGE = "Ocorreu um erro inesperado. Veja o arquivo de log."
UNKNOWN_TARGET_MESSAGE = "Idioma de tradução não disponível: {language}. Use um destes: {options}."
TRANSLATION_WITHOUT_SUBTITLES_MESSAGE = "Para traduzir, marque também a legenda."
SPEAKERS_WITHOUT_SUBTITLES_MESSAGE = "Para separar as falas por pessoa, marque também a legenda."
SPEAKERS_FAILED_WARNING = "{error} A legenda foi gravada sem separar as falas por pessoa."
SAME_LANGUAGE_WARNING = "A legenda já está em {language}; a tradução foi pulada."
UNTRANSLATED_WARNING = "Não foi possível traduzir {count} frase(s), que ficaram no idioma original."
TRANSLATION_FAILED_WARNING = (
    "A legenda não foi traduzida: {error} Os outros arquivos foram gravados; para tentar só a "
    "tradução, use “Traduzir legenda existente…” ou o comando: separador traduzir."
)
NATURAL_UNAVAILABLE_WARNING = "Tradução natural indisponível; foi usada a padrão. {reason}"
SAVE_JOB_FAILED_WARNING = (
    "{error} Os arquivos foram gravados, mas para mudar as pessoas da legenda será preciso "
    "processar o vídeo de novo."
)

# --- Funções de etapa (injetáveis nos testes) ------------------------------------------

DownloadStep = Callable[[ModelStore, Sequence[AiModel], DownloadCallback, CancelToken], None]
DeviceChooser = Callable[[Device, Precision], DeviceDecision]
ExtractStep = Callable[[Path, Path, int | None, FractionCallback, CancelToken], Path]
SeparateStep = Callable[
    [Separator, Path, Path, Device, FractionCallback, CancelToken], SeparationResult
]
TranscribeStep = Callable[
    [
        Transcriber,
        Path,
        str | None,
        Precision,
        Device,
        FractionCallback,
        CancelToken,
        Sequence[str],
    ],
    Transcript,
]
CorrectNamesStep = Callable[[Transcript, Glossary], Transcript]
DiarizeStep = Callable[[Diarizer, Path, Transcript, FractionCallback, CancelToken], Transcript]
BuildStep = Callable[[Transcript, SubtitleRules], list[Cue]]
TranslationDeviceChooser = Callable[[Device, TranslationQuality], DeviceDecision]
NaturalTranslationCheck = Callable[[Device], str | None]
TranslateStep = Callable[
    [
        Translator,
        Sequence[Cue],
        str | None,
        str,
        TranslationQuality,
        Device,
        SubtitleRules,
        FractionCallback,
        CancelToken,
        Sequence[GlossaryTerm],
    ],
    TranslatedSubtitles,
]
ExportStep = Callable[
    [
        SeparationResult,
        Sequence[Cue] | None,
        Path,
        OutputSelection,
        Sequence[Cue] | None,
        str | None,
    ],
    ExportedFiles,
]
SaveJobStep = Callable[[Path, SavedJob, Path], Path]


def detect_and_choose_device(requested: Device, precision: Precision) -> DeviceDecision:
    """Detecta o hardware (com cache) e escolhe o dispositivo."""
    return choose_device(requested, precision, detect_hardware())


def detect_and_choose_translation_device(
    requested: Device, quality: TranslationQuality
) -> DeviceDecision:
    """Detecta o hardware (com cache) e escolhe o dispositivo da tradução."""
    return choose_translation_device(requested, quality, detect_hardware())


def detect_natural_translation_problem(requested: Device) -> str | None:
    """Detecta o hardware (com cache) e diz por que não há "tradução natural", se não há."""
    return natural_translation_problem(requested, detect_hardware())


@dataclass(frozen=True, slots=True)
class StepFunctions:
    """Funções que executam cada etapa; os testes trocam por versões falsas."""

    choose_device: DeviceChooser = detect_and_choose_device
    choose_translation_device: TranslationDeviceChooser = detect_and_choose_translation_device
    natural_translation_problem: NaturalTranslationCheck = detect_natural_translation_problem
    download_models: DownloadStep = run_download_models
    extract_audio: ExtractStep = run_extract_audio
    separate: SeparateStep = run_separation
    transcribe: TranscribeStep = run_transcription
    correct_names: CorrectNamesStep = run_correct_names
    diarize: DiarizeStep = run_diarization
    build_subtitles: BuildStep = run_build_subtitles
    translate: TranslateStep = run_translation
    export: ExportStep = run_export
    save_job: SaveJobStep = run_save_job


# --- Progresso -------------------------------------------------------------------------


def planned_steps(
    outputs: OutputSelection,
    download: bool = False,
    translate: bool = False,
    split_speakers: bool = False,
) -> tuple[StepName, ...]:
    """Etapas que vão rodar. A separação roda sempre: a transcrição usa a voz isolada.

    `download` diz se falta algum modelo no disco; `translate`, se a legenda será traduzida; e
    `split_speakers`, se as falas dela serão separadas por pessoa.
    """
    steps = [StepName.DOWNLOAD_MODELS] if download else []
    steps += [StepName.EXTRACT_AUDIO, StepName.SEPARATE]
    if outputs.subtitles:
        steps += [StepName.TRANSCRIBE]
        steps += [StepName.DIARIZE] if split_speakers else []
        steps += [StepName.BUILD_SUBTITLES]
        steps += [StepName.TRANSLATE] if translate else []
    return (*steps, StepName.EXPORT)


def step_weights(steps: Sequence[StepName], download_mb: int = 0) -> dict[StepName, float]:
    """Pesos normalizados para somar 1 entre as etapas que vão rodar.

    Vêm de STEP_WEIGHTS, menos o do download, proporcional ao tamanho a baixar.
    """
    weights = config.STEP_WEIGHTS | {
        StepName.DOWNLOAD_MODELS: config.DOWNLOAD_WEIGHT_PER_GB * download_mb / MB_PER_GB
    }
    total = sum(weights[step] for step in steps)
    return {step: weights[step] / total for step in steps}


class ProgressTracker:
    """Converte o progresso de cada etapa no progresso geral, que nunca diminui."""

    def __init__(
        self, steps: Sequence[StepName], on_progress: ProgressCallback, download_mb: int = 0
    ) -> None:
        self._weights = step_weights(steps, download_mb)
        self._offsets: dict[StepName, float] = {}
        offset = 0.0
        for step in steps:
            self._offsets[step] = offset
            offset += self._weights[step]
        self._on_progress = on_progress
        self._overall = 0.0

    def report(self, step: StepName, fraction: float, message: str) -> None:
        """Emite um evento; `fraction` fora de 0 a 1 é ajustado."""
        fraction = min(max(fraction, 0.0), 1.0)
        overall = min(self._offsets[step] + self._weights[step] * fraction, 1.0)
        # Na volta para a CPU a etapa recomeça do zero; o geral fica parado até passar dali.
        self._overall = max(self._overall, overall)
        self._on_progress(ProgressEvent(step, fraction, self._overall, message))

    def finish(self, step: StepName, message: str) -> None:
        """Último evento do trabalho, com o progresso geral em exatamente 1."""
        self._overall = 1.0
        self._on_progress(ProgressEvent(step, 1.0, 1.0, message))

    def callback(
        self, step: StepName, fell_back: Callable[[], bool] | None = None
    ) -> FractionCallback:
        """Callback de fração para a etapa; avisa "Refazendo na CPU…" após um fallback."""
        message = STEP_MESSAGES[step]

        def on_fraction(fraction: float) -> None:
            retrying = fell_back is not None and fell_back()
            self.report(
                step, fraction, f"{message} {RETRY_ON_CPU_MESSAGE}" if retrying else message
            )

        return on_fraction


# --- Motores ---------------------------------------------------------------------------


class _Engines:
    """Cria cada motor só quando ele é usado e mantém a instância entre trabalhos."""

    def __init__(
        self, separator_name: str, transcriber_name: str, translator_name: str, diarizer_name: str
    ) -> None:
        _require(separators, separator_name, "separação")
        _require(transcribers, transcriber_name, "transcrição")
        _require(translators, translator_name, "tradução")
        _require(diarizers, diarizer_name, "falas por pessoa")
        self._separator_name = separator_name
        self._transcriber_name = transcriber_name
        self._translator_name = translator_name
        self._diarizer_name = diarizer_name
        self._separator: Separator | None = None
        self._transcriber: Transcriber | None = None
        self._translator: Translator | None = None
        self._diarizer: Diarizer | None = None

    def separator(self) -> Separator:
        if self._separator is None:
            self._separator = separators.create(self._separator_name)
        return self._separator

    def transcriber(self) -> Transcriber:
        if self._transcriber is None:
            self._transcriber = transcribers.create(self._transcriber_name)
        return self._transcriber

    def translator(self) -> Translator:
        if self._translator is None:
            self._translator = translators.create(self._translator_name)
        return self._translator

    def diarizer(self) -> Diarizer:
        if self._diarizer is None:
            self._diarizer = diarizers.create(self._diarizer_name)
        return self._diarizer


def _require(registry: EngineRegistry[T], name: str, kind: str) -> None:
    if name not in registry.names():
        available = ", ".join(registry.names()) or "nenhum"
        raise SeparadorError(f"Motor de {kind} '{name}' não encontrado. Disponíveis: {available}.")


# --- Pipeline --------------------------------------------------------------------------


class PipelineRunner(Protocol):
    """O que as interfaces usam do Pipeline (os testes injetam versões falsas)."""

    def run(
        self, job: JobConfig, on_progress: ProgressCallback, cancel: CancelToken
    ) -> JobResult: ...


class Pipeline:
    """Executa trabalhos completos; pode processar vários vídeos seguidos.

    Os motores são escolhidos pelo nome no registro e criados no primeiro uso; as
    instâncias ficam guardadas entre trabalhos. Com RELEASE_MODELS_BETWEEN_STEPS,
    cada modelo é liberado da memória ao fim da sua etapa.
    """

    def __init__(
        self,
        separator: str = config.DEFAULT_SEPARATOR,
        transcriber: str = config.DEFAULT_TRANSCRIBER,
        steps: StepFunctions | None = None,
        store: ModelStore | None = None,
        translator: str = config.DEFAULT_TRANSLATOR,
        diarizer: str = config.DEFAULT_DIARIZER,
    ) -> None:
        register_default_engines()
        self._engines = _Engines(separator, transcriber, translator, diarizer)
        self._engine_names = (separator, transcriber)
        self._translator_name = translator
        self._diarizer_name = diarizer
        self._store = store or create_model_store()
        self._steps = steps or StepFunctions()

    def run(self, job: JobConfig, on_progress: ProgressCallback, cancel: CancelToken) -> JobResult:
        """Executa o trabalho e devolve os arquivos gerados.

        Erros do projeto passam adiante (ProcessingCancelled inclusive, depois da
        limpeza); qualquer outra exceção vira um SeparadorError genérico, com o
        traceback no log.
        """
        started = time.perf_counter()
        with logged_errors("Processamento", job.input_path.name):
            return self._run(job, on_progress, cancel, started)

    def _run(
        self, job: JobConfig, on_progress: ProgressCallback, cancel: CancelToken, started: float
    ) -> JobResult:
        validate_job(job)
        job, warnings = self._checked_translation(job)
        missing = self._missing_models(job)
        run = _JobRun(self._steps, self._engines, job, on_progress, cancel, missing, warnings)
        run.download_models(self._store)
        output_folder = workspace.output_folder_for(job.output_dir, job.input_path)
        created = workspace.prepare_output_folder(output_folder)
        work_dir = workspace.create_work_dir(output_folder)
        succeeded = False
        try:
            result = run.execute(output_folder, work_dir, started)
            succeeded = True
            return result
        finally:
            workspace.cleanup_work_dir(work_dir, keep=job.keep_work_files)
            if created and not succeeded:
                workspace.remove_if_empty(output_folder)

    def _checked_translation(self, job: JobConfig) -> tuple[JobConfig, list[str]]:
        """O trabalho com a tradução possível, e os avisos do que mudou.

        Vem antes do download: não adianta baixar um modelo que não será usado.
        """
        target = job.target_language
        if target is None:
            return job, []
        if target == job.source_language:
            return replace(job, target_language=None), [same_language_warning(target)]
        quality, warnings = checked_quality(job.translation_quality, job.device, self._steps)
        return replace(job, translation_quality=quality), warnings

    def _missing_models(self, job: JobConfig) -> tuple[AiModel, ...]:
        """Modelos que o trabalho vai usar e ainda não estão no disco."""
        translating = job.target_language is not None
        engines = required_engines(
            *self._engine_names,
            subtitles=job.outputs.subtitles,
            translator=self._translator_name if translating else None,
            diarizer=self._diarizer_name if job.split_speakers else None,
        )
        quality = job.translation_quality if translating else None
        return missing_models(self._store.status(), engines, job.precision, quality)


@contextmanager
def logged_errors(action: str, name: str) -> Iterator[None]:
    """Registra no log como o trabalho falhou; exceção de fora do projeto vira SeparadorError."""
    try:
        yield
    except ProcessingCancelled:
        logger.info("%s de %s: cancelado.", action, name)
        raise
    except SeparadorError as error:
        logger.error("%s de %s falhou: %s", action, name, error, extra=_REPORTED)
        raise
    except Exception as exc:
        logger.exception("Erro inesperado: %s de %s.", action, name)
        raise SeparadorError(UNEXPECTED_ERROR_MESSAGE, f"{type(exc).__name__}: {exc}") from exc


def inspect_media(path: Path) -> MediaInfo:
    """Valida o arquivo e lê a duração e as faixas de áudio (sem processar nada)."""
    validate_input(path)
    return probe_media(path)


def validate_job(job: JobConfig) -> None:
    """Validações rápidas, antes de qualquer trabalho pesado."""
    validate_input(job.input_path)
    if job.target_language is not None:
        validate_target_language(job.target_language)
        if not job.outputs.subtitles:
            raise InvalidInputError(TRANSLATION_WITHOUT_SUBTITLES_MESSAGE)
    if job.split_speakers and not job.outputs.subtitles:
        raise InvalidInputError(SPEAKERS_WITHOUT_SUBTITLES_MESSAGE)


def validate_target_language(language: str) -> None:
    """Lança InvalidInputError se não dá para traduzir para este idioma."""
    if language not in config.SPOKEN_LANGUAGES:
        options = ", ".join(config.SPOKEN_LANGUAGES)
        raise InvalidInputError(UNKNOWN_TARGET_MESSAGE.format(language=language, options=options))


def checked_quality(
    quality: TranslationQuality, device: Device, steps: StepFunctions
) -> tuple[TranslationQuality, list[str]]:
    """A qualidade pedida ou, se a "natural" não cabe na GPU, a padrão, com um aviso."""
    if quality is TranslationQuality.NATURAL:
        problem = steps.natural_translation_problem(device)
        if problem is not None:
            warning = NATURAL_UNAVAILABLE_WARNING.format(reason=problem)
            return TranslationQuality.STANDARD, [warning]
    return quality, []


def same_language_warning(language: str) -> str:
    """Aviso de que a fala já está no idioma pedido para a tradução."""
    name = config.SPOKEN_LANGUAGES[language].lower()
    return SAME_LANGUAGE_WARNING.format(language=name)


class _JobRun:
    """Estado de um único trabalho: progresso, tempos, avisos e dispositivos usados."""

    def __init__(
        self,
        steps: StepFunctions,
        engines: _Engines,
        job: JobConfig,
        on_progress: ProgressCallback,
        cancel: CancelToken,
        missing: Sequence[AiModel] = (),
        warnings: Sequence[str] = (),
    ) -> None:
        self._steps = steps
        self._engines = engines
        self._job = job
        self._cancel = cancel
        self._missing = tuple(missing)
        self._tracker = ProgressTracker(
            planned_steps(
                job.outputs,
                download=bool(missing),
                translate=job.target_language is not None,
                split_speakers=job.split_speakers,
            ),
            on_progress,
            sum(model.size_mb for model in missing),
        )
        self._seconds: dict[StepName, float] = {}
        self._warnings: list[str] = list(warnings)
        self._devices: list[Device] = []
        self._names_corrected: int | None = None

    def download_models(self, store: ModelStore) -> None:
        """Baixa os modelos que faltam; sem nenhum, a etapa nem aparece."""
        if not self._missing:
            return
        step = StepName.DOWNLOAD_MODELS

        def report(progress: DownloadProgress) -> None:
            self._tracker.report(step, progress.fraction, download_message(progress))

        self._timed(
            step,
            lambda _: self._steps.download_models(store, self._missing, report, self._cancel),
        )

    def execute(self, output_folder: Path, work_dir: Path, started: float) -> JobResult:
        job, cancel = self._job, self._cancel
        device = self._choose_device()
        audio = self._timed(
            StepName.EXTRACT_AUDIO,
            lambda progress: self._steps.extract_audio(
                job.input_path, work_dir, job.audio_track, progress, cancel
            ),
        )
        separation = self._separate(audio, work_dir, device)
        transcript: Transcript | None = None
        cues: list[Cue] | None = None
        translated: Sequence[Cue] | None = None
        if job.outputs.subtitles:
            transcript = self._transcribe(separation.voice_path, device)
            if job.split_speakers:
                transcript = self._with_speakers(transcript, separation.voice_path)
            spoken = transcript
            cues = self._timed(
                StepName.BUILD_SUBTITLES,
                lambda _: self._steps.build_subtitles(spoken, job.subtitle_rules),
            )
            if job.target_language is not None:
                translated = self._translate(cues, transcript.language, job.target_language)
        files = self._timed(
            StepName.EXPORT,
            lambda _: self._steps.export(
                separation, cues, output_folder, job.outputs, translated, job.target_language
            ),
        )
        saved = None
        if transcript is not None:
            voice = files.voice_path or separation.voice_path
            saved = self._save_job(output_folder, transcript, voice)
        self._tracker.finish(StepName.EXPORT, DONE_MESSAGE)
        result = JobResult(
            voice_path=files.voice_path,
            background_path=files.background_path,
            subtitle_path=files.subtitle_path,
            translated_subtitle_path=files.translated_subtitle_path,
            detected_language=transcript.language if transcript is not None else None,
            elapsed_seconds=time.perf_counter() - started,
            output_folder=output_folder,
            device_used=self._device_used(device),
            warnings=tuple(self._warnings),
            step_seconds=dict(self._seconds),
            names_corrected=self._names_corrected,
            cues=tuple(cues or ()),
            translated_cues=tuple(translated or ()),
            saved_job_path=saved,
        )
        log_summary(result)
        return result

    def _save_job(self, output_folder: Path, transcript: Transcript, voice: Path) -> Path | None:
        """Guarda o trabalho; se não der, os arquivos já gravados valem, com um aviso."""
        job = self._job
        target = job.target_language
        saved = SavedJob(
            video_name=job.input_path.name,
            transcript=transcript,
            rules=job.subtitle_rules,
            # Fala que já está no idioma pedido não tem tradução a refazer.
            target_language=None if target == transcript.language else target,
            translation_quality=job.translation_quality,
            device=job.device,
            glossary=job.glossary,
        )
        try:
            return self._steps.save_job(output_folder, saved, voice)
        except SeparadorError as error:
            message = error.user_message
        except Exception as exc:  # soundfile: RuntimeError e outros, ao ler a voz
            logger.exception("Erro ao guardar o trabalho.")
            message = f"Não foi possível guardar o trabalho em “{output_folder}”: {exc}"
        logger.error("Trabalho não guardado: %s", message, extra=_REPORTED)
        self._warnings.append(SAVE_JOB_FAILED_WARNING.format(error=message))
        return None

    def _choose_device(self) -> Device:
        decision = self._steps.choose_device(self._job.device, self._job.precision)
        logger.info("Dispositivo escolhido: %s. %s", decision.device, decision.reason)
        self._tracker.report(StepName.EXTRACT_AUDIO, 0.0, decision.reason)
        return decision.device

    def _separate(self, audio: Path, work_dir: Path, device: Device) -> SeparationResult:
        engine = self._engines.separator()
        try:
            result = self._timed(
                StepName.SEPARATE,
                lambda progress: self._steps.separate(
                    engine, audio, work_dir, device, progress, self._cancel
                ),
                fell_back=lambda: engine.last_fallback_reason is not None,
            )
        finally:
            _release_if_configured(engine)
        self._collect(StepName.SEPARATE, engine, device)
        return result

    def _transcribe(self, voice: Path, device: Device) -> Transcript:
        engine = self._engines.transcriber()
        job = self._job
        try:
            transcript = self._timed(
                StepName.TRANSCRIBE,
                lambda progress: self._steps.transcribe(
                    engine,
                    voice,
                    job.source_language,
                    job.precision,
                    device,
                    progress,
                    self._cancel,
                    job.glossary.terms if job.glossary is not None else (),
                ),
                fell_back=lambda: engine.last_fallback_reason is not None,
            )
        finally:
            _release_if_configured(engine)
        self._collect(StepName.TRANSCRIBE, engine, device)
        return self._with_correct_names(transcript)

    def _with_correct_names(self, transcript: Transcript) -> Transcript:
        """A transcrição corrigida pelo glossário (é rápido: não aparece no progresso)."""
        if self._job.glossary is None:
            return transcript
        result = self._steps.correct_names(transcript, self._job.glossary)
        self._names_corrected = len(result.corrections)
        return result

    def _with_speakers(self, transcript: Transcript, voice: Path) -> Transcript:
        """A transcrição com quem diz cada palavra; se não der, a mesma, com um aviso.

        Vem depois dos nomes, que podem juntar ou dividir palavras. Este motor usa sempre a
        CPU, por isso não conta no dispositivo mostrado no resultado.
        """
        engine = self._engines.diarizer()
        try:
            return self._timed(
                StepName.DIARIZE,
                lambda progress: self._steps.diarize(
                    engine, voice, transcript, progress, self._cancel
                ),
            )
        except DiarizationError as error:
            logger.error("Falha ao separar as falas: %s", error, extra=_REPORTED)
            self._warnings.append(SPEAKERS_FAILED_WARNING.format(error=error.user_message))
            return transcript
        finally:
            _release_if_configured(engine)

    def _translate(self, cues: Sequence[Cue], source: str, target: str) -> Sequence[Cue] | None:
        """Legenda traduzida, ou None se a fala já está no idioma pedido ou a tradução falhou.

        É a última etapa demorada: uma falha nela não joga fora o resto do trabalho.
        """
        if source == target:
            self._warnings.append(same_language_warning(target))
            return None
        engine = self._engines.translator()
        job = self._job
        device = self._steps.choose_translation_device(job.device, job.translation_quality)
        logger.info("Dispositivo da tradução: %s. %s", device.device, device.reason)
        try:
            result = self._timed(
                StepName.TRANSLATE,
                lambda progress: self._steps.translate(
                    engine,
                    cues,
                    source,
                    target,
                    job.translation_quality,
                    device.device,
                    job.subtitle_rules,
                    progress,
                    self._cancel,
                    translator_terms(job.glossary),
                ),
                fell_back=lambda: engine.last_fallback_reason is not None,
            )
        except TranslationError as error:
            logger.error("Falha na tradução: %s", error, extra=_REPORTED)
            self._warnings.append(TRANSLATION_FAILED_WARNING.format(error=error.user_message))
            return None
        finally:
            _release_if_configured(engine)
        self._collect(StepName.TRANSLATE, engine, device.device)
        if result.untranslated:
            self._warnings.append(UNTRANSLATED_WARNING.format(count=result.untranslated))
        return result.cues

    def _timed(
        self,
        step: StepName,
        action: Callable[[FractionCallback], T],
        fell_back: Callable[[], bool] | None = None,
    ) -> T:
        """Executa a etapa com eventos de início e fim e mede o tempo dela."""
        self._cancel.raise_if_cancelled()
        self._tracker.report(step, 0.0, STEP_MESSAGES[step])
        began = time.perf_counter()
        value = action(self._tracker.callback(step, fell_back))
        self._seconds[step] = time.perf_counter() - began
        self._tracker.report(step, 1.0, STEP_MESSAGES[step])
        return value

    def _collect(self, step: StepName, engine: Engine, device: Device) -> None:
        """Guarda o dispositivo efetivamente usado e o aviso de fallback do motor."""
        self._devices.append(engine.last_device or device)
        if engine.last_fallback_reason:
            self._warnings.append(f"{STEP_LABELS[step]}: {engine.last_fallback_reason}")

    def _device_used(self, chosen: Device) -> Device:
        """CUDA só se a escolha foi a GPU e nenhum motor terminou na CPU."""
        if chosen is Device.CPU or Device.CPU in self._devices:
            return Device.CPU
        return Device.CUDA


def _release_if_configured(engine: Engine | Diarizer) -> None:
    if config.RELEASE_MODELS_BETWEEN_STEPS:
        engine.release()


def log_summary(result: JobResult) -> None:
    """Resumo final do trabalho no log."""
    names = ", ".join(path.name for path in result.files)
    timings = "; ".join(f"{step}: {seconds:.1f} s" for step, seconds in result.step_seconds.items())
    logger.info(
        "Trabalho concluído em %.1f s. Pasta: %s. Arquivos: %s. Dispositivo: %s. "
        "Tempo por etapa: %s.",
        result.elapsed_seconds,
        result.output_folder,
        names,
        result.device_used,
        timings,
    )
    if result.names_corrected is not None:
        logger.info("Nomes: %s.", format_corrections(result.names_corrected))
    if result.speakers:
        logger.info("Pessoas na legenda: %d.", len(result.speakers))
    for warning in result.warnings:
        logger.warning("Aviso do trabalho: %s", warning, extra=_REPORTED)
