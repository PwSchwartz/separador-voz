"""Tradução de um arquivo .srt que já existe, fora do processamento de um vídeo.

Serve para legendas corrigidas à mão. Fica no nível do pipeline, com o qual divide a etapa
de tradução, o download do modelo que faltar, o progresso e os avisos.
"""

import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from separador import config
from separador.cancellation import CancelToken
from separador.engines.base import ModelStore, Translator
from separador.engines.defaults import create_model_store, register_default_engines
from separador.engines.registry import translators
from separador.errors import InvalidInputError
from separador.glossaries.translation import translator_terms
from separador.model_manager import missing_models
from separador.models import (
    AiModel,
    Cue,
    Device,
    DeviceDecision,
    DownloadProgress,
    ProgressCallback,
    StepName,
    SubtitleTranslationJob,
    SubtitleTranslationResult,
    TranslatedSubtitles,
    TranslationQuality,
)
from separador.pipeline import (
    DONE_MESSAGE,
    STEP_LABELS,
    STEP_MESSAGES,
    UNTRANSLATED_WARNING,
    ProgressTracker,
    StepFunctions,
    checked_quality,
    logged_errors,
    same_language_warning,
    validate_target_language,
)
from separador.steps.download_models import download_message
from separador.subtitles.language import guess_language
from separador.subtitles.sentences import plain_lines
from separador.subtitles.srt import read_srt, write_srt

logger = logging.getLogger(__name__)

FORCE_LANGUAGE_HINT = "Se não for esse o idioma dela, informe o idioma da legenda e tente de novo."


class SubtitleTranslationRunner(Protocol):
    """O que as interfaces usam do SubtitleTranslator (os testes injetam versões falsas)."""

    def run(
        self, job: SubtitleTranslationJob, on_progress: ProgressCallback, cancel: CancelToken
    ) -> SubtitleTranslationResult: ...


class SubtitleTranslator:
    """Traduz arquivos .srt; grava `<nome>.<idioma>.srt` ao lado do original."""

    def __init__(
        self,
        translator: str = config.DEFAULT_TRANSLATOR,
        steps: StepFunctions | None = None,
        store: ModelStore | None = None,
    ) -> None:
        register_default_engines()
        self._translator_name = translator
        self._steps = steps or StepFunctions()
        self._store = store or create_model_store()

    def run(
        self, job: SubtitleTranslationJob, on_progress: ProgressCallback, cancel: CancelToken
    ) -> SubtitleTranslationResult:
        """Traduz o arquivo; os erros são os mesmos de Pipeline.run."""
        with logged_errors("Tradução", job.input_path.name):
            return self._run(job, on_progress, cancel, time.perf_counter())

    def _run(
        self,
        job: SubtitleTranslationJob,
        on_progress: ProgressCallback,
        cancel: CancelToken,
        started: float,
    ) -> SubtitleTranslationResult:
        validate_translation_job(job)
        cues = read_srt(job.input_path)
        source = job.source_language or guess_language(_plain_text(cues))
        if source == job.target_language:
            return _skipped(job, source, started)
        quality, warnings = checked_quality(job.quality, job.device, self._steps)
        missing = self._missing_models(quality)
        tracker = _tracker(missing, on_progress)
        self._download(missing, tracker, cancel)
        decision = self._steps.choose_translation_device(job.device, quality)
        logger.info("Dispositivo da tradução: %s. %s", decision.device, decision.reason)
        engine = translators.create(self._translator_name)
        result = self._translate(job, cues, source, quality, decision, engine, tracker, cancel)
        output = job.input_path.with_name(
            config.translated_subtitles_filename(job.target_language, job.input_path.name)
        )
        write_srt(result.cues, output)
        tracker.finish(StepName.TRANSLATE, DONE_MESSAGE)
        if engine.last_fallback_reason:
            warnings.append(f"{STEP_LABELS[StepName.TRANSLATE]}: {engine.last_fallback_reason}")
        if result.untranslated:
            warnings.append(UNTRANSLATED_WARNING.format(count=result.untranslated))
        return SubtitleTranslationResult(
            output_path=output,
            source_language=source,
            cue_count=len(result.cues),
            elapsed_seconds=time.perf_counter() - started,
            device_used=engine.last_device or decision.device,
            warnings=tuple(warnings),
        )

    def _missing_models(self, quality: TranslationQuality) -> tuple[AiModel, ...]:
        engines = (self._translator_name,)
        return missing_models(self._store.status(), engines, None, quality)

    def _download(
        self, missing: Sequence[AiModel], tracker: ProgressTracker, cancel: CancelToken
    ) -> None:
        if not missing:
            return

        def report(progress: DownloadProgress) -> None:
            tracker.report(StepName.DOWNLOAD_MODELS, progress.fraction, download_message(progress))

        message = STEP_MESSAGES[StepName.DOWNLOAD_MODELS]
        tracker.report(StepName.DOWNLOAD_MODELS, 0.0, message)
        self._steps.download_models(self._store, missing, report, cancel)

    def _translate(
        self,
        job: SubtitleTranslationJob,
        cues: Sequence[Cue],
        source: str | None,
        quality: TranslationQuality,
        decision: DeviceDecision,
        engine: Translator,
        tracker: ProgressTracker,
        cancel: CancelToken,
    ) -> TranslatedSubtitles:
        cancel.raise_if_cancelled()
        step = StepName.TRANSLATE
        tracker.report(step, 0.0, STEP_MESSAGES[step])
        try:
            return self._steps.translate(
                engine,
                cues,
                source,
                job.target_language,
                quality,
                decision.device,
                job.subtitle_rules,
                tracker.callback(step, lambda: engine.last_fallback_reason is not None),
                cancel,
                translator_terms(job.glossary, variants=True),
            )
        finally:
            engine.release()


def validate_translation_job(job: SubtitleTranslationJob) -> None:
    """Validações rápidas, antes de abrir o modelo."""
    validate_target_language(job.target_language)
    if not job.input_path.is_file():
        raise InvalidInputError(f"O arquivo de legenda “{job.input_path}” não foi encontrado.")
    if job.input_path.suffix.lower() != Path(config.OUTPUT_SUBTITLES).suffix:
        raise InvalidInputError(f"“{job.input_path.name}” não é uma legenda .srt.")


def _plain_text(cues: Sequence[Cue]) -> str:
    return "\n".join(line for cue in cues for line in plain_lines(cue))


def _tracker(missing: Sequence[AiModel], on_progress: ProgressCallback) -> ProgressTracker:
    steps = [StepName.DOWNLOAD_MODELS] if missing else []
    download_mb = sum(model.size_mb for model in missing)
    return ProgressTracker([*steps, StepName.TRANSLATE], on_progress, download_mb)


def _skipped(
    job: SubtitleTranslationJob, source: str | None, started: float
) -> SubtitleTranslationResult:
    """Legenda que já está no idioma pedido: nada é gravado."""
    warning = same_language_warning(job.target_language)
    if job.source_language is None:
        warning = f"{warning} {FORCE_LANGUAGE_HINT}"
    logger.info(warning)
    return SubtitleTranslationResult(
        output_path=None,
        source_language=source,
        cue_count=0,
        elapsed_seconds=time.perf_counter() - started,
        device_used=Device.CPU,
        warnings=(warning,),
    )
