"""Legendas refeitas a partir do trabalho salvo, com as escolhas do painel de falantes.

Não processa o áudio: monta os blocos de novo com a transcrição guardada (sem as pessoas
excluídas e com as juntadas sob um número só), traduz de novo se o trabalho tinha tradução e
grava as legendas por cima das anteriores. Fica no nível do pipeline, com o qual divide as
etapas de montagem e de tradução, o download do modelo que faltar, o progresso e os avisos.
"""

import logging
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from separador import config
from separador.cancellation import CancelToken
from separador.engines.base import ModelStore, Translator
from separador.engines.defaults import create_model_store, register_default_engines
from separador.engines.registry import translators
from separador.errors import TranslationError
from separador.glossaries.translation import translator_terms
from separador.model_manager import missing_models
from separador.models import (
    AiModel,
    Cue,
    Device,
    DownloadProgress,
    ProgressCallback,
    RebuildResult,
    SavedJob,
    SpeakerChoices,
    SpeakerSummary,
    StepName,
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
)
from separador.saved_jobs import load_job, save_job
from separador.steps.download_models import download_message
from separador.subtitles.builder import rules_for_language
from separador.subtitles.speaker_choices import (
    apply_choices,
    speaker_summaries,
    with_speaker_names,
)
from separador.subtitles.srt import write_srt

logger = logging.getLogger(__name__)

TRANSLATION_NOT_REDONE_WARNING = (
    "A legenda traduzida não foi refeita: {error} A {name} anterior continua na pasta, sem as "
    "mudanças."
)


class SubtitleRebuildRunner(Protocol):
    """O que as interfaces usam do SubtitleRebuilder (os testes injetam versões falsas)."""

    def run(
        self,
        output_folder: Path,
        choices: SpeakerChoices,
        on_progress: ProgressCallback,
        cancel: CancelToken,
    ) -> RebuildResult: ...


def summaries_of(job: SavedJob, choices: SpeakerChoices) -> list[SpeakerSummary]:
    """Tempo de fala e número de falas de cada pessoa do trabalho, com estas escolhas."""
    return speaker_summaries(job.transcript, choices)


class SubtitleRebuilder:
    """Refaz a legenda (e a traduzida) de uma pasta de saída já processada."""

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
        self,
        output_folder: Path,
        choices: SpeakerChoices,
        on_progress: ProgressCallback,
        cancel: CancelToken,
    ) -> RebuildResult:
        """Refaz as legendas e guarda as escolhas; os erros são os mesmos de Pipeline.run."""
        with logged_errors("Legendas refeitas", output_folder.name):
            return _Rebuild(self, output_folder, choices, on_progress, cancel).execute()

    def missing_models(self, quality: TranslationQuality) -> tuple[AiModel, ...]:
        return missing_models(self._store.status(), (self._translator_name,), None, quality)

    def translator(self) -> Translator:
        return translators.create(self._translator_name)

    @property
    def steps(self) -> StepFunctions:
        return self._steps

    @property
    def store(self) -> ModelStore:
        return self._store


class _Rebuild:
    """Estado de uma vez em que as legendas são refeitas."""

    def __init__(
        self,
        rebuilder: SubtitleRebuilder,
        output_folder: Path,
        choices: SpeakerChoices,
        on_progress: ProgressCallback,
        cancel: CancelToken,
    ) -> None:
        self._rebuilder = rebuilder
        self._steps = rebuilder.steps
        self._folder = output_folder
        self._choices = choices
        self._on_progress = on_progress
        self._cancel = cancel
        self._warnings: list[str] = []
        self._device = Device.CPU

    def execute(self) -> RebuildResult:
        started = time.perf_counter()
        saved = load_job(self._folder)
        self._cancel.raise_if_cancelled()
        source = saved.transcript.language
        target = saved.target_language
        if target == source and target is not None:
            self._warnings.append(same_language_warning(target))
            target = None
        quality = saved.translation_quality
        if target is not None:
            quality, warnings = checked_quality(quality, saved.device, self._steps)
            self._warnings += warnings
        missing = self._rebuilder.missing_models(quality) if target is not None else ()
        tracker = _tracker(missing, target is not None, self._on_progress)
        self._download(missing, tracker)
        cues = self._build(saved, tracker)
        translated = None
        if target is not None:
            translated = self._translate(saved, cues, target, quality, tracker)
        result = self._export(saved, cues, translated, target, tracker)
        tracker.finish(StepName.EXPORT, DONE_MESSAGE)
        logger.info(
            "Legendas refeitas em %.1f s: %d bloco(s), %d pessoa(s) excluída(s), %d juntada(s).",
            time.perf_counter() - started,
            len(cues),
            len(self._choices.excluded),
            len(self._choices.merged),
        )
        return replace(result, elapsed_seconds=time.perf_counter() - started)

    def _download(self, missing: Sequence[AiModel], tracker: ProgressTracker) -> None:
        if not missing:
            return
        step = StepName.DOWNLOAD_MODELS

        def report(progress: DownloadProgress) -> None:
            tracker.report(step, progress.fraction, download_message(progress))

        tracker.report(step, 0.0, STEP_MESSAGES[step])
        self._steps.download_models(self._rebuilder.store, missing, report, self._cancel)

    def _build(self, saved: SavedJob, tracker: ProgressTracker) -> list[Cue]:
        step = StepName.BUILD_SUBTITLES
        self._cancel.raise_if_cancelled()
        tracker.report(step, 0.0, STEP_MESSAGES[step])
        transcript = apply_choices(saved.transcript, self._choices)
        cues = self._steps.build_subtitles(transcript, saved.rules)
        tracker.report(step, 1.0, STEP_MESSAGES[step])
        return cues

    def _translate(
        self,
        saved: SavedJob,
        cues: Sequence[Cue],
        target: str,
        quality: TranslationQuality,
        tracker: ProgressTracker,
    ) -> Sequence[Cue] | None:
        """A legenda traduzida de novo, ou None (com um aviso) se a tradução falhar."""
        step = StepName.TRANSLATE
        self._cancel.raise_if_cancelled()
        decision = self._steps.choose_translation_device(saved.device, quality)
        logger.info("Dispositivo da tradução: %s. %s", decision.device, decision.reason)
        tracker.report(step, 0.0, STEP_MESSAGES[step])
        engine = self._rebuilder.translator()
        try:
            result = self._steps.translate(
                engine,
                cues,
                saved.transcript.language,
                target,
                quality,
                decision.device,
                saved.rules,
                tracker.callback(step, lambda: engine.last_fallback_reason is not None),
                self._cancel,
                translator_terms(saved.glossary),
            )
        except TranslationError as error:
            name = config.translated_subtitles_filename(target)
            self._warnings.append(
                TRANSLATION_NOT_REDONE_WARNING.format(error=error.user_message, name=name)
            )
            return None
        finally:
            engine.release()
        self._device = engine.last_device or decision.device
        if engine.last_fallback_reason:
            self._warnings.append(f"{STEP_LABELS[step]}: {engine.last_fallback_reason}")
        if result.untranslated:
            self._warnings.append(UNTRANSLATED_WARNING.format(count=result.untranslated))
        return result.cues

    def _export(
        self,
        saved: SavedJob,
        cues: Sequence[Cue],
        translated: Sequence[Cue] | None,
        target: str | None,
        tracker: ProgressTracker,
    ) -> RebuildResult:
        step = StepName.EXPORT
        self._cancel.raise_if_cancelled()
        tracker.report(step, 0.0, STEP_MESSAGES[step])
        source = saved.transcript.language
        named = self._named(cues, saved, source)
        subtitle = write_srt(named, self._folder / config.OUTPUT_SUBTITLES)
        translated_path = None
        if translated is not None and target is not None:
            name = config.translated_subtitles_filename(target)
            translated_path = write_srt(self._named(translated, saved, target), self._folder / name)
        save_job(self._folder, replace(saved, choices=self._choices))
        return RebuildResult(
            subtitle_path=subtitle,
            translated_path=translated_path,
            cue_count=len(named),
            elapsed_seconds=0.0,
            device_used=self._device,
            warnings=tuple(self._warnings),
        )

    def _named(self, cues: Sequence[Cue], saved: SavedJob, language: str) -> list[Cue]:
        """Os blocos com o nome de quem fala, se isso foi pedido."""
        if not self._choices.show_names:
            return list(cues)
        rules = rules_for_language(saved.rules, language)
        return with_speaker_names(cues, self._choices, rules)


def _tracker(
    missing: Sequence[AiModel], translate: bool, on_progress: ProgressCallback
) -> ProgressTracker:
    steps = [StepName.DOWNLOAD_MODELS] if missing else []
    steps += [StepName.BUILD_SUBTITLES]
    steps += [StepName.TRANSLATE] if translate else []
    download_mb = sum(model.size_mb for model in missing)
    return ProgressTracker([*steps, StepName.EXPORT], on_progress, download_mb)
