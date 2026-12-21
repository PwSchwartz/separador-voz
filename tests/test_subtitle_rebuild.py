"""Legendas refeitas a partir do trabalho salvo, com tradutor e loja de modelos falsos."""

import itertools
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from separador import config
from separador.cancellation import CancelToken
from separador.engines.registry import translators
from separador.errors import ProcessingCancelled, SavedJobError, TranslationError
from separador.models import (
    AiModel,
    Device,
    DeviceDecision,
    Glossary,
    GlossaryEntry,
    GlossaryTerm,
    GpuInfo,
    OutputSelection,
    ProgressEvent,
    RebuildResult,
    SavedJob,
    SpeakerChoices,
    StepName,
    SubtitleRules,
    TranslationQuality,
)
from separador.pipeline import StepFunctions
from separador.saved_jobs import load_job, save_job
from separador.subtitle_rebuild import SubtitleRebuilder, summaries_of
from separador.subtitles.builder import build_cues
from separador.subtitles.srt import read_srt, write_srt
from tests.fakes import (
    FALLBACK_REASON,
    FakeDiarizer,
    FakeModelStore,
    FakeTranscriber,
    FakeTranslator,
)
from tests.speaker_samples import spoken
from tests.test_pipeline import Harness as PipelineHarness
from tests.test_pipeline import folder_of, make_job

_numbers = itertools.count()
FILM = spoken(
    (1, "Look, Celia, we have to follow our passions."),
    (2, "You're a jerk, Tom."),
    (3, "Captain, the robots are coming."),
    (1, "Then we fight."),
)
TRANSLATED = config.translated_subtitles_filename("pt")


class Harness:
    """SubtitleRebuilder com um tradutor falso registrado com nome único."""

    def __init__(
        self,
        translator: FakeTranslator | None = None,
        missing: bool = False,
        natural_problem: str | None = None,
        device: Device = Device.CPU,
    ) -> None:
        self.device = device
        self.translator = translator or FakeTranslator()
        name = f"fake-rebuild-{next(_numbers)}"
        translators.register(name, lambda: self.translator)
        models = [
            AiModel(f"modelo {quality}", name, 10, translation=quality)
            for quality in TranslationQuality
        ]
        self.store = FakeModelStore(models=models, installed=() if missing else models)
        self.devices: list[tuple[Device, TranslationQuality]] = []
        steps = StepFunctions(
            choose_translation_device=self._choose,
            natural_translation_problem=lambda requested: natural_problem,
        )
        self.runner = SubtitleRebuilder(name, steps, self.store)
        self.events: list[ProgressEvent] = []
        self.cancel = CancelToken()

    def _choose(self, requested: Device, quality: TranslationQuality) -> DeviceDecision:
        self.devices.append((requested, quality))
        gpu = GpuInfo(0, "GPU de teste", 8.0, 7.0, "999.0")
        return DeviceDecision(self.device, gpu if self.device is Device.CUDA else None, "Teste.")

    def run(self, folder: Path, choices: SpeakerChoices | None = None) -> RebuildResult:
        return self.runner.run(folder, choices or SpeakerChoices(), self.events.append, self.cancel)


def saved(folder: Path, target: str | None = None, **changes: Any) -> SavedJob:
    job = replace(SavedJob("filme.mov", FILM, target_language=target), **changes)
    save_job(folder, job)
    return job


def lines_of(path: Path) -> list[str]:
    return [cue.text for cue in read_srt(path)]


# --- Sem mudanças ----------------------------------------------------------------------------


def test_nothing_changed_gives_the_same_subtitles_as_the_processing(tmp_path: Path) -> None:
    video = tmp_path / "entrada" / "filme.mkv"
    video.parent.mkdir()
    video.write_bytes(b"video")
    pipeline = PipelineHarness(
        transcriber=FakeTranscriber(text="Run, Celia! Why? Because the robots are here."),
        diarizer=FakeDiarizer(1, 1, 2, 3),
    )
    job = make_job(video, split_speakers=True, source_language="en", target_language="pt")
    result = pipeline.run(job)
    folder = folder_of(video)
    assert result.saved_job_path is not None
    original = (folder / "legenda.srt").read_bytes(), (folder / TRANSLATED).read_bytes()
    harness = Harness()
    rebuilt = harness.run(folder)
    assert ((folder / "legenda.srt").read_bytes(), (folder / TRANSLATED).read_bytes()) == original
    assert rebuilt.subtitle_path == folder / "legenda.srt"
    assert rebuilt.translated_path == folder / TRANSLATED
    assert rebuilt.cue_count == len(result.cues)
    assert rebuilt.warnings == ()


def test_saved_job_has_what_the_processing_used(tmp_path: Path) -> None:
    video = tmp_path / "entrada" / "jogo.mkv"
    video.parent.mkdir()
    video.write_bytes(b"video")
    pipeline = PipelineHarness(diarizer=FakeDiarizer(1, 2))
    glossary = Glossary("Jogo", (GlossaryEntry("Celia"),))
    rules = SubtitleRules(max_chars_per_line=30)
    job = make_job(
        video,
        split_speakers=True,
        target_language="en",
        translation_quality=TranslationQuality.NATURAL,
        glossary=glossary,
        subtitle_rules=rules,
        device=Device.CPU,
    )
    pipeline.run(job)
    saved_job, voice = pipeline.steps.saved[0]
    assert load_job(folder_of(video)) == saved_job
    assert saved_job.video_name == "jogo.mkv"
    assert (saved_job.rules, saved_job.glossary, saved_job.device) == (rules, glossary, Device.CPU)
    assert (saved_job.target_language, saved_job.translation_quality) == (
        "en",
        TranslationQuality.NATURAL,
    )
    assert saved_job.speakers == (1, 2)
    assert voice == folder_of(video) / "voz.wav"


def test_no_translation_to_redo_when_the_speech_was_already_in_that_language(
    tmp_path: Path,
) -> None:
    video = tmp_path / "entrada" / "jogo.mkv"
    video.parent.mkdir()
    video.write_bytes(b"video")
    pipeline = PipelineHarness()
    pipeline.run(make_job(video, target_language="pt"))  # o transcritor falso fala português
    assert pipeline.steps.saved[0][0].target_language is None


def test_failure_to_save_the_job_is_only_a_warning(tmp_path: Path) -> None:
    video = tmp_path / "entrada" / "jogo.mkv"
    video.parent.mkdir()
    video.write_bytes(b"video")
    pipeline = PipelineHarness()
    pipeline.steps.save_failure = SavedJobError("Não foi possível guardar o trabalho em “x”.")
    result = pipeline.run(make_job(video))
    assert result.subtitle_path is not None and result.subtitle_path.is_file()
    assert result.saved_job_path is None
    assert "Não foi possível guardar o trabalho" in result.warnings[0]
    assert "processar o vídeo de novo" in result.warnings[0]


def test_unexpected_failure_to_save_is_also_a_warning(tmp_path: Path) -> None:
    video = tmp_path / "entrada" / "jogo.mkv"
    video.parent.mkdir()
    video.write_bytes(b"video")
    pipeline = PipelineHarness()
    pipeline.steps.save_failure = RuntimeError("Error opening 'voz.wav'")
    result = pipeline.run(make_job(video))
    assert "Error opening" in result.warnings[0]


def test_no_job_without_subtitles(tmp_path: Path) -> None:
    video = tmp_path / "entrada" / "jogo.mkv"
    video.parent.mkdir()
    video.write_bytes(b"video")
    pipeline = PipelineHarness()
    result = pipeline.run(make_job(video, outputs=OutputSelection(True, True, False)))
    assert result.saved_job_path is None
    assert pipeline.steps.saved == []


# --- Escolhas ------------------------------------------------------------------------------


def test_excluded_and_merged_people(tmp_path: Path) -> None:
    saved(tmp_path)
    choices = SpeakerChoices(merged={3: 1}, excluded=frozenset({2}))
    result = Harness().run(tmp_path, choices)
    assert lines_of(tmp_path / "legenda.srt") == [
        "Look, Celia, we have\nto follow our passions.",
        "Captain, the robots are coming.",
        "Then we fight.",
    ]
    assert result.cue_count == 3
    assert load_job(tmp_path).choices == choices  # as escolhas ficam guardadas


def test_names_are_written_when_asked(tmp_path: Path) -> None:
    saved(tmp_path)
    choices = SpeakerChoices(names={1: "Thom", 3: "Captain"}, merged={}, show_names=True)
    Harness().run(tmp_path, choices)
    assert [line.split("]")[0] + "]" for line in lines_of(tmp_path / "legenda.srt")] == [
        "[Thom]",
        "[person 2]",
        "[Captain]",
        "[Thom]",
    ]


def test_translation_is_redone_without_the_excluded_people(tmp_path: Path) -> None:
    glossary = Glossary("Filme", (GlossaryEntry("Celia", translation="Célia"),))
    saved(tmp_path, "pt", glossary=glossary, translation_quality=TranslationQuality.NATURAL)
    write_srt(build_cues(FILM, SubtitleRules()), tmp_path / TRANSLATED)  # a tradução antiga
    harness = Harness()
    choices = SpeakerChoices(excluded=frozenset({2}), names={1: "Thom"}, show_names=True)
    result = harness.run(tmp_path, choices)
    assert result.translated_path == tmp_path / TRANSLATED
    assert not any("jerk" in text for text in harness.translator.texts)
    assert not any("[Thom]" in text for text in harness.translator.texts)  # o nome não é traduzido
    assert harness.translator.glossaries == [(GlossaryTerm("Celia", "Célia"),)]
    assert harness.devices == [(Device.AUTO, TranslationQuality.NATURAL)]
    translated = lines_of(tmp_path / TRANSLATED)
    assert translated[0].startswith("[Thom] [pt] Look")
    assert translated[1].startswith("[pessoa 3] [pt] Captain")
    assert StepName.TRANSLATE in {event.step for event in harness.events}


def test_failed_translation_keeps_the_old_file_with_a_warning(tmp_path: Path) -> None:
    saved(tmp_path, "pt")
    old = write_srt(build_cues(FILM, SubtitleRules()), tmp_path / TRANSLATED).read_bytes()

    class Broken(FakeTranslator):
        def _run(self, *args: object) -> None:
            raise TranslationError("O modelo de tradução parou.")

    result = Harness(Broken()).run(tmp_path, SpeakerChoices(excluded=frozenset({2})))
    assert result.translated_path is None
    assert (tmp_path / TRANSLATED).read_bytes() == old
    assert "não foi refeita: O modelo de tradução parou." in result.warnings[0]
    assert TRANSLATED in result.warnings[0]
    assert "jerk" not in (tmp_path / "legenda.srt").read_text(encoding="utf-8-sig")


def test_translation_falls_back_to_the_cpu_with_a_warning(tmp_path: Path) -> None:
    saved(tmp_path, "pt")
    result = Harness(FakeTranslator(fall_back=True), device=Device.CUDA).run(tmp_path)
    assert result.device_used is Device.CPU
    assert result.warnings == (f"Tradução: {FALLBACK_REASON}",)


def test_natural_translation_unavailable(tmp_path: Path) -> None:
    saved(tmp_path, "pt", translation_quality=TranslationQuality.NATURAL)
    harness = Harness(natural_problem="A GPU tem pouca memória.")
    result = harness.run(tmp_path)
    assert harness.devices == [(Device.AUTO, TranslationQuality.STANDARD)]
    assert "A GPU tem pouca memória." in result.warnings[0]


def test_missing_translation_model_is_downloaded(tmp_path: Path) -> None:
    saved(tmp_path, "pt")
    harness = Harness(missing=True)
    harness.run(tmp_path)
    assert [model.translation for model in harness.store.downloads] == [TranslationQuality.STANDARD]
    steps = [event.step for event in harness.events]
    assert steps[0] is StepName.DOWNLOAD_MODELS
    assert harness.events[-1].overall == 1.0


def test_progress_goes_through_the_steps(tmp_path: Path) -> None:
    saved(tmp_path)
    harness = Harness()
    harness.run(tmp_path)
    steps = list(dict.fromkeys(event.step for event in harness.events))
    assert steps == [StepName.BUILD_SUBTITLES, StepName.EXPORT]
    overall = [event.overall for event in harness.events]
    assert overall == sorted(overall) and overall[-1] == 1.0


def test_cancel_writes_nothing(tmp_path: Path) -> None:
    saved(tmp_path, "pt")
    harness = Harness()
    harness.cancel.cancel()
    with pytest.raises(ProcessingCancelled):
        harness.run(tmp_path, SpeakerChoices(excluded=frozenset({2})))
    assert not (tmp_path / "legenda.srt").exists()
    assert load_job(tmp_path).choices == SpeakerChoices()


def test_folder_without_a_job_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(SavedJobError, match="Não há um trabalho salvo"):
        Harness().run(tmp_path)


def test_summaries_follow_the_choices(tmp_path: Path) -> None:
    job = saved(tmp_path)
    summaries = summaries_of(job, SpeakerChoices(merged={3: 2}))
    assert [(item.number, item.members, item.utterances) for item in summaries] == [
        (1, (1,), 2),
        (2, (2, 3), 2),
    ]
