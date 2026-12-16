"""Tradução de um .srt existente, com tradutor e loja de modelos falsos."""

import itertools
from pathlib import Path

import pytest

from separador.cancellation import CancelToken
from separador.engines.registry import translators
from separador.errors import (
    InvalidInputError,
    ModelDownloadError,
    ProcessingCancelled,
    SeparadorError,
    SubtitleError,
)
from separador.models import (
    AiModel,
    Device,
    DeviceDecision,
    Glossary,
    GlossaryEntry,
    GlossaryTerm,
    ProgressEvent,
    StepName,
    SubtitleTranslationJob,
    SubtitleTranslationResult,
    TranslationQuality,
)
from separador.pipeline import StepFunctions
from separador.subtitles.srt import read_srt, write_srt
from separador.translation_job import SubtitleTranslator
from tests.fakes import FALLBACK_REASON, FakeModelStore, FakeTranslator
from tests.test_sentences import cues

_numbers = itertools.count()
ENGLISH = ("I know that you are here with", "the dog and that is not good.", "Run!")


class Harness:
    """SubtitleTranslator com um motor falso registrado com nome único."""

    def __init__(
        self,
        translator: FakeTranslator | None = None,
        natural_problem: str | None = None,
        offline: bool = False,
        device: Device = Device.CPU,
    ) -> None:
        self.translator = translator or FakeTranslator()
        name = f"fake-srt-{next(_numbers)}"
        translators.register(name, lambda: self.translator)
        models = [
            AiModel(f"modelo {quality}", name, 10, translation=quality)
            for quality in TranslationQuality
        ]
        self.store = FakeModelStore(models=models)
        self.store.offline = offline
        steps = StepFunctions(
            choose_translation_device=lambda requested, quality: DeviceDecision(
                Device.CPU, None, "Teste."
            ),
            natural_translation_problem=lambda requested: natural_problem,
        )
        self.runner = SubtitleTranslator(name, steps, self.store)
        self.events: list[ProgressEvent] = []
        self.cancel = CancelToken()

    def run(self, job: SubtitleTranslationJob) -> SubtitleTranslationResult:
        return self.runner.run(job, self.events.append, self.cancel)


class FailedGpuTranslator(FakeTranslator):
    """Termina como um motor que perdeu a GPU no meio."""

    def _run(self, *args: object) -> None:
        self.last_device, self.last_fallback_reason = Device.CPU, FALLBACK_REASON


class BrokenTranslator(FakeTranslator):
    def _run(self, *args: object) -> None:
        raise RuntimeError("bug")


@pytest.fixture
def subtitle(tmp_path: Path) -> Path:
    return write_srt(cues(*ENGLISH), tmp_path / "Minha legenda.srt")


def test_writes_the_translation_next_to_the_original(subtitle: Path) -> None:
    original = subtitle.read_bytes()
    harness = Harness()
    result = harness.run(SubtitleTranslationJob(subtitle, "pt"))
    assert result.output_path == subtitle.with_name("Minha legenda.pt.srt")
    assert result.source_language == "en"
    assert result.warnings == ()
    assert subtitle.read_bytes() == original
    translated = read_srt(result.output_path)
    assert result.cue_count == len(translated) == 3
    assert [(c.start, c.end) for c in translated] == [(c.start, c.end) for c in cues(*ENGLISH)]
    assert harness.translator.releases == 1


def test_glossary_goes_to_the_translator_and_the_original_is_kept(tmp_path: Path) -> None:
    path = write_srt(cues("Hello, Gerald!"), tmp_path / "a.srt")
    glossary = Glossary("x", (GlossaryEntry("Geralt", ("Gerald",)),))
    harness = Harness()
    harness.run(SubtitleTranslationJob(path, "pt", source_language="en", glossary=glossary))
    assert harness.translator.texts == ["Hello, Gerald!"]
    assert harness.translator.glossaries == [
        (GlossaryTerm("Geralt", "Geralt"), GlossaryTerm("Gerald", "Geralt"))
    ]
    assert "Gerald" in path.read_text(encoding="utf-8-sig")


def test_downloads_the_model_and_reports_the_progress(subtitle: Path) -> None:
    harness = Harness()
    harness.run(SubtitleTranslationJob(subtitle, "pt"))
    assert [model.name for model in harness.store.downloads] == ["modelo standard"]
    overall = [event.overall for event in harness.events]
    assert overall == sorted(overall)
    assert (overall[0], overall[-1]) == (0.0, 1.0)
    assert {event.step for event in harness.events} == {
        StepName.DOWNLOAD_MODELS,
        StepName.TRANSLATE,
    }


def test_informed_language_wins_over_the_guess(subtitle: Path) -> None:
    harness = Harness()
    result = harness.run(SubtitleTranslationJob(subtitle, "en", source_language="pt"))
    assert result.output_path is not None
    assert harness.translator.requests[0][:2] == ("pt", "en")


def test_same_language_is_skipped_without_downloading(subtitle: Path) -> None:
    harness = Harness()
    result = harness.run(SubtitleTranslationJob(subtitle, "en"))
    assert result.output_path is None
    [warning] = result.warnings
    assert warning.startswith("A legenda já está em inglês; a tradução foi pulada.")
    assert "informe o idioma" in warning
    assert harness.store.downloads == []
    assert harness.translator.calls == 0
    assert list(subtitle.parent.iterdir()) == [subtitle]


def test_unknown_language_is_translated_anyway(tmp_path: Path) -> None:
    subtitle = write_srt(cues("OK!"), tmp_path / "a.srt")
    harness = Harness()
    result = harness.run(SubtitleTranslationJob(subtitle, "pt"))
    assert result.source_language is None
    assert harness.translator.requests[0][0] is None


def test_natural_translation_unavailable(subtitle: Path) -> None:
    harness = Harness(natural_problem="Sem GPU.")
    job = SubtitleTranslationJob(subtitle, "pt", quality=TranslationQuality.NATURAL)
    assert harness.run(job).warnings == (
        "Tradução natural indisponível; foi usada a padrão. Sem GPU.",
    )
    assert harness.translator.requests[0][2] is TranslationQuality.STANDARD


def test_fallback_and_untranslated_sentences_become_warnings(subtitle: Path) -> None:
    harness = Harness(FailedGpuTranslator(answers={"Run!": ""}))
    warnings = harness.run(SubtitleTranslationJob(subtitle, "pt")).warnings
    assert warnings[0] == f"Tradução: {FALLBACK_REASON}"
    assert "1 frase(s)" in warnings[1]


@pytest.mark.parametrize(
    ("name", "target", "message"),
    [
        ("nada.srt", "pt", "não foi encontrado"),
        ("video.mp4", "pt", "não é uma legenda .srt"),
        ("video.mp4", "xx", "Idioma de tradução não disponível"),
    ],
)
def test_invalid_input(tmp_path: Path, name: str, target: str, message: str) -> None:
    (tmp_path / "video.mp4").write_bytes(b"")
    with pytest.raises(InvalidInputError, match=message):
        Harness().run(SubtitleTranslationJob(tmp_path / name, target))


def test_malformed_srt(tmp_path: Path) -> None:
    path = tmp_path / "ruim.srt"
    path.write_text("isto não é um srt", encoding="utf-8")
    with pytest.raises(SubtitleError):
        Harness().run(SubtitleTranslationJob(path, "pt"))


def test_offline_without_the_model(subtitle: Path) -> None:
    with pytest.raises(ModelDownloadError):
        Harness(offline=True).run(SubtitleTranslationJob(subtitle, "pt"))


def test_cancel_writes_nothing(subtitle: Path) -> None:
    harness = Harness()
    harness.store.on_part = harness.cancel.cancel
    with pytest.raises(ProcessingCancelled):
        harness.run(SubtitleTranslationJob(subtitle, "pt"))
    assert list(subtitle.parent.iterdir()) == [subtitle]


def test_unexpected_error_releases_the_model_and_becomes_a_project_error(subtitle: Path) -> None:
    harness = Harness(BrokenTranslator())
    with pytest.raises(SeparadorError, match="erro inesperado"):
        harness.run(SubtitleTranslationJob(subtitle, "pt"))
    assert harness.translator.releases == 1
    assert list(subtitle.parent.iterdir()) == [subtitle]
