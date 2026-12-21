"""Testes do pipeline com motores falsos e etapas injetadas (sem FFmpeg nem IA).

A extração e a escolha do dispositivo são falsas; separação, transcrição, montagem
e exportação usam as funções reais de steps/ com os motores falsos de tests/fakes.py.
"""

import dataclasses
import itertools
import logging
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from separador import config, pipeline
from separador.cancellation import CancelToken
from separador.engines.base import Diarizer, Separator, Transcriber, Translator
from separador.engines.registry import diarizers, separators, transcribers, translators
from separador.errors import (
    DiarizationError,
    InvalidInputError,
    ModelDownloadError,
    ProcessingCancelled,
    SeparadorError,
    TranslationError,
)
from separador.models import (
    AiModel,
    Cue,
    Device,
    DeviceDecision,
    ExportedFiles,
    FractionCallback,
    Glossary,
    GlossaryEntry,
    GlossaryTerm,
    GpuInfo,
    JobConfig,
    JobResult,
    OutputSelection,
    Precision,
    ProgressEvent,
    SavedJob,
    SeparationResult,
    StepName,
    SubtitleRules,
    Transcript,
    TranslatedSubtitles,
    TranslationQuality,
)
from separador.pipeline import Pipeline, ProgressTracker, StepFunctions, step_weights
from separador.saved_jobs import save_job
from separador.steps.build_subtitles import run_build_subtitles
from separador.steps.diarize import run_diarization
from separador.steps.export import run_export
from separador.steps.separate import run_separation
from separador.steps.transcribe import run_transcription
from separador.steps.translate import run_translation
from separador.subtitles.srt import read_srt
from tests.fakes import (
    CAMPPLUS,
    DEMUCS,
    FALLBACK_REASON,
    HY_MT_LARGE,
    HY_MT_SMALL,
    LARGE,
    MEDIUM,
    NEMOTRON,
    SMALL,
    FakeDiarizer,
    FakeModelStore,
    FakeSeparator,
    FakeTranscriber,
    FakeTranslator,
)

GPU = GpuInfo(0, "GPU de teste", 8.0, 7.0, "999.0")
GPU_REASON = "Usando a GPU de teste."
ALL_STEPS = [
    StepName.EXTRACT_AUDIO,
    StepName.SEPARATE,
    StepName.TRANSCRIBE,
    StepName.BUILD_SUBTITLES,
    StepName.EXPORT,
]
_names = itertools.count()


class Steps:
    """Etapas injetadas: registram a ordem e podem falhar ou cancelar numa etapa."""

    def __init__(self, device: Device = Device.CUDA) -> None:
        self.device = device
        self.calls: list[StepName] = []
        self.failures: dict[StepName, BaseException] = {}
        self.device_choices = 0
        self.work_dir_contents: list[str] = []
        self.natural_problem: str | None = None
        self.saved: list[tuple[SavedJob, Path]] = []  # trabalho e voz de cada gravação
        self.save_failure: BaseException | None = None

    def functions(self) -> StepFunctions:
        return StepFunctions(
            choose_device=self.choose_device,
            choose_translation_device=lambda requested, quality: self.choose_device(
                requested, Precision.FAST
            ),
            natural_translation_problem=lambda requested: self.natural_problem,
            extract_audio=self.extract_audio,
            separate=self.separate,
            transcribe=self.transcribe,
            diarize=self.diarize,
            build_subtitles=self.build_subtitles,
            translate=self.translate,
            export=self.export,
            save_job=self.save_job,
        )

    def _enter(self, step: StepName) -> None:
        self.calls.append(step)
        if step in self.failures:
            raise self.failures[step]

    def choose_device(self, requested: Device, precision: Precision) -> DeviceDecision:
        self.device_choices += 1
        if self.device is Device.CUDA:
            return DeviceDecision(Device.CUDA, GPU, GPU_REASON)
        return DeviceDecision(Device.CPU, None, "Nenhuma GPU NVIDIA foi encontrada. Usando a CPU.")

    def extract_audio(
        self,
        input_path: Path,
        work_dir: Path,
        track: int | None,
        on_progress: FractionCallback,
        cancel: CancelToken,
    ) -> Path:
        self.work_dir_contents = sorted(p.name for p in work_dir.iterdir())
        self._enter(StepName.EXTRACT_AUDIO)
        on_progress(0.5)
        cancel.raise_if_cancelled()
        audio = work_dir / config.EXTRACTED_AUDIO_FILENAME
        audio.write_bytes(b"audio")
        return audio

    def separate(
        self,
        engine: Separator,
        audio: Path,
        work_dir: Path,
        device: Device,
        on_progress: FractionCallback,
        cancel: CancelToken,
    ) -> SeparationResult:
        self._enter(StepName.SEPARATE)
        return run_separation(engine, audio, work_dir, device, on_progress, cancel)

    def transcribe(
        self,
        engine: Transcriber,
        voice: Path,
        language: str | None,
        precision: Precision,
        device: Device,
        on_progress: FractionCallback,
        cancel: CancelToken,
        hotwords: Sequence[str],
    ) -> Transcript:
        self._enter(StepName.TRANSCRIBE)
        return run_transcription(
            engine, voice, language, precision, device, on_progress, cancel, hotwords
        )

    def diarize(
        self,
        engine: Diarizer,
        voice: Path,
        transcript: Transcript,
        on_progress: FractionCallback,
        cancel: CancelToken,
    ) -> Transcript:
        self._enter(StepName.DIARIZE)
        return run_diarization(engine, voice, transcript, on_progress, cancel)

    def build_subtitles(self, transcript: Transcript, rules: SubtitleRules) -> list[Cue]:
        self._enter(StepName.BUILD_SUBTITLES)
        return run_build_subtitles(transcript, rules)

    def translate(
        self,
        engine: Translator,
        cues: Sequence[Cue],
        source: str | None,
        target: str,
        quality: TranslationQuality,
        device: Device,
        rules: SubtitleRules,
        on_progress: FractionCallback,
        cancel: CancelToken,
        glossary: Sequence[GlossaryTerm],
    ) -> TranslatedSubtitles:
        self._enter(StepName.TRANSLATE)
        return run_translation(
            engine, cues, source, target, quality, device, rules, on_progress, cancel, glossary
        )

    def export(
        self,
        separation: SeparationResult,
        cues: Sequence[Cue] | None,
        folder: Path,
        outputs: OutputSelection,
        translated: Sequence[Cue] | None,
        target: str | None,
    ) -> ExportedFiles:
        self._enter(StepName.EXPORT)
        return run_export(separation, cues, folder, outputs, translated, target)

    def save_job(self, folder: Path, job: SavedJob, voice: Path) -> Path:
        """Grava só o trabalho.json: a voz dos motores falsos não é um áudio de verdade."""
        self.saved.append((job, voice))
        if self.save_failure is not None:
            raise self.save_failure
        return save_job(folder, job)


class Harness:
    """Pipeline com motores falsos registrados com nomes únicos."""

    def __init__(
        self,
        steps: Steps | None = None,
        separator: FakeSeparator | None = None,
        transcriber: FakeTranscriber | None = None,
        missing: Sequence[AiModel] = (),
        translator: FakeTranslator | None = None,
        diarizer: FakeDiarizer | None = None,
    ) -> None:
        self.steps = steps or Steps()
        self.separator = separator or FakeSeparator()
        self.transcriber = transcriber or FakeTranscriber()
        self.translator = translator or FakeTranslator()
        self.diarizer = diarizer or FakeDiarizer()
        self.created = {"separator": 0, "transcriber": 0, "translator": 0, "diarizer": 0}
        number = next(_names)
        separators.register(f"fake-sep-{number}", self._make_separator)
        transcribers.register(f"fake-tr-{number}", self._make_transcriber)
        translators.register(f"fake-mt-{number}", self._make_translator)
        diarizers.register(f"fake-dia-{number}", self._make_diarizer)
        names = (f"fake-sep-{number}", f"fake-tr-{number}")
        engines = {
            DEMUCS.engine: names[0],
            SMALL.engine: names[1],
            NEMOTRON.engine: f"fake-dia-{number}",
        }
        # Os modelos que faltam são dos motores deste pipeline.
        self.missing = tuple(
            dataclasses.replace(model, engine=engines.get(model.engine, f"fake-mt-{number}"))
            for model in missing
        )
        self.store = FakeModelStore(models=self.missing)
        self.pipeline = Pipeline(
            *names,
            steps=self.steps.functions(),
            store=self.store,
            translator=f"fake-mt-{number}",
            diarizer=f"fake-dia-{number}",
        )
        self.events: list[ProgressEvent] = []
        self.cancel = CancelToken()

    def _make_separator(self) -> Separator:
        self.created["separator"] += 1
        return self.separator

    def _make_transcriber(self) -> Transcriber:
        self.created["transcriber"] += 1
        return self.transcriber

    def _make_translator(self) -> Translator:
        self.created["translator"] += 1
        return self.translator

    def _make_diarizer(self) -> Diarizer:
        self.created["diarizer"] += 1
        return self.diarizer

    def run(self, job: JobConfig) -> JobResult:
        return self.pipeline.run(job, self.events.append, self.cancel)


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "entrada" / "Partida 01.mkv"
    path.parent.mkdir()
    path.write_bytes(b"video")
    return path


def make_job(video: Path, **changes: Any) -> JobConfig:
    job = JobConfig(input_path=video, output_dir=video.parent.parent / "saida")
    return dataclasses.replace(job, **changes)


def folder_of(video: Path) -> Path:
    return video.parent.parent / "saida" / video.stem


def names_in(folder: Path) -> set[str]:
    return {path.name for path in folder.iterdir()}


# --- Caminho feliz ---------------------------------------------------------------------


def test_steps_run_in_order_and_files_land_in_video_folder(video: Path) -> None:
    harness = Harness()
    result = harness.run(make_job(video))
    folder = folder_of(video)
    assert harness.steps.calls == ALL_STEPS
    assert result.output_folder == folder
    assert result.voice_path == folder / config.OUTPUT_VOICE
    assert result.background_path == folder / config.OUTPUT_BACKGROUND
    assert result.subtitle_path == folder / config.OUTPUT_SUBTITLES
    assert result.translated_subtitle_path is None
    # Sem a pasta de trabalho; a oculta é a do trabalho salvo.
    assert names_in(folder) == {"voz.wav", "fundo.wav", "legenda.srt", config.SAVED_JOB_DIRNAME}
    assert result.saved_job_path == folder / config.SAVED_JOB_DIRNAME / config.SAVED_JOB_FILENAME
    assert result.voice_path.read_bytes() == b"voz"
    assert "olá mundo" in result.subtitle_path.read_text(encoding="utf-8-sig")
    assert result.detected_language == "pt"
    assert result.device_used is Device.CUDA
    assert result.warnings == ()
    assert list(result.step_seconds) == ALL_STEPS
    assert all(seconds >= 0 for seconds in result.step_seconds.values())
    assert result.elapsed_seconds >= sum(result.step_seconds.values())
    assert harness.steps.device_choices == 1


SELECTIONS = [
    OutputSelection(voice=v, background=b, subtitles=s)
    for v, b, s in itertools.product([True, False], repeat=3)
    if v or b or s
]


@pytest.mark.parametrize("outputs", SELECTIONS, ids=str)
def test_each_output_selection(video: Path, outputs: OutputSelection) -> None:
    harness = Harness()
    result = harness.run(make_job(video, outputs=outputs))
    expected = {
        name
        for name, wanted in [
            ("voz.wav", outputs.voice),
            ("fundo.wav", outputs.background),
            ("legenda.srt", outputs.subtitles),
            (config.SAVED_JOB_DIRNAME, outputs.subtitles),
        ]
        if wanted
    }
    assert names_in(folder_of(video)) == expected
    assert (result.voice_path is not None) == outputs.voice
    assert (result.background_path is not None) == outputs.background
    assert (result.subtitle_path is not None) == outputs.subtitles
    # A separação roda sempre (a transcrição usa a voz isolada); transcrever só com legenda.
    assert StepName.SEPARATE in harness.steps.calls
    assert (StepName.TRANSCRIBE in harness.steps.calls) == outputs.subtitles
    assert (result.detected_language is not None) == outputs.subtitles
    assert list(result.step_seconds) == harness.steps.calls


def test_running_again_replaces_files(video: Path) -> None:
    folder = folder_of(video)
    folder.mkdir(parents=True)
    for name in ("voz.wav", "fundo.wav", "legenda.srt"):
        (folder / name).write_bytes(b"antigo")
    Harness().run(make_job(video))
    assert (folder / "voz.wav").read_bytes() == b"voz"
    assert (folder / "fundo.wav").read_bytes() == b"fundo"
    assert b"antigo" not in (folder / "legenda.srt").read_bytes()


def test_leftover_work_dir_is_discarded_before_starting(video: Path) -> None:
    work_dir = folder_of(video) / config.WORK_DIRNAME
    work_dir.mkdir(parents=True)
    (work_dir / "resto.wav").write_bytes(b"x")
    harness = Harness()
    harness.run(make_job(video))
    assert harness.steps.work_dir_contents == []
    assert not work_dir.exists()


def test_keep_work_files_from_job(video: Path) -> None:
    Harness().run(make_job(video, keep_work_files=True))
    assert (folder_of(video) / config.WORK_DIRNAME).is_dir()


def test_keep_work_files(video: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "KEEP_WORK_FILES", True)
    Harness().run(make_job(video))
    work_dir = folder_of(video) / config.WORK_DIRNAME
    assert names_in(work_dir) == {config.EXTRACTED_AUDIO_FILENAME}  # voz e fundo foram movidos


def test_only_subtitles_keeps_wavs_out_of_output(
    video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "KEEP_WORK_FILES", True)
    Harness().run(make_job(video, outputs=OutputSelection(False, False, True)))
    folder = folder_of(video)
    assert names_in(folder) == {"legenda.srt", config.WORK_DIRNAME, config.SAVED_JOB_DIRNAME}
    assert {"voz.wav", "fundo.wav"} <= names_in(folder / config.WORK_DIRNAME)


# --- Glossário --------------------------------------------------------------------------

GLOSSARY = Glossary(
    "The Witcher 3",
    (
        GlossaryEntry("Geralt", variants=("Garret",)),
        GlossaryEntry("save point", translation="ponto de gravação"),
    ),
)


def test_glossary_reaches_the_three_steps(video: Path) -> None:
    transcriber = FakeTranscriber(text="Hello Garret, this is Gerald.")
    harness = Harness(transcriber=transcriber)
    result = harness.run(
        make_job(video, glossary=GLOSSARY, target_language="pt", source_language="en")
    )
    assert transcriber.hotwords == [("Geralt", "save point")]
    assert result.names_corrected == 2
    assert result.subtitle_path is not None
    assert "Hello Geralt, this is Geralt." in result.subtitle_path.read_text(encoding="utf-8-sig")
    assert harness.translator.texts == ["Hello Geralt, this is Geralt."]
    assert harness.translator.glossaries == [
        (GlossaryTerm("Geralt", "Geralt"), GlossaryTerm("save point", "ponto de gravação"))
    ]


def test_without_glossary_nothing_is_corrected(video: Path) -> None:
    harness = Harness(transcriber=FakeTranscriber(text="Hello Garret"))
    result = harness.run(make_job(video, target_language="es"))
    assert harness.transcriber.hotwords == [()]
    assert harness.translator.glossaries == [()]
    assert result.names_corrected is None


# --- Limpeza em erro e cancelamento ----------------------------------------------------

ERROR = SeparadorError("Falha de teste.")


@pytest.mark.parametrize("step", ALL_STEPS)
@pytest.mark.parametrize(
    "failure", [ERROR, ProcessingCancelled("Cancelado.")], ids=["erro", "cancelamento"]
)
def test_failure_in_each_step_cleans_up(
    video: Path, step: StepName, failure: SeparadorError
) -> None:
    harness = Harness()
    harness.steps.failures[step] = failure
    with pytest.raises(type(failure)) as caught:
        harness.run(make_job(video))
    assert caught.value is failure
    assert harness.steps.calls[-1] is step
    # A pasta do vídeo foi criada por este trabalho e ficou vazia: é removida.
    assert not folder_of(video).exists()
    assert (video.parent.parent / "saida").exists()


@pytest.mark.parametrize("step", ALL_STEPS)
def test_failure_keeps_existing_folder_and_old_files(video: Path, step: StepName) -> None:
    folder = folder_of(video)
    folder.mkdir(parents=True)
    (folder / "anotacoes.txt").write_text("meu arquivo", encoding="utf-8")
    harness = Harness()
    harness.steps.failures[step] = ERROR
    with pytest.raises(SeparadorError):
        harness.run(make_job(video))
    assert names_in(folder) == {"anotacoes.txt"}


# Na exportação não há o que interromper: os arquivos já estão sendo gravados e o
# trabalho termina normalmente (o cancelamento nela é coberto pelo teste acima).
@pytest.mark.parametrize("step", ALL_STEPS[:-1])
def test_cancel_token_stops_before_or_during_each_step(video: Path, step: StepName) -> None:
    harness = Harness()

    def cancel_when_step_starts(event: ProgressEvent) -> None:
        harness.events.append(event)
        if event.step is step and event.message != GPU_REASON:
            harness.cancel.cancel()

    with pytest.raises(ProcessingCancelled):
        harness.pipeline.run(make_job(video), cancel_when_step_starts, harness.cancel)
    assert StepName.EXPORT not in harness.steps.calls
    assert not folder_of(video).exists()


# --- Validação inicial -----------------------------------------------------------------


def assert_nothing_ran(harness: Harness) -> None:
    assert harness.steps.calls == []
    assert harness.steps.device_choices == 0
    assert harness.events == []


def test_missing_input_file(tmp_path: Path) -> None:
    harness = Harness()
    with pytest.raises(InvalidInputError, match="não encontrado"):
        harness.run(make_job(tmp_path / "sumiu.mkv"))
    assert_nothing_ran(harness)
    assert not (tmp_path / "saida").exists()


def test_unsupported_extension(tmp_path: Path) -> None:
    path = tmp_path / "notas.txt"
    path.write_text("x", encoding="utf-8")
    harness = Harness()
    with pytest.raises(InvalidInputError, match="não suportado"):
        harness.run(make_job(path))
    assert_nothing_ran(harness)


def test_output_dir_that_is_a_file(video: Path) -> None:
    (video.parent.parent / "saida").write_text("não sou pasta", encoding="utf-8")
    harness = Harness()
    with pytest.raises(InvalidInputError, match="pasta de saída"):
        harness.run(make_job(video))
    assert_nothing_ran(harness)


def test_output_folder_not_writable(video: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def denied(**kwargs: object) -> None:
        raise PermissionError("acesso negado")

    monkeypatch.setattr(tempfile, "TemporaryFile", denied)
    harness = Harness()
    with pytest.raises(InvalidInputError, match="pasta de saída"):
        harness.run(make_job(video))
    assert_nothing_ran(harness)


@pytest.mark.parametrize(
    ("target", "outputs", "message"),
    [
        ("xx", OutputSelection(), "Idioma de tradução não disponível: xx."),
        ("en", OutputSelection(subtitles=False), "Para traduzir, marque também a legenda."),
    ],
)
def test_invalid_translation_is_refused(
    video: Path, target: str, outputs: OutputSelection, message: str
) -> None:
    harness = Harness()
    with pytest.raises(InvalidInputError) as caught:
        harness.run(make_job(video, target_language=target, outputs=outputs))
    assert caught.value.user_message.startswith(message)
    assert_nothing_ran(harness)
    assert not (video.parent.parent / "saida").exists()


def test_unknown_engine_name() -> None:
    with pytest.raises(SeparadorError, match="não encontrado"):
        Pipeline("nao-existe", "faster-whisper")


def test_default_engines_are_registered_without_loading_them() -> None:
    Pipeline()
    assert "demucs" in separators.names()
    assert "faster-whisper" in transcribers.names()


# --- Tradução --------------------------------------------------------------------------


def test_translation_is_written_next_to_the_original(video: Path) -> None:
    harness = Harness()
    result = harness.run(make_job(video, target_language="en"))
    assert harness.steps.calls == [*ALL_STEPS[:-1], StepName.TRANSLATE, StepName.EXPORT]
    assert result.translated_subtitle_path == result.output_folder / "legenda.en.srt"
    assert [path.name for path in result.files] == [
        "voz.wav", "fundo.wav", "legenda.srt", "legenda.en.srt"
    ]  # fmt: skip
    assert result.subtitle_path is not None
    original, translated = read_srt(result.subtitle_path), read_srt(result.files[-1])
    assert [cue.text for cue in original] == ["olá mundo"]
    assert [cue.text for cue in translated] == ["[en] olá mundo"]
    assert [(c.start, c.end) for c in translated] == [(c.start, c.end) for c in original]
    assert result.warnings == ()
    assert harness.translator.requests == [("pt", "en", TranslationQuality.STANDARD, Device.CUDA)]
    assert harness.translator.releases == 1
    assert StepName.TRANSLATE in result.step_seconds
    assert_overall_monotonic(harness.events)


def test_without_target_the_translator_is_not_created(video: Path) -> None:
    harness = Harness()
    result = harness.run(make_job(video))
    assert harness.created["translator"] == 0
    assert result.translated_subtitle_path is None


@pytest.mark.parametrize("informed", [None, "pt"])
def test_speech_already_in_the_target_language_skips_the_translation(
    video: Path, informed: str | None
) -> None:
    harness = Harness(missing=(HY_MT_SMALL,))
    result = harness.run(make_job(video, source_language=informed, target_language="pt"))
    assert result.warnings == ("A legenda já está em português; a tradução foi pulada.",)
    assert result.translated_subtitle_path is None
    assert result.subtitle_path is not None
    assert StepName.TRANSLATE not in harness.steps.calls
    assert harness.created["translator"] == 0
    # Com o idioma informado, nem o modelo chega a ser baixado.
    assert bool(harness.store.downloads) is (informed is None)


def test_natural_translation_without_gpu_becomes_the_standard_one(video: Path) -> None:
    harness = Harness(missing=(HY_MT_SMALL, HY_MT_LARGE))
    harness.steps.natural_problem = "Nenhuma GPU NVIDIA foi encontrada."
    job = make_job(video, target_language="en", translation_quality=TranslationQuality.NATURAL)
    result = harness.run(job)
    assert result.warnings == (
        "Tradução natural indisponível; foi usada a padrão. Nenhuma GPU NVIDIA foi encontrada.",
    )
    assert harness.translator.requests[0][2] is TranslationQuality.STANDARD
    assert [model.name for model in harness.store.downloads] == [HY_MT_SMALL.name]


def test_natural_translation_downloads_only_the_larger_model(video: Path) -> None:
    harness = Harness(missing=(HY_MT_SMALL, HY_MT_LARGE))
    job = make_job(video, target_language="en", translation_quality=TranslationQuality.NATURAL)
    assert harness.run(job).warnings == ()
    assert harness.translator.requests[0][2] is TranslationQuality.NATURAL
    assert [model.name for model in harness.store.downloads] == [HY_MT_LARGE.name]


def test_translation_model_is_not_needed_without_translation(video: Path) -> None:
    harness = Harness(missing=(HY_MT_SMALL, HY_MT_LARGE))
    harness.run(make_job(video))
    assert harness.store.downloads == []


def test_translation_fallback_becomes_a_warning(video: Path) -> None:
    harness = Harness(translator=FakeTranslator(fall_back=True))
    result = harness.run(make_job(video, target_language="en"))
    assert result.warnings == (f"Tradução: {FALLBACK_REASON}",)
    assert result.device_used is Device.CPU
    assert_overall_monotonic(harness.events)


def test_untranslated_sentences_become_a_warning(video: Path) -> None:
    harness = Harness(translator=FakeTranslator(answers={"olá mundo": ""}))
    result = harness.run(make_job(video, target_language="en"))
    assert result.warnings == (pipeline.UNTRANSLATED_WARNING.format(count=1),)
    assert read_srt(result.files[-1])[0].text == "olá mundo"


def test_failed_translation_keeps_the_other_files(video: Path) -> None:
    harness = Harness()
    harness.steps.failures[StepName.TRANSLATE] = TranslationError("Falhou.", "detalhe")
    result = harness.run(make_job(video, target_language="en"))
    assert [path.name for path in result.files] == ["voz.wav", "fundo.wav", "legenda.srt"]
    [warning] = result.warnings
    assert warning.startswith("A legenda não foi traduzida: Falhou.")
    assert harness.translator.releases == 1


def test_cancelling_the_translation_cancels_the_job(video: Path) -> None:
    harness = Harness()
    harness.steps.failures[StepName.TRANSLATE] = ProcessingCancelled("Cancelado.")
    with pytest.raises(ProcessingCancelled):
        harness.run(make_job(video, target_language="en"))
    assert harness.translator.releases == 1
    assert StepName.EXPORT not in harness.steps.calls


# --- Falas por pessoa -------------------------------------------------------------------

SPEAKER_STEPS = [*ALL_STEPS[:3], StepName.DIARIZE, *ALL_STEPS[3:]]
TALK = "Hello Garret, come here! What do you want?"


def speakers_harness(**options: Any) -> Harness:
    """Duas pessoas: a primeira diz as quatro primeiras palavras."""
    transcriber = FakeTranscriber(text=TALK)
    return Harness(transcriber=transcriber, diarizer=FakeDiarizer(1, 1, 1, 1, 2), **options)


def test_speakers_split_the_subtitle(video: Path) -> None:
    harness = speakers_harness()
    result = harness.run(make_job(video, split_speakers=True, source_language="en"))
    assert harness.steps.calls == SPEAKER_STEPS
    assert list(result.step_seconds) == SPEAKER_STEPS
    assert_overall_monotonic(harness.events)
    assert "Separando as falas por pessoa…" in {event.message for event in harness.events}
    # O motor ouve a voz já separada.
    [(audio, _)] = harness.diarizer.requests
    assert audio.name == config.OUTPUT_VOICE
    assert [(cue.text, cue.speakers) for cue in result.cues] == [
        ("Hello Garret, come here!", (1,)),
        ("What do you want?", (2,)),
    ]
    assert result.speakers == (1, 2)
    assert harness.diarizer.releases == 1
    # O arquivo tem o formato de sempre, sem quem fala.
    assert result.subtitle_path is not None
    on_disk = read_srt(result.subtitle_path)
    assert [cue.lines for cue in on_disk] == [cue.lines for cue in result.cues]
    assert all(cue.speakers == () for cue in on_disk)


def test_without_the_option_the_diarizer_is_not_created(video: Path) -> None:
    harness = speakers_harness()
    result = harness.run(make_job(video))
    assert harness.created["diarizer"] == 0
    assert harness.steps.calls == ALL_STEPS
    assert result.speakers == ()
    assert [cue.speakers for cue in result.cues] == [()] * len(result.cues)


def test_speakers_with_glossary_and_translation(video: Path) -> None:
    harness = speakers_harness()
    job = make_job(
        video, split_speakers=True, source_language="en", target_language="pt", glossary=GLOSSARY
    )
    result = harness.run(job)
    # Os nomes são corrigidos antes, e cada pessoa é traduzida separadamente.
    [(_, transcript)] = harness.diarizer.requests
    assert "Geralt," in [word.text.strip() for word in transcript.words]
    assert harness.translator.texts == ["Hello Geralt, come here!", "What do you want?"]
    assert [(cue.text, cue.speakers) for cue in result.translated_cues] == [
        ("[pt] Hello Geralt, come here!", (1,)),
        ("[pt] What do you want?", (2,)),
    ]
    assert result.names_corrected == 1


def test_failed_diarization_keeps_the_subtitle(video: Path) -> None:
    harness = speakers_harness()
    harness.steps.failures[StepName.DIARIZE] = DiarizationError("Falhou.", "detalhe")
    result = harness.run(make_job(video, split_speakers=True))
    assert [path.name for path in result.files] == ["voz.wav", "fundo.wav", "legenda.srt"]
    assert result.warnings == ("Falhou. A legenda foi gravada sem separar as falas por pessoa.",)
    assert result.speakers == ()
    assert harness.diarizer.releases == 1


def test_cancelling_the_diarization_cancels_the_job(video: Path) -> None:
    harness = speakers_harness()
    harness.steps.failures[StepName.DIARIZE] = ProcessingCancelled("Cancelado.")
    with pytest.raises(ProcessingCancelled):
        harness.run(make_job(video, split_speakers=True))
    assert harness.diarizer.releases == 1
    assert StepName.EXPORT not in harness.steps.calls


def test_speaker_models_are_downloaded_only_with_the_option(video: Path) -> None:
    harness = speakers_harness(missing=[NEMOTRON, CAMPPLUS])
    harness.run(make_job(video))
    assert harness.store.downloads == []
    harness.run(make_job(video, split_speakers=True))
    assert [model.name for model in harness.store.downloads] == [NEMOTRON.name, CAMPPLUS.name]


def test_speakers_need_the_subtitles(video: Path) -> None:
    harness = speakers_harness()
    outputs = OutputSelection(voice=True, background=True, subtitles=False)
    with pytest.raises(InvalidInputError, match="marque também a legenda"):
        harness.run(make_job(video, split_speakers=True, outputs=outputs))
    assert harness.steps.calls == []


def test_speakers_use_the_cpu_without_changing_the_device_shown(video: Path) -> None:
    result = speakers_harness().run(make_job(video, split_speakers=True))
    assert result.device_used is Device.CUDA


# --- Progresso -------------------------------------------------------------------------


def assert_overall_monotonic(events: list[ProgressEvent]) -> None:
    overall = [event.overall for event in events]
    assert overall == sorted(overall)
    assert overall[0] == 0.0
    assert overall[-1] == 1.0
    assert all(0 <= event.fraction <= 1 for event in events)


def test_progress_first_event_is_device_and_overall_goes_from_0_to_1(video: Path) -> None:
    harness = Harness()
    harness.run(make_job(video))
    events = harness.events
    assert events[0].message == GPU_REASON
    assert events[0].overall == 0.0
    assert events[-1].message == "Concluído."
    assert_overall_monotonic(events)
    assert [step for step, _ in itertools.groupby(e.step for e in events)] == ALL_STEPS
    messages = {e.message for e in events}
    assert {"Separando a voz…", "Transcrevendo…", "Montando as legendas…"} <= messages


def test_progress_weights_are_normalized_for_the_steps_that_run(video: Path) -> None:
    harness = Harness()
    harness.run(make_job(video, outputs=OutputSelection(True, False, False)))
    end_of_separation = [
        e.overall for e in harness.events if e.step is StepName.SEPARATE and e.fraction == 1.0
    ]
    assert end_of_separation[-1] == pytest.approx((0.05 + 0.35) / (0.05 + 0.35 + 0.05))
    assert_overall_monotonic(harness.events)


def test_step_weights_sum_to_one() -> None:
    weights = step_weights([StepName.EXTRACT_AUDIO, StepName.SEPARATE, StepName.EXPORT])
    assert sum(weights.values()) == pytest.approx(1.0)
    assert set(config.STEP_WEIGHTS) >= set(ALL_STEPS)


def test_tracker_clamps_fractions_and_never_goes_back() -> None:
    events: list[ProgressEvent] = []
    tracker = ProgressTracker([StepName.SEPARATE, StepName.EXPORT], events.append)
    tracker.report(StepName.SEPARATE, 0.8, "a")
    tracker.report(StepName.SEPARATE, 0.1, "b")  # etapa recomeçou (volta para a CPU)
    tracker.report(StepName.SEPARATE, 1.5, "c")
    tracker.report(StepName.SEPARATE, -0.5, "d")
    assert [e.fraction for e in events] == [0.8, 0.1, 1.0, 0.0]
    overall = [e.overall for e in events]
    assert overall == sorted(overall)
    assert overall[1] == overall[0]


# --- Download dos modelos que faltam ---------------------------------------------------


def downloads(events: list[ProgressEvent]) -> list[ProgressEvent]:
    return [event for event in events if event.step is StepName.DOWNLOAD_MODELS]


def test_missing_models_are_downloaded_before_the_extraction(video: Path) -> None:
    harness = Harness(missing=[DEMUCS, SMALL, MEDIUM, LARGE])
    result = harness.run(make_job(video, precision=Precision.BALANCED))
    assert [model.name for model in harness.store.downloads] == [DEMUCS.name, MEDIUM.name]
    steps = [step for step, _ in itertools.groupby(event.step for event in harness.events)]
    assert steps == [StepName.DOWNLOAD_MODELS, *ALL_STEPS]
    assert list(result.step_seconds) == [StepName.DOWNLOAD_MODELS, *ALL_STEPS]
    assert_overall_monotonic(harness.events)
    messages = [event.message for event in downloads(harness.events)]
    assert "Baixando o modelo Demucs htdemucs: 50% (42 MB de 84 MB)" in messages
    assert "Baixando o modelo Whisper medium: 50% (765 MB de 1,5 GB)" in messages


def test_download_step_exists_only_when_something_is_missing(video: Path) -> None:
    harness = Harness(missing=[DEMUCS])
    harness.run(make_job(video))
    assert downloads(harness.events)
    harness.events.clear()
    result = harness.run(make_job(video))  # agora já está no disco
    assert not downloads(harness.events)
    assert StepName.DOWNLOAD_MODELS not in result.step_seconds
    assert harness.store.connection_checks == 1  # sem download, nem consulta a internet


def test_without_subtitles_the_transcription_model_is_not_needed(video: Path) -> None:
    harness = Harness(missing=[DEMUCS, MEDIUM])
    harness.run(make_job(video, outputs=OutputSelection(True, True, False)))
    assert [model.name for model in harness.store.downloads] == [DEMUCS.name]


def test_model_of_another_precision_is_not_downloaded(video: Path) -> None:
    harness = Harness(missing=[LARGE])
    harness.run(make_job(video, precision=Precision.FAST))
    assert harness.store.downloads == []
    assert not downloads(harness.events)


def test_download_weight_is_proportional_to_the_size() -> None:
    steps = [StepName.DOWNLOAD_MODELS, *ALL_STEPS]
    small, large = step_weights(steps, 500), step_weights(steps, 2000)
    rest = config.STEP_WEIGHTS[StepName.TRANSCRIBE]
    for weights, size_gb in ((small, 0.5), (large, 2.0)):
        assert sum(weights.values()) == pytest.approx(1.0)
        ratio = weights[StepName.DOWNLOAD_MODELS] / weights[StepName.TRANSCRIBE]
        assert ratio == pytest.approx(config.DOWNLOAD_WEIGHT_PER_GB * size_gb / rest)
    assert large[StepName.DOWNLOAD_MODELS] == pytest.approx(0.5)


def test_offline_stops_before_any_processing(video: Path) -> None:
    harness = Harness(missing=[DEMUCS])
    harness.store.offline = True
    with pytest.raises(ModelDownloadError, match="Sem conexão"):
        harness.run(make_job(video))
    assert harness.steps.calls == []
    assert harness.steps.device_choices == 0
    assert harness.store.downloads == []
    assert not folder_of(video).exists()
    assert not folder_of(video).parent.exists()


def test_cancel_in_the_middle_of_the_download_and_resume(video: Path) -> None:
    harness = Harness(missing=[DEMUCS])
    harness.store.on_part = harness.cancel.cancel  # cancela depois da primeira parte
    with pytest.raises(ProcessingCancelled):
        harness.run(make_job(video))
    assert harness.steps.calls == []
    assert not folder_of(video).exists()
    assert downloads(harness.events)[-1].fraction == pytest.approx(0.25)

    harness.events.clear()
    harness.store.on_part = lambda: None
    harness.cancel = CancelToken()
    harness.run(make_job(video))
    resumed = downloads(harness.events)[1]  # o primeiro evento só anuncia a etapa
    assert resumed.message == "Baixando o modelo Demucs htdemucs: 25% (21 MB de 84 MB)"
    assert harness.steps.calls == ALL_STEPS


def test_offline_download_error_reaches_the_caller_unchanged(video: Path) -> None:
    error = ModelDownloadError("Sem conexão para baixar o modelo Demucs htdemucs.")
    steps = Steps()
    steps.failures[StepName.SEPARATE] = error
    with pytest.raises(ModelDownloadError) as caught:
        Harness(steps=steps).run(make_job(video))
    assert caught.value is error


# --- Fallback, avisos e dispositivo ----------------------------------------------------


@pytest.mark.parametrize(
    ("separator_falls_back", "label", "step"),
    [(True, "Separação da voz", StepName.SEPARATE), (False, "Transcrição", StepName.TRANSCRIBE)],
)
def test_gpu_fallback_becomes_warning_and_progress_never_goes_back(
    video: Path, separator_falls_back: bool, label: str, step: StepName
) -> None:
    harness = Harness(
        separator=FakeSeparator(fall_back=separator_falls_back),
        transcriber=FakeTranscriber(fall_back=not separator_falls_back),
    )
    result = harness.run(make_job(video))
    assert result.warnings == (f"{label}: {FALLBACK_REASON}",)
    assert result.device_used is Device.CPU
    assert_overall_monotonic(harness.events)
    retry = [e for e in harness.events if "Refazendo na CPU…" in e.message]
    assert retry and all(e.step is step for e in retry)


def test_cpu_decision_means_cpu_used(video: Path) -> None:
    harness = Harness(steps=Steps(device=Device.CPU))
    result = harness.run(make_job(video))
    assert result.device_used is Device.CPU
    assert harness.separator.last_device is Device.CPU
    assert harness.events[0].message.endswith("Usando a CPU.")


# --- Exceções inesperadas --------------------------------------------------------------


def test_unexpected_exception_becomes_generic_error_with_traceback_in_log(
    video: Path, caplog: pytest.LogCaptureFixture
) -> None:
    harness = Harness()
    harness.steps.failures[StepName.BUILD_SUBTITLES] = RuntimeError("bug interno")
    with (
        caplog.at_level(logging.ERROR, logger="separador.pipeline"),
        pytest.raises(SeparadorError) as caught,
    ):
        harness.run(make_job(video))
    assert type(caught.value) is SeparadorError
    assert caught.value.user_message == "Ocorreu um erro inesperado. Veja o arquivo de log."
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert any(record.exc_info for record in caplog.records)
    assert not folder_of(video).exists()


def test_final_summary_is_logged(video: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="separador.pipeline"):
        Harness(separator=FakeSeparator(fall_back=True)).run(make_job(video))
    text = caplog.text
    assert "Trabalho concluído" in text
    assert "voz.wav, fundo.wav, legenda.srt" in text
    assert "separate:" in text
    assert FALLBACK_REASON in text


# --- Motores entre trabalhos -----------------------------------------------------------


def test_engines_are_kept_between_jobs_and_released_after_each_step(video: Path) -> None:
    harness = Harness()
    harness.run(make_job(video))
    harness.run(make_job(video))
    assert harness.created == {"separator": 1, "transcriber": 1, "translator": 0, "diarizer": 0}
    assert harness.separator.calls == 2
    assert harness.separator.releases == 2
    assert harness.transcriber.releases == 2
    assert not harness.separator.loaded
    assert not harness.transcriber.loaded


def test_models_stay_loaded_when_release_is_disabled(
    video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "RELEASE_MODELS_BETWEEN_STEPS", False)
    harness = Harness()
    harness.run(make_job(video))
    assert harness.separator.releases == 0
    assert harness.separator.loaded and harness.transcriber.loaded


def test_engine_is_released_even_when_its_step_fails(video: Path) -> None:
    harness = Harness()
    harness.steps.failures[StepName.TRANSCRIBE] = ERROR
    with pytest.raises(SeparadorError):
        harness.run(make_job(video))
    assert harness.transcriber.releases == 1
