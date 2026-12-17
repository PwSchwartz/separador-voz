"""Testes dos modelos de dados e suas validações."""

import dataclasses
from pathlib import Path
from typing import Any

import pytest

from separador.errors import InvalidDataError, SeparadorError
from separador.models import (
    AiModel,
    AudioTrack,
    Cue,
    Device,
    DeviceDecision,
    DownloadProgress,
    ExportedFiles,
    GpuInfo,
    HardwareInfo,
    JobConfig,
    JobResult,
    MediaInfo,
    ModelFile,
    ModelPin,
    ModelStatus,
    OutputSelection,
    Precision,
    ProgressEvent,
    Segment,
    StepName,
    SubtitleRules,
    Transcript,
    Word,
)


def make_word(text: str = "olá", start: float = 0.0, end: float = 0.5) -> Word:
    return Word(text=text, start=start, end=end, probability=0.9)


# --- Enums -------------------------------------------------------------------


def test_enums_are_strings() -> None:
    assert str(Device.CUDA) == "cuda"
    assert str(Precision.BALANCED) == "balanced"
    assert str(StepName.BUILD_SUBTITLES) == "build_subtitles"
    assert list(StepName)[:2] == [StepName.DOWNLOAD_MODELS, StepName.EXTRACT_AUDIO]


# --- AudioTrack ----------------------------------------------------------------


def test_audio_track_valid() -> None:
    track = AudioTrack(index=1, codec="aac", channels=2, sample_rate=48000, title=None)
    assert track.channels == 2


def test_models_are_frozen() -> None:
    track = AudioTrack(index=1, codec="aac", channels=2, sample_rate=48000, title="Jogo")
    with pytest.raises(dataclasses.FrozenInstanceError):
        track.index = 2  # type: ignore[misc]


# --- GpuInfo / HardwareInfo / DeviceDecision ----------------------------------------


def make_gpu(index: int = 0, total: float = 8.0) -> GpuInfo:
    return GpuInfo(
        index=index, name="RTX", total_vram_gb=total, free_vram_gb=total, driver_version="1"
    )


@pytest.mark.parametrize(
    ("index", "total", "free"), [(-1, 8.0, 8.0), (0, -1.0, 0.0), (0, 8.0, -1.0)]
)
def test_gpu_info_invalid(index: int, total: float, free: float) -> None:
    with pytest.raises(InvalidDataError):
        GpuInfo(index=index, name="x", total_vram_gb=total, free_vram_gb=free, driver_version="1")


def test_best_gpu_is_the_one_with_most_vram() -> None:
    small, big = make_gpu(0, 4.0), make_gpu(1, 12.0)
    assert HardwareInfo(gpus=(small, big), cpu_count=4).best_gpu == big


def test_best_gpu_tie_keeps_first() -> None:
    first, second = make_gpu(0, 8.0), make_gpu(1, 8.0)
    assert HardwareInfo(gpus=(first, second), cpu_count=4).best_gpu == first


def test_best_gpu_none_without_gpus() -> None:
    assert HardwareInfo(gpus=(), cpu_count=4).best_gpu is None


def test_hardware_info_invalid_cpu_count() -> None:
    with pytest.raises(InvalidDataError):
        HardwareInfo(gpus=(), cpu_count=0)


def test_device_decision_valid() -> None:
    decision = DeviceDecision(device=Device.CUDA, gpu=make_gpu(), reason="ok")
    assert decision.device is Device.CUDA


def test_device_decision_rejects_auto() -> None:
    with pytest.raises(InvalidDataError):
        DeviceDecision(device=Device.AUTO, gpu=None, reason="x")


def test_device_decision_cuda_requires_gpu() -> None:
    with pytest.raises(InvalidDataError):
        DeviceDecision(device=Device.CUDA, gpu=None, reason="x")


# --- MediaInfo -----------------------------------------------------------------


def test_media_info_valid() -> None:
    track = AudioTrack(index=0, codec="aac", channels=2, sample_rate=48000, title=None)
    info = MediaInfo(duration=3.0, audio_tracks=(track,))
    assert info.audio_tracks == (track,)


def test_media_info_negative_duration() -> None:
    with pytest.raises(InvalidDataError):
        MediaInfo(duration=-1.0, audio_tracks=())


# --- Word ----------------------------------------------------------------------


def test_word_valid() -> None:
    word = Word(text="oi", start=1.0, end=1.0, probability=1.0)
    assert word.end == word.start


@pytest.mark.parametrize(
    ("start", "end", "probability"),
    [
        (-0.1, 1.0, 0.5),  # início negativo
        (2.0, 1.0, 0.5),  # fim antes do início
        (0.0, 1.0, -0.01),  # probabilidade abaixo de 0
        (0.0, 1.0, 1.01),  # probabilidade acima de 1
    ],
)
def test_word_invalid(start: float, end: float, probability: float) -> None:
    with pytest.raises(InvalidDataError):
        Word(text="oi", start=start, end=end, probability=probability)


def test_invalid_data_error_is_project_error() -> None:
    with pytest.raises(SeparadorError) as info:
        Word(text="oi", start=-1.0, end=1.0, probability=0.5)
    assert "negativo" in info.value.user_message


# --- Segment -------------------------------------------------------------------


def test_segment_valid() -> None:
    segment = Segment(text="olá", start=0.0, end=0.5, words=(make_word(),))
    assert len(segment.words) == 1


@pytest.mark.parametrize(("start", "end"), [(-1.0, 1.0), (2.0, 1.0)])
def test_segment_invalid(start: float, end: float) -> None:
    with pytest.raises(InvalidDataError):
        Segment(text="olá", start=start, end=end, words=())


# --- Transcript ----------------------------------------------------------------


def test_transcript_words_in_order() -> None:
    w1, w2, w3 = make_word("a", 0, 1), make_word("b", 1, 2), make_word("c", 3, 4)
    transcript = Transcript(
        language="pt",
        segments=(
            Segment(text="a b", start=0, end=2, words=(w1, w2)),
            Segment(text="", start=2, end=3, words=()),
            Segment(text="c", start=3, end=4, words=(w3,)),
        ),
    )
    assert transcript.words == (w1, w2, w3)


def test_transcript_without_segments_has_no_words() -> None:
    assert Transcript(language="pt", segments=()).words == ()


# --- Cue -----------------------------------------------------------------------


def test_cue_text_joins_lines() -> None:
    cue = Cue(index=1, start=0.0, end=2.0, lines=("primeira", "segunda"))
    assert cue.text == "primeira\nsegunda"


def test_cue_single_line_text() -> None:
    assert Cue(index=3, start=1.0, end=2.0, lines=("só",)).text == "só"


def test_cue_speakers() -> None:
    assert Cue(1, 0.0, 2.0, ("uma", "pessoa"), (4,)).speakers == (4,)
    assert Cue(1, 0.0, 2.0, ("- Oi.", "- Olá."), (1, 2)).speakers == (1, 2)
    with pytest.raises(InvalidDataError, match="uma linha para cada pessoa"):
        Cue(1, 0.0, 2.0, ("- Oi.",), (1, 2))


@pytest.mark.parametrize(
    ("index", "start", "end", "lines"),
    [
        (0, 0.0, 1.0, ("x",)),  # índice menor que 1
        (1, 0.0, 1.0, ()),  # sem linhas
        (1, 1.0, 1.0, ("x",)),  # fim igual ao início
        (1, 2.0, 1.0, ("x",)),  # fim antes do início
        (1, -1.0, 1.0, ("x",)),  # início negativo
    ],
)
def test_cue_invalid(index: int, start: float, end: float, lines: tuple[str, ...]) -> None:
    with pytest.raises(InvalidDataError):
        Cue(index=index, start=start, end=end, lines=lines)


# --- SubtitleRules -------------------------------------------------------------


def test_subtitle_rules_defaults() -> None:
    rules = SubtitleRules()
    assert rules.max_chars_per_line == 42
    assert rules.max_lines == 2
    assert rules.min_duration == 1.0
    assert rules.max_duration == 6.0
    assert rules.pause_split == 0.6
    assert rules.max_chars_per_second == 17.0
    assert rules.min_gap == 0.08


@pytest.mark.parametrize(
    "field_name",
    [
        "max_chars_per_line",
        "max_lines",
        "min_duration",
        "max_duration",
        "pause_split",
        "max_chars_per_second",
    ],
)
@pytest.mark.parametrize("value", [0, -1])
def test_subtitle_rules_must_be_positive(field_name: str, value: int) -> None:
    changes: dict[str, Any] = {field_name: value}
    with pytest.raises(InvalidDataError):
        SubtitleRules(**changes)


@pytest.mark.parametrize(("min_d", "max_d"), [(3.0, 3.0), (4.0, 3.0)])
def test_subtitle_rules_min_below_max(min_d: float, max_d: float) -> None:
    with pytest.raises(InvalidDataError):
        SubtitleRules(min_duration=min_d, max_duration=max_d)


def test_subtitle_rules_min_gap_cannot_be_negative() -> None:
    with pytest.raises(InvalidDataError):
        SubtitleRules(min_gap=-0.01)


def test_subtitle_rules_min_gap_can_be_zero() -> None:
    assert SubtitleRules(min_gap=0.0).min_gap == 0.0


# --- OutputSelection -----------------------------------------------------------


@pytest.mark.parametrize(
    ("voice", "background", "subtitles"),
    [(True, False, False), (False, True, False), (False, False, True), (True, True, True)],
)
def test_output_selection_valid(voice: bool, background: bool, subtitles: bool) -> None:
    OutputSelection(voice=voice, background=background, subtitles=subtitles)


def test_output_selection_requires_one() -> None:
    with pytest.raises(InvalidDataError):
        OutputSelection(voice=False, background=False, subtitles=False)


# --- JobConfig / JobResult -----------------------------------------------------


def test_job_config_defaults() -> None:
    job = JobConfig(input_path=Path("video.mp4"), output_dir=Path("saida"))
    assert job.audio_track is None
    assert job.source_language is None
    assert job.target_language is None
    assert job.precision is Precision.BALANCED
    assert job.device is Device.AUTO
    assert job.outputs == OutputSelection()
    assert job.subtitle_rules == SubtitleRules()


def test_job_config_does_not_check_files() -> None:
    JobConfig(input_path=Path("nao_existe.mkv"), output_dir=Path("nem_esta"))


def test_job_result_valid() -> None:
    result = JobResult(
        voice_path=Path("voz.wav"),
        background_path=None,
        subtitle_path=None,
        translated_subtitle_path=None,
        detected_language="pt",
        elapsed_seconds=12.5,
        output_folder=Path("saida/jogo"),
        device_used=Device.CUDA,
        warnings=(),
        step_seconds={StepName.SEPARATE: 3.0},
    )
    assert result.elapsed_seconds == 12.5
    assert result.step_seconds[StepName.SEPARATE] == 3.0


def test_exported_files() -> None:
    files = ExportedFiles(voice_path=None, background_path=None, subtitle_path=Path("a.srt"))
    assert files.subtitle_path == Path("a.srt")


# --- Modelos de IA e downloads -------------------------------------------------


@pytest.mark.parametrize(("name", "size_mb"), [("", 10), ("  ", 10), ("Demucs", 0), ("x", -1)])
def test_ai_model_invalid(name: str, size_mb: int) -> None:
    with pytest.raises(InvalidDataError):
        AiModel(name, "demucs", size_mb)


def test_model_status_rejects_negative_size() -> None:
    with pytest.raises(InvalidDataError):
        ModelStatus(AiModel("Demucs", "demucs", 84), False, -1)


@pytest.mark.parametrize(
    ("received", "total", "fraction"), [(-1, 10, 0.0), (11, 10, 1.0), (0, 0, 0.0), (5, 10, 1.1)]
)
def test_download_progress_invalid(received: int, total: int, fraction: float) -> None:
    with pytest.raises(InvalidDataError):
        DownloadProgress(AiModel("Demucs", "demucs", 84), received, total, fraction)


# --- ProgressEvent -------------------------------------------------------------


@pytest.mark.parametrize("fraction", [0.0, 0.5, 1.0])
def test_progress_event_valid(fraction: float) -> None:
    event = ProgressEvent(
        step=StepName.SEPARATE, fraction=fraction, overall=fraction / 2, message="Separando"
    )
    assert event.fraction == fraction
    assert event.overall == fraction / 2


@pytest.mark.parametrize("fraction", [-0.1, 1.1])
def test_progress_event_invalid(fraction: float) -> None:
    with pytest.raises(InvalidDataError):
        ProgressEvent(step=StepName.SEPARATE, fraction=fraction, overall=0.5, message="x")
    with pytest.raises(InvalidDataError):
        ProgressEvent(step=StepName.SEPARATE, fraction=0.5, overall=fraction, message="x")


# --- Versão fixada dos modelos ----------------------------------------------------------

SHA256 = "a" * 64
REVISION = "b" * 40


def test_model_pin_size() -> None:
    files = (ModelFile("config.json", 2, SHA256), ModelFile("model.bin", 40, SHA256))
    assert ModelPin("org/modelo", REVISION, files).size == 42


@pytest.mark.parametrize(
    ("name", "size", "sha256"),
    [("", 1, SHA256), ("a.bin", 0, SHA256), ("a.bin", 1, ""), ("a.bin", 1, "A" * 64)],
)
def test_model_file_invalid(name: str, size: int, sha256: str) -> None:
    with pytest.raises(InvalidDataError):
        ModelFile(name, size, sha256)


@pytest.mark.parametrize("revision", ["main", "v1.0", REVISION[:7], ""])
def test_model_pin_requires_the_full_commit(revision: str) -> None:
    with pytest.raises(InvalidDataError, match="Revisão inválida"):
        ModelPin("org/modelo", revision, (ModelFile("a.bin", 1, SHA256),))


def test_model_pin_requires_files() -> None:
    with pytest.raises(InvalidDataError, match="não tem arquivos"):
        ModelPin("org/modelo", REVISION, ())
