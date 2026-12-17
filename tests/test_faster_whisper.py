"""Testes unitários do motor faster-whisper com um modelo falso (sem baixar nada)."""

import dataclasses
import logging
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from separador import config
from separador.cancellation import CancelToken
from separador.engines.base import Transcriber
from separador.engines.model_catalog import WHISPER_SOURCES
from separador.engines.transcribers import faster_whisper as fw
from separador.engines.transcribers.faster_whisper import (
    FasterWhisperTranscriber,
    WhisperModelLike,
    WhisperSegmentLike,
)
from separador.engines.transcribers.recording import FloatArray
from separador.errors import (
    HardwareError,
    ModelDownloadError,
    ProcessingCancelled,
    TranscriptionError,
)
from separador.models import Device, Precision
from tests.hub_cache import add_to_hub_cache, pin, use_temporary_models_dir

AUDIO = Path("voz.wav")


@dataclass(frozen=True)
class FakeWord:
    word: str
    start: float
    end: float
    probability: float = 0.9


@dataclass(frozen=True)
class FakeSegment:
    text: str
    start: float
    end: float
    words: Sequence[FakeWord] | None = None
    avg_logprob: float = -0.2
    compression_ratio: float = 1.2
    no_speech_prob: float = 0.01


@dataclass(frozen=True)
class FakeInfo:
    language: str = "en"
    language_probability: float = 0.98
    duration: float = 10.0


@dataclass
class FakeModel:
    """Modelo falso: devolve os segmentos dados, ou falha durante a iteração."""

    segments: list[FakeSegment]
    info: FakeInfo = field(default_factory=FakeInfo)
    error: Exception | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)

    def transcribe(
        self, audio: str | FloatArray, **options: Any
    ) -> tuple[Iterable[WhisperSegmentLike], FakeInfo]:
        self.calls.append({"audio": audio, **options})
        return self._generate(), self.info

    def _generate(self) -> Iterator[FakeSegment]:
        if self.error is not None:
            raise self.error
        yield from self.segments


class FakeFactory:
    """Fábrica de modelos falsos por dispositivo, que registra as chamadas."""

    def __init__(
        self,
        models: dict[Device, FakeModel],
        error: Exception | None = None,
        errors: dict[Device, Exception] | None = None,
    ) -> None:
        self.models = models
        self.errors = errors or {}
        if error is not None:
            self.errors = {Device.CPU: error, Device.CUDA: error}
        self.calls: list[tuple[str, Device, str]] = []

    def __call__(self, model_name: str, device: Device, compute_type: str) -> WhisperModelLike:
        self.calls.append((model_name, device, compute_type))
        if device in self.errors:
            raise self.errors[device]
        return self.models[device]


def used_device(engine: FasterWhisperTranscriber) -> Device | None:
    """Lê last_device sem o estreitamento de tipo de asserts anteriores."""
    return engine.last_device


def ignore_progress(fraction: float) -> None:
    """Callback de progresso que não faz nada."""


def sample_segments() -> list[FakeSegment]:
    return [
        FakeSegment(
            " Hello world.",
            1.0,
            3.0,
            [FakeWord(" Hello", 1.0, 1.5), FakeWord(" world.", 1.6, 3.0, 0.8)],
        ),
        FakeSegment(" Second line", 4.0, 7.5, [FakeWord(" Second", 4.0, 5.0)]),
    ]


def transcriber_with(model: FakeModel, device: Device = Device.CPU) -> FasterWhisperTranscriber:
    return FasterWhisperTranscriber(model_factory=FakeFactory({device: model}))


def run(
    engine: FasterWhisperTranscriber,
    language: str | None = None,
    device: Device = Device.CPU,
    precision: Precision = Precision.FAST,
) -> Any:
    return engine.transcribe(AUDIO, language, precision, device, ignore_progress, CancelToken())


# Verificação estática: o mypy recusa esta linha se o motor não seguir o Protocol.
_protocol_check: Transcriber = FasterWhisperTranscriber(model_factory=FakeFactory({}))


# --- compute_type e opções -----------------------------------------------------------


@pytest.mark.parametrize(("device", "expected"), [(Device.CUDA, "float16"), (Device.CPU, "int8")])
def test_compute_type_for(device: Device, expected: str) -> None:
    assert fw.compute_type_for(device) == expected


def test_compute_type_for_auto_is_invalid() -> None:
    with pytest.raises(TranscriptionError):
        fw.compute_type_for(Device.AUTO)


def test_transcribe_options_follow_config() -> None:
    options = fw.transcribe_options("pt")
    assert options == {
        "language": "pt",
        "beam_size": 5,
        "word_timestamps": True,
        "condition_on_previous_text": False,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": config.WHISPER_VAD_MIN_SILENCE_MS},
        "hotwords": None,
    }


def test_hotwords_go_inside_a_sentence() -> None:
    options = fw.transcribe_options("en", ["Geralt", "Yennefer of Vengerberg"])
    assert options["hotwords"] == "Hello, Geralt, Yennefer of Vengerberg! Are you ready? Yes."


def test_too_many_hotwords_are_left_out(caplog: pytest.LogCaptureFixture) -> None:
    names = [f"Nome{number}" for number in range(config.WHISPER_MAX_HOTWORDS + 5)]
    with caplog.at_level(logging.INFO):
        prompt = fw.hotwords_prompt(names)
    assert prompt is not None
    assert names[config.WHISPER_MAX_HOTWORDS - 1] in prompt
    assert names[config.WHISPER_MAX_HOTWORDS] not in prompt
    assert "só os 40 primeiros de 45 termos" in caplog.text


def two_pass_segments(text: str) -> list[FakeSegment]:
    words = [FakeWord(f" {word}", index, index + 1.0) for index, word in enumerate(text.split())]
    return [FakeSegment(f" {text}", 0.0, float(len(words)), words)]


class NameModel(FakeModel):
    """Responde outro texto quando recebe os nomes."""

    def transcribe(
        self, audio: str | FloatArray, **options: Any
    ) -> tuple[Iterable[WhisperSegmentLike], FakeInfo]:
        without_names = options["hotwords"] is None
        text = "Look at Gerald, the old man." if without_names else "Look at Geralt, the old guy!"
        self.segments = two_pass_segments(text)
        return super().transcribe(audio, **options)


def test_with_hotwords_only_the_names_come_from_the_second_pass() -> None:
    model = NameModel([])
    progress: list[float] = []
    transcript = transcriber_with(model).transcribe(
        AUDIO, None, Precision.FAST, Device.CPU, progress.append, CancelToken(), ["Geralt"]
    )
    assert [segment.text for segment in transcript.segments] == ["Look at Geralt, the old man."]
    assert [call["hotwords"] for call in model.calls] == [None, fw.hotwords_prompt(["Geralt"])]
    assert [call["language"] for call in model.calls] == [None, "en"]  # detectado uma vez só
    assert progress == sorted(progress)
    assert (progress[0], progress[-1]) == (0.0, 1.0)


def test_hotwords_are_kept_when_the_gpu_fails() -> None:
    gpu = FakeModel([], error=RuntimeError("CUDA failed"))
    cpu = NameModel([])
    engine = FasterWhisperTranscriber(
        model_factory=FakeFactory({Device.CUDA: gpu, Device.CPU: cpu})
    )
    transcript = engine.transcribe(
        AUDIO, None, Precision.FAST, Device.CUDA, ignore_progress, CancelToken(), ["Geralt"]
    )
    assert "Geralt" in transcript.segments[0].text
    assert engine.last_fallback_reason


@pytest.mark.parametrize(
    ("precision", "device", "expected"),
    [
        (Precision.FAST, Device.CPU, ("small", Device.CPU, "int8")),
        (Precision.BALANCED, Device.CUDA, ("medium", Device.CUDA, "float16")),
        (Precision.MAX, Device.CUDA, ("large-v3", Device.CUDA, "float16")),
    ],
)
def test_model_and_compute_type_chosen_by_precision_and_device(
    precision: Precision, device: Device, expected: tuple[str, Device, str]
) -> None:
    factory = FakeFactory({device: FakeModel(sample_segments())})
    run(FasterWhisperTranscriber(model_factory=factory), device=device, precision=precision)
    assert factory.calls == [expected]


# --- Conversão para Segment/Word ------------------------------------------------------


def test_conversion_strips_spaces_and_keeps_times() -> None:
    transcript = run(transcriber_with(FakeModel(sample_segments())))
    first = transcript.segments[0]
    assert first.text == "Hello world."
    assert (first.start, first.end) == (1.0, 3.0)
    assert [w.text for w in first.words] == ["Hello", "world."]
    assert first.words[1].probability == 0.8
    assert [w.text for w in transcript.words] == ["Hello", "world.", "Second"]


def test_conversion_sanitizes_times_and_skips_empty() -> None:
    raw = FakeSegment(
        "  ",
        0.0,
        1.0,
        [FakeWord(" ", 0.0, 0.1)],
    )
    assert fw.to_segment(raw) is None
    assert fw.to_word(FakeWord("  ", 0.0, 0.1)) is None
    word = fw.to_word(FakeWord(" oi", -0.02, -0.05, 1.0000001))
    assert word is not None
    assert (word.start, word.end, word.probability) == (0.0, 0.0, 1.0)
    segment = fw.to_segment(FakeSegment(" oi", 2.0, 1.9, None))
    assert segment is not None
    assert (segment.start, segment.end, segment.words) == (2.0, 2.0, ())


def test_segment_without_word_timestamps() -> None:
    transcript = run(transcriber_with(FakeModel([FakeSegment(" Sem palavras", 0.0, 1.0)])))
    assert transcript.segments[0].words == ()


# --- Idioma ----------------------------------------------------------------------------


def test_detected_language_when_none_given() -> None:
    model = FakeModel(sample_segments(), FakeInfo(language="ja"))
    transcript = run(transcriber_with(model), language=None)
    assert transcript.language == "ja"
    assert model.calls[0]["language"] is None


def test_given_language_is_kept() -> None:
    model = FakeModel(sample_segments(), FakeInfo(language="en"))
    transcript = run(transcriber_with(model), language="pt")
    assert transcript.language == "pt"
    assert model.calls[0]["language"] == "pt"


# --- Progresso e cancelamento --------------------------------------------------------


@pytest.mark.parametrize(
    ("end", "duration", "expected"), [(5.0, 10.0, 0.5), (12.0, 10.0, 1.0), (3.0, 0.0, 0.0)]
)
def test_progress_fraction(end: float, duration: float, expected: float) -> None:
    assert fw.progress_fraction(end, duration) == expected


def test_progress_reports_segment_end_over_duration() -> None:
    progress: list[float] = []
    engine = transcriber_with(FakeModel(sample_segments()))
    engine.transcribe(AUDIO, None, Precision.FAST, Device.CPU, progress.append, CancelToken())
    assert progress == [0.0, 0.3, 0.75, 1.0]


def test_cancel_is_checked_at_each_segment() -> None:
    token = CancelToken()
    seen: list[float] = []

    def cancel_after_first_segment(fraction: float) -> None:
        seen.append(fraction)
        if fraction > 0:
            token.cancel()

    engine = transcriber_with(FakeModel(sample_segments()))
    with pytest.raises(ProcessingCancelled):
        engine.transcribe(
            AUDIO, None, Precision.FAST, Device.CPU, cancel_after_first_segment, token
        )
    assert seen == [0.0, 0.3]


def test_cancel_before_start_does_not_load_model() -> None:
    factory = FakeFactory({Device.CPU: FakeModel(sample_segments())})
    token = CancelToken()
    token.cancel()
    with pytest.raises(ProcessingCancelled):
        FasterWhisperTranscriber(model_factory=factory).transcribe(
            AUDIO, None, Precision.FAST, Device.CPU, ignore_progress, token
        )
    assert factory.calls == []


# --- Filtro de alucinações ----------------------------------------------------------


def good(text: str, start: float = 0.0) -> FakeSegment:
    return FakeSegment(text, start, start + 1.0)


def test_filter_keeps_normal_segments() -> None:
    segments = [good(" one"), good(" two", 1.0)]
    assert fw.filter_hallucinations(segments) == segments


def test_filter_removes_silence_with_low_confidence(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO")
    silent = FakeSegment(" Thanks for watching!", 5.0, 6.0, no_speech_prob=0.9, avg_logprob=-1.5)
    assert fw.filter_hallucinations([good(" real"), silent]) == [good(" real")]
    assert "sem fala" in caplog.text
    assert "Thanks for watching!" in caplog.text


@pytest.mark.parametrize(
    ("no_speech", "logprob"),
    [(0.9, -0.5), (0.3, -1.5)],
    ids=["sem-fala-mas-confiante", "pouco-confiante-mas-com-fala"],
)
def test_filter_needs_both_silence_conditions(no_speech: float, logprob: float) -> None:
    segment = FakeSegment(" ok", 0.0, 1.0, no_speech_prob=no_speech, avg_logprob=logprob)
    assert fw.filter_hallucinations([segment]) == [segment]


def test_filter_removes_high_compression_ratio(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO")
    loop = FakeSegment(" la la la la la la la la", 0.0, 5.0, compression_ratio=3.1)
    assert fw.filter_hallucinations([loop]) == []
    assert "repetitivo" in caplog.text


def test_filter_removes_identical_consecutive_repetitions(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO")
    segments = [good(" Subscribe!"), good(" subscribe", 1.0), good(" Other", 2.0)]
    assert fw.filter_hallucinations(segments) == [segments[0], segments[2]]
    assert "repetição" in caplog.text


def test_filter_keeps_non_consecutive_repetitions() -> None:
    segments = [good(" yes"), good(" no", 1.0), good(" yes", 2.0)]
    assert fw.filter_hallucinations(segments) == segments


def test_transcript_applies_filter() -> None:
    segments = [*sample_segments(), FakeSegment(" junk", 8.0, 9.0, compression_ratio=5.0)]
    transcript = run(transcriber_with(FakeModel(segments)))
    assert [s.text for s in transcript.segments] == ["Hello world.", "Second line"]


# --- Trechos ouvidos de novo ----------------------------------------------------------

PLAIN = "i see i'll do that wait take this with you " + "we should go now " * 3
PUNCTUATED = "I see. I'll do that. Wait, take this with you. " + "We should go now. " * 3


class AgainModel(FakeModel):
    """O áudio inteiro sai de um jeito; um trecho (amostras, e não um arquivo), de outro."""

    def __init__(self, whole: list[FakeSegment], again: str, error: Exception | None = None):
        super().__init__(whole)
        self.whole, self.again, self.again_error = whole, again, error

    def transcribe(
        self, audio: str | FloatArray, **options: Any
    ) -> tuple[Iterable[WhisperSegmentLike], FakeInfo]:
        whole = isinstance(audio, str)
        self.error = None if whole else self.again_error
        self.segments = self.whole if whole else two_pass_segments(self.again)
        return super().transcribe(audio, **options)


def silence(path: Path) -> FloatArray:
    return np.zeros(100 * 16000, np.float32)


def after(text: str, start: float) -> FakeSegment:
    """Um segmento com uma palavra por segundo a partir de `start`."""
    words = [
        FakeWord(f" {word}", start + i, start + i + 1.0) for i, word in enumerate(text.split())
    ]
    return FakeSegment(f" {text}", start, start + len(words), words)


def test_plain_passage_is_heard_again_with_the_punctuated_text_as_context() -> None:
    model = AgainModel([after("My child, you are pale.", 0.0), after(PLAIN, 10.0)], PUNCTUATED)
    engine = FasterWhisperTranscriber(FakeFactory({Device.CPU: model}), silence)
    transcript = run(engine)
    assert [s.text for s in transcript.segments] == ["My child, you are pale.", PUNCTUATED.strip()]
    again = model.calls[1]
    assert again["initial_prompt"] == "My child, you are pale."
    assert again["condition_on_previous_text"] is True
    assert again["language"] == "en"
    count = len(PLAIN.split())
    seconds = len(again["audio"]) / 16000
    assert seconds == pytest.approx(count + 2 * config.WHISPER_RELISTEN_MARGIN_SECONDS, abs=0.01)


def test_stray_word_is_heard_again_without_voice_detection() -> None:
    words = [FakeWord(" My", 1.0, 1.6), FakeWord(" child,", 60.0, 60.5), FakeWord(" hi.", 60.5, 61)]
    model = AgainModel([FakeSegment(" My child, hi.", 1.0, 61.0, words)], "My child, hi.")
    engine = FasterWhisperTranscriber(FakeFactory({Device.CPU: model}), silence)
    transcript = run(engine)
    assert [w.start for w in transcript.words] == [59.6, 60.0, 60.5]
    assert transcript.segments[0].start == 59.6
    assert [call["vad_filter"] for call in model.calls] == [True, False]


def test_audio_is_not_read_when_nothing_needs_a_second_look() -> None:
    def must_not_read(path: Path) -> FloatArray:
        raise AssertionError("o áudio não deveria ser lido")

    model = FakeModel(sample_segments())
    run(FasterWhisperTranscriber(FakeFactory({Device.CPU: model}), must_not_read))
    assert len(model.calls) == 1


def test_names_are_merged_into_the_corrected_transcript() -> None:
    model = AgainModel([after(PLAIN, 10.0)], PUNCTUATED)
    engine = FasterWhisperTranscriber(FakeFactory({Device.CPU: model}), silence)
    transcript = engine.transcribe(
        AUDIO, None, Precision.FAST, Device.CPU, ignore_progress, CancelToken(), ["Geralt"]
    )
    assert transcript.segments[0].text == PUNCTUATED.strip()
    assert [call["hotwords"] is None for call in model.calls] == [True, True, False]


def test_gpu_failure_in_the_second_look_redoes_everything_on_cpu() -> None:
    failure = RuntimeError("CUDA failed with error out of memory")
    gpu = AgainModel([after(PLAIN, 10.0)], "", failure)
    cpu = AgainModel([after(PLAIN, 10.0)], PUNCTUATED)
    engine = FasterWhisperTranscriber(FakeFactory({Device.CUDA: gpu, Device.CPU: cpu}), silence)
    assert run(engine, device=Device.CUDA).segments[0].text == PUNCTUATED.strip()
    assert engine.last_device is Device.CPU


def test_cancel_is_checked_before_the_second_look() -> None:
    token = CancelToken()

    def cancel_at_the_end(fraction: float) -> None:
        if fraction == 1.0:
            token.cancel()

    model = AgainModel([after(PLAIN, 10.0)], PUNCTUATED)
    engine = FasterWhisperTranscriber(FakeFactory({Device.CPU: model}), silence)
    with pytest.raises(ProcessingCancelled):
        engine.transcribe(AUDIO, None, Precision.FAST, Device.CPU, cancel_at_the_end, token)
    assert len(model.calls) == 1


# --- Falhas da GPU, volta para a CPU e erros ---------------------------------------------

GPU_RUN_FAILURES = [
    pytest.param(RuntimeError("CUDA failed with error out of memory"), id="oom"),
    pytest.param(RuntimeError("Library cublas64_12.dll is not found"), id="dll"),
    pytest.param(RuntimeError("CUDA failed with error initialization error"), id="init"),
]


@pytest.mark.parametrize("failure", GPU_RUN_FAILURES)
def test_gpu_failure_while_running_redoes_everything_on_cpu(
    failure: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    gpu_model = FakeModel([], error=failure)
    cpu_model = FakeModel(sample_segments())
    factory = FakeFactory({Device.CUDA: gpu_model, Device.CPU: cpu_model})
    engine = FasterWhisperTranscriber(model_factory=factory)

    transcript = run(engine, device=Device.CUDA)

    assert [s.text for s in transcript.segments] == ["Hello world.", "Second line"]
    assert factory.calls == [("small", Device.CUDA, "float16"), ("small", Device.CPU, "int8")]
    assert len(cpu_model.calls) == 1
    assert engine.last_device is Device.CPU
    assert engine.last_fallback_reason is not None
    assert "CPU" in engine.last_fallback_reason
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert str(failure) in warnings[0]
    # O modelo da GPU foi descartado: uma nova transcrição em CUDA o recarrega.
    gpu_model.error = None
    run(engine, device=Device.CUDA)
    assert factory.calls[-1] == ("small", Device.CUDA, "float16")
    assert used_device(engine) is Device.CUDA
    assert engine.last_fallback_reason is None


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (RuntimeError("CUDA driver version is insufficient"), "a GPU apresentou um erro"),
        (HardwareError("Bibliotecas ausentes.", "cublas64_12.dll"), "faltam bibliotecas de GPU"),
        (RuntimeError("CUDA failed with error out of memory"), "faltou memória na GPU"),
    ],
    ids=["driver", "dll-ausente", "oom-ao-carregar"],
)
def test_gpu_failure_while_loading_falls_back_to_cpu(failure: Exception, expected: str) -> None:
    factory = FakeFactory({Device.CPU: FakeModel(sample_segments())}, errors={Device.CUDA: failure})
    engine = FasterWhisperTranscriber(model_factory=factory)
    transcript = run(engine, device=Device.CUDA)
    assert transcript.segments
    assert [call[1] for call in factory.calls] == [Device.CUDA, Device.CPU]
    assert engine.last_device is Device.CPU
    assert engine.last_fallback_reason is not None
    assert expected in engine.last_fallback_reason


def test_cancel_during_gpu_run_does_not_fall_back() -> None:
    token = CancelToken()

    def cancel_after_first_segment(fraction: float) -> None:
        if fraction > 0:
            token.cancel()

    factory = FakeFactory(
        {Device.CUDA: FakeModel(sample_segments()), Device.CPU: FakeModel(sample_segments())}
    )
    engine = FasterWhisperTranscriber(model_factory=factory)
    with pytest.raises(ProcessingCancelled):
        engine.transcribe(
            AUDIO, None, Precision.FAST, Device.CUDA, cancel_after_first_segment, token
        )
    assert [call[1] for call in factory.calls] == [Device.CUDA]
    assert engine.last_fallback_reason is None


def test_success_on_gpu_reports_cuda() -> None:
    engine = transcriber_with(FakeModel(sample_segments()), device=Device.CUDA)
    run(engine, device=Device.CUDA)
    assert engine.last_device is Device.CUDA
    assert engine.last_fallback_reason is None


def test_failure_on_cpu_is_an_error() -> None:
    model = FakeModel([], error=RuntimeError("out of memory"))
    engine = transcriber_with(model)
    with pytest.raises(TranscriptionError):
        run(engine)
    assert engine.last_device is Device.CPU


def test_gpu_and_cpu_failing_is_an_error() -> None:
    factory = FakeFactory(
        {Device.CPU: FakeModel([], error=ValueError("arquivo inválido"))},
        errors={Device.CUDA: RuntimeError("CUDA error")},
    )
    with pytest.raises(TranscriptionError) as info:
        run(FasterWhisperTranscriber(model_factory=factory), device=Device.CUDA)
    assert info.value.detail == "ValueError: arquivo inválido"


def test_model_failure_becomes_transcription_error() -> None:
    model = FakeModel([], error=ValueError("arquivo inválido"))
    with pytest.raises(TranscriptionError) as info:
        run(transcriber_with(model))
    assert info.value.user_message == "Não foi possível transcrever o áudio."
    assert info.value.detail == "ValueError: arquivo inválido"


def test_model_load_failure_suggests_a_new_download() -> None:
    factory = FakeFactory({}, error=OSError("sem conexão"))
    with pytest.raises(TranscriptionError) as info:
        run(FasterWhisperTranscriber(model_factory=factory))
    assert "baixe-os de novo" in info.value.user_message
    assert info.value.detail == "OSError: sem conexão"


# --- Cache de modelos e dispositivo AUTO ------------------------------------------------


def test_model_cached_per_model_and_device() -> None:
    factory = FakeFactory(
        {Device.CPU: FakeModel(sample_segments()), Device.CUDA: FakeModel(sample_segments())}
    )
    engine = FasterWhisperTranscriber(model_factory=factory)
    assert factory.calls == []  # lazy: nada é carregado ao criar o motor
    run(engine)
    run(engine)
    run(engine, precision=Precision.BALANCED)
    run(engine, device=Device.CUDA)
    assert factory.calls == [
        ("small", Device.CPU, "int8"),
        ("medium", Device.CPU, "int8"),
        ("small", Device.CUDA, "float16"),
    ]


@pytest.mark.parametrize(("count", "expected"), [(1, Device.CUDA), (0, Device.CPU)])
def test_auto_device_uses_ctranslate2_cuda_count(
    count: int, expected: Device, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fw, "_cuda_device_count", lambda: count)
    factory = FakeFactory({expected: FakeModel(sample_segments())})
    run(FasterWhisperTranscriber(model_factory=factory), device=Device.AUTO)
    assert factory.calls[0][1] is expected


# --- release ---------------------------------------------------------------------------


def test_release_discards_models_and_next_call_reloads() -> None:
    factory = FakeFactory({Device.CPU: FakeModel(sample_segments())})
    engine = FasterWhisperTranscriber(model_factory=factory)
    engine.release()  # antes de qualquer uso: nada a fazer
    run(engine)
    run(engine)
    assert len(factory.calls) == 1  # modelo reaproveitado entre chamadas
    engine.release()
    engine.release()  # chamar de novo não dá erro
    run(engine)
    assert len(factory.calls) == 2


# --- Modelo fixado ----------------------------------------------------------------------


@pytest.mark.parametrize("device", [Device.CUDA, Device.CPU])
def test_missing_model_is_a_clear_error_without_cpu_retry(device: Device) -> None:
    missing = ModelDownloadError("O modelo Whisper medium não está completo no disco.")
    factory = FakeFactory({Device.CPU: FakeModel(sample_segments())}, errors={device: missing})
    engine = FasterWhisperTranscriber(model_factory=factory)
    with pytest.raises(ModelDownloadError) as info:
        run(engine, device=device, precision=Precision.BALANCED)
    assert info.value is missing
    assert [call[1] for call in factory.calls] == [device]  # a CPU não resolveria
    assert engine.last_fallback_reason is None


def test_model_comes_from_the_pinned_revision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_temporary_models_dir(monkeypatch, tmp_path)
    files = {"config.json": b"{}", "tokenizer.json": b"{}", "model.bin": b"pesos"}
    pinned = pin(config.WHISPER_PINS[Precision.FAST].repo_id, files)
    source = dataclasses.replace(WHISPER_SOURCES["small"], pin=pinned)
    monkeypatch.setitem(WHISPER_SOURCES, "small", source)
    loaded: list[str] = []

    def fake_model(path: str, **options: object) -> FakeModel:
        loaded.append(path)
        return FakeModel([])

    monkeypatch.setattr("faster_whisper.WhisperModel", fake_model)
    with pytest.raises(ModelDownloadError, match="Whisper small não está completo no disco"):
        fw.load_whisper_model("small", Device.CPU, "int8")
    assert loaded == []
    folder = add_to_hub_cache(pinned, files)
    fw.load_whisper_model("small", Device.CPU, "int8")
    assert loaded == [str(folder)]  # uma pasta: a biblioteca não escolhe a versão
