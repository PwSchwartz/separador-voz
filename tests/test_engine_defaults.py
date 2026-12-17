"""Testes do registro dos motores padrão."""

from separador.engines import defaults
from separador.engines.diarizers.engine import NemotronDiarizer
from separador.engines.registry import diarizers, separators, transcribers, translators
from separador.engines.separators.demucs import DemucsSeparator
from separador.engines.transcribers.faster_whisper import FasterWhisperTranscriber
from separador.engines.translators.hy_mt import HyMtTranslator


def test_register_default_engines_registers_demucs() -> None:
    defaults.register_default_engines()
    assert "demucs" in separators.names()
    engine = separators.create("demucs")
    assert isinstance(engine, DemucsSeparator)
    assert engine.name == "demucs"


def test_register_default_engines_registers_faster_whisper() -> None:
    defaults.register_default_engines()
    assert "faster-whisper" in transcribers.names()
    engine = transcribers.create("faster-whisper")
    assert isinstance(engine, FasterWhisperTranscriber)
    assert engine.name == "faster-whisper"


def test_register_default_engines_registers_hy_mt() -> None:
    defaults.register_default_engines()
    engine = translators.create("hy-mt3")
    assert isinstance(engine, HyMtTranslator)
    assert engine.name == "hy-mt3"


def test_register_default_engines_registers_nemotron() -> None:
    defaults.register_default_engines()
    engine = diarizers.create("nemotron")
    assert isinstance(engine, NemotronDiarizer)
    assert engine.name == "nemotron"


def test_register_default_engines_is_idempotent() -> None:
    defaults.register_default_engines()
    defaults.register_default_engines()
    assert separators.names().count("demucs") == 1
    assert transcribers.names().count("faster-whisper") == 1
    assert translators.names().count("hy-mt3") == 1
    assert diarizers.names().count("nemotron") == 1
