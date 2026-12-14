"""Testes do registro dos motores padrão."""

from separador.engines import defaults
from separador.engines.registry import separators, transcribers
from separador.engines.separators.demucs import DemucsSeparator
from separador.engines.transcribers.faster_whisper import FasterWhisperTranscriber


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


def test_register_default_engines_is_idempotent() -> None:
    defaults.register_default_engines()
    defaults.register_default_engines()
    assert separators.names().count("demucs") == 1
    assert transcribers.names().count("faster-whisper") == 1
