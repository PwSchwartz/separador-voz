"""Testes do registro dos motores padrão."""

from separador.engines import defaults
from separador.engines.registry import separators
from separador.engines.separators.demucs import DemucsSeparator


def test_register_default_engines_registers_demucs() -> None:
    defaults.register_default_engines()
    assert "demucs" in separators.names()
    engine = separators.create("demucs")
    assert isinstance(engine, DemucsSeparator)
    assert engine.name == "demucs"


def test_register_default_engines_is_idempotent() -> None:
    defaults.register_default_engines()
    defaults.register_default_engines()
    assert separators.names().count("demucs") == 1
