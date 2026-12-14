"""Testes do registro de motores."""

import pytest

from separador.engines import registry
from separador.engines.base import Separator
from separador.engines.registry import EngineRegistry
from separador.errors import SeparadorError
from tests.fakes import FakeSeparator


def test_register_and_create() -> None:
    engines: EngineRegistry[Separator] = EngineRegistry("separação")
    engines.register("fake", FakeSeparator)
    engine = engines.create("fake")
    assert isinstance(engine, FakeSeparator)


def test_create_returns_new_instance_each_time() -> None:
    engines: EngineRegistry[Separator] = EngineRegistry("separação")
    engines.register("fake", FakeSeparator)
    assert engines.create("fake") is not engines.create("fake")


def test_names_in_registration_order() -> None:
    engines: EngineRegistry[Separator] = EngineRegistry("separação")
    assert engines.names() == ()
    engines.register("b", FakeSeparator)
    engines.register("a", FakeSeparator)
    assert engines.names() == ("b", "a")


def test_duplicate_name_raises() -> None:
    engines: EngineRegistry[Separator] = EngineRegistry("separação")
    engines.register("fake", FakeSeparator)
    with pytest.raises(SeparadorError) as info:
        engines.register("fake", FakeSeparator)
    assert "fake" in info.value.user_message
    assert "Já existe" in info.value.user_message


def test_unknown_name_raises_and_lists_available() -> None:
    engines: EngineRegistry[Separator] = EngineRegistry("separação")
    engines.register("fake", FakeSeparator)
    with pytest.raises(SeparadorError) as info:
        engines.create("demucs")
    assert "demucs" in info.value.user_message
    assert "fake" in info.value.user_message


def test_unknown_name_in_empty_registry() -> None:
    engines: EngineRegistry[Separator] = EngineRegistry("separação")
    with pytest.raises(SeparadorError) as info:
        engines.create("demucs")
    assert "nenhum" in info.value.user_message


def test_global_registries_exist() -> None:
    assert isinstance(registry.separators, EngineRegistry)
    assert isinstance(registry.transcribers, EngineRegistry)
    assert isinstance(registry.translators, EngineRegistry)
