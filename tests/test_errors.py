"""Testes da hierarquia de exceções."""

import pytest

from separador import errors
from separador.errors import SeparadorError

SUBCLASSES = [
    errors.InvalidDataError,
    errors.InvalidInputError,
    errors.FFmpegNotFoundError,
    errors.AudioExtractionError,
    errors.SeparationError,
    errors.TranscriptionError,
    errors.SubtitleError,
    errors.ExportError,
    errors.TranslationError,
    errors.HardwareError,
    errors.ModelDownloadError,
    errors.ProcessingCancelled,
]


def test_base_keeps_user_message_and_detail() -> None:
    error = SeparadorError("Falhou.", detail="código 1")
    assert error.user_message == "Falhou."
    assert error.detail == "código 1"
    assert isinstance(error, Exception)


def test_detail_is_optional() -> None:
    error = SeparadorError("Falhou.")
    assert error.detail is None
    assert str(error) == "Falhou."


def test_str_includes_detail() -> None:
    assert str(SeparadorError("Falhou.", "código 1")) == "Falhou. (código 1)"


@pytest.mark.parametrize("cls", SUBCLASSES)
def test_subclasses_inherit_from_base(cls: type[SeparadorError]) -> None:
    assert issubclass(cls, SeparadorError)
    with pytest.raises(SeparadorError) as info:
        raise cls("Mensagem.", "técnico")
    assert info.value.user_message == "Mensagem."
    assert info.value.detail == "técnico"
