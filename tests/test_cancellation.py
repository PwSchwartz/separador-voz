"""Testes do CancelToken e do respeito dos motores falsos ao cancelamento."""

import threading
from pathlib import Path

import pytest

from separador.cancellation import CancelToken
from separador.errors import ProcessingCancelled
from separador.models import Device, Precision, TranslationQuality
from tests.fakes import FakeSeparator, FakeTranscriber, FakeTranslator


def ignore_progress(fraction: float) -> None:
    """Callback de progresso que não faz nada."""


def test_new_token_is_not_cancelled() -> None:
    token = CancelToken()
    assert not token.is_cancelled
    token.raise_if_cancelled()


def test_cancel_sets_flag_and_raises() -> None:
    token = CancelToken()
    token.cancel()
    assert token.is_cancelled
    with pytest.raises(ProcessingCancelled) as info:
        token.raise_if_cancelled()
    assert info.value.user_message == "Processamento cancelado pelo usuário."


def test_cancel_is_idempotent() -> None:
    token = CancelToken()
    token.cancel()
    token.cancel()
    assert token.is_cancelled


def test_cancel_from_another_thread() -> None:
    token = CancelToken()
    thread = threading.Thread(target=token.cancel)
    thread.start()
    thread.join()
    assert token.is_cancelled


def test_fake_separator_creates_files_and_reports_progress(tmp_path: Path) -> None:
    progress: list[float] = []
    result = FakeSeparator().separate(
        tmp_path / "audio.wav", tmp_path, Device.CPU, progress.append, CancelToken()
    )
    assert result.voice_path.exists()
    assert result.background_path.exists()
    assert progress == [0.0, 0.5, 1.0]


def test_fake_separator_respects_cancel(tmp_path: Path) -> None:
    token = CancelToken()
    token.cancel()
    with pytest.raises(ProcessingCancelled):
        FakeSeparator().separate(tmp_path / "a.wav", tmp_path, Device.CPU, ignore_progress, token)
    assert not any(tmp_path.iterdir())


def test_fake_transcriber_uses_given_language(tmp_path: Path) -> None:
    transcript = FakeTranscriber().transcribe(
        tmp_path / "voz.wav", "en", Precision.FAST, Device.CPU, ignore_progress, CancelToken()
    )
    assert transcript.language == "en"
    assert [w.text for w in transcript.words] == ["olá", "mundo"]


def test_fake_transcriber_respects_cancel(tmp_path: Path) -> None:
    token = CancelToken()
    token.cancel()
    with pytest.raises(ProcessingCancelled):
        FakeTranscriber().transcribe(
            tmp_path / "voz.wav", None, Precision.FAST, Device.CPU, ignore_progress, token
        )


def test_fake_translator_keeps_count_and_order() -> None:
    result = FakeTranslator().translate(
        ["um", "dois"], "pt", "en", TranslationQuality.STANDARD, Device.CPU, ignore_progress,
        CancelToken(),
    )  # fmt: skip
    assert result == ["[en] um", "[en] dois"]


def test_fake_translator_respects_cancel() -> None:
    token = CancelToken()
    token.cancel()
    with pytest.raises(ProcessingCancelled):
        FakeTranslator().translate(
            ["um"], "pt", "en", TranslationQuality.STANDARD, Device.CPU, ignore_progress, token
        )
