"""Testes das etapas finas de steps/ (exportação e montagem de legendas)."""

import logging
import os
from pathlib import Path

import pytest

from separador import config
from separador.errors import ExportError
from separador.models import (
    Cue,
    OutputSelection,
    SeparationResult,
    SubtitleRules,
    Transcript,
)
from separador.steps.build_subtitles import run_build_subtitles
from separador.steps.export import run_export
from separador.subtitles.srt import read_srt

CUES = [Cue(index=1, start=0.0, end=1.0, lines=("ação",))]


def separation_in(work_dir: Path) -> SeparationResult:
    work_dir.mkdir()
    voice, background = work_dir / config.OUTPUT_VOICE, work_dir / config.OUTPUT_BACKGROUND
    voice.write_bytes(b"voz")
    background.write_bytes(b"fundo")
    return SeparationResult(voice_path=voice, background_path=background)


def test_export_moves_only_selected_files(tmp_path: Path) -> None:
    separation = separation_in(tmp_path / ".trabalho")
    files = run_export(separation, CUES, tmp_path, OutputSelection(True, False, True))
    assert files.voice_path == tmp_path / "voz.wav"
    assert files.voice_path.read_bytes() == b"voz"
    assert not separation.voice_path.exists()  # movido, não copiado
    assert files.background_path is None
    assert separation.background_path.exists()  # fica na pasta de trabalho
    assert files.subtitle_path == tmp_path / "legenda.srt"
    assert read_srt(files.subtitle_path) == CUES


def test_export_without_cues_writes_no_subtitle(tmp_path: Path) -> None:
    separation = separation_in(tmp_path / ".trabalho")
    files = run_export(separation, None, tmp_path, OutputSelection())
    assert files.subtitle_path is None
    assert not (tmp_path / "legenda.srt").exists()


def test_export_replaces_existing_files(tmp_path: Path) -> None:
    (tmp_path / "voz.wav").write_bytes(b"antigo")
    separation = separation_in(tmp_path / ".trabalho")
    run_export(separation, CUES, tmp_path, OutputSelection())
    assert (tmp_path / "voz.wav").read_bytes() == b"voz"


def test_export_failure_raises_export_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    separation = separation_in(tmp_path / ".trabalho")

    def locked(source: object, target: object) -> None:
        raise PermissionError("arquivo em uso")

    monkeypatch.setattr(os, "replace", locked)
    with pytest.raises(ExportError, match="outro programa"):
        run_export(separation, None, tmp_path, OutputSelection(True, False, False))


def test_build_subtitles_warns_when_nothing_was_said(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="separador.steps.build_subtitles"):
        assert run_build_subtitles(Transcript("pt", ()), SubtitleRules()) == []
    assert "vazia" in caplog.text
