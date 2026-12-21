"""Testes das preferências do usuário (núcleo, sem Qt)."""

import json
import logging
import os
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from separador import config, preferences
from separador.errors import PreferencesError
from separador.models import Device, OutputSelection, Precision, TranslationQuality
from separador.preferences import (
    OutputMode,
    UserPreferences,
    load_preferences,
    migrate,
    preferences_from_dict,
    preferences_to_dict,
    save_preferences,
)

CUSTOM = UserPreferences(
    precision=Precision.MAX,
    device=Device.CPU,
    source_language="pt",
    target_language="ja",
    translation_quality=TranslationQuality.NATURAL,
    glossary="The Witcher 3",
    split_speakers=True,
    outputs=OutputSelection(voice=True, background=False, subtitles=True),
    max_chars_per_line=32,
    max_lines=1,
    output_mode=OutputMode.FIXED_FOLDER,
    fixed_output_dir=Path("D:/Vídeos/Saída"),
    last_open_dir=Path("D:/Gravações"),
    window_geometry="AdnQywADAAA=",
    check_updates=False,
    last_update_check=datetime(2026, 12, 20, 9, 30, tzinfo=UTC),
    ignored_version="3.5.0",
)


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / config.PREFERENCES_FILENAME


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def custom_dict() -> dict[str, Any]:
    return preferences_to_dict(CUSTOM)


# --- Ida e volta ----------------------------------------------------------------------------


def test_round_trip(path: Path) -> None:
    save_preferences(CUSTOM, path)
    assert load_preferences(path) == CUSTOM


def test_defaults_round_trip(path: Path) -> None:
    save_preferences(UserPreferences(), path)
    assert load_preferences(path) == UserPreferences()


def test_file_is_readable_indented_utf8(path: Path) -> None:
    save_preferences(CUSTOM, path)
    text = path.read_text(encoding="utf-8")
    assert '\n  "precision": "max",' in text
    assert "Vídeos" in text  # acentos gravados como texto, não como \u00ed
    assert not path.read_bytes().startswith(b"\xef\xbb\xbf")  # sem BOM
    assert json.loads(text)["schema_version"] == config.PREFERENCES_SCHEMA_VERSION


def test_file_with_bom_is_accepted(path: Path) -> None:
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps(custom_dict()).encode("utf-8"))
    assert load_preferences(path) == CUSTOM


def test_video_and_track_are_not_saved() -> None:
    keys = set(preferences_to_dict(CUSTOM))
    assert not keys & {"video", "input_path", "track", "audio_track"}


def test_default_location_is_the_app_data_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "ainda" / "não" / "existe"
    monkeypatch.setattr(config, "app_data_dir", lambda: data_dir)
    save_preferences(CUSTOM)  # cria a pasta
    assert (data_dir / "preferencias.json").is_file()
    assert load_preferences() == CUSTOM


# --- Arquivo ausente ou corrompido ------------------------------------------------------------


def test_missing_file_gives_defaults(path: Path) -> None:
    assert load_preferences(path) == UserPreferences()
    assert not path.exists()


@pytest.mark.parametrize(
    "content",
    [b'{"precision": "max",', b"[1, 2, 3]", b"\xff\xfe nao e utf-8", b""],
    ids=["json-cortado", "lista", "nao-utf8", "vazio"],
)
def test_corrupted_file_is_backed_up(
    path: Path, content: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    path.write_bytes(content)
    with caplog.at_level(logging.WARNING):
        assert load_preferences(path) == UserPreferences()
    backup = path.with_name("preferencias.json.bak")
    assert backup.read_bytes() == content
    assert not path.exists()
    assert "corrompidas" in caplog.text


def test_new_backup_replaces_the_old_one(path: Path) -> None:
    backup = path.with_name("preferencias.json.bak")
    backup.write_text("antigo", encoding="utf-8")
    path.write_text("{novo", encoding="utf-8")
    load_preferences(path)
    assert backup.read_text(encoding="utf-8") == "{novo"


def test_corrupted_file_then_save_works(path: Path) -> None:
    path.write_text("{", encoding="utf-8")
    load_preferences(path)
    save_preferences(CUSTOM, path)
    assert load_preferences(path) == CUSTOM


# --- Campos ------------------------------------------------------------------------------------


def test_unknown_keys_are_ignored(path: Path) -> None:
    write_json(path, {**custom_dict(), "tema": "claro", "janela": {"x": 1}})
    assert load_preferences(path) == CUSTOM


def test_missing_keys_get_defaults(path: Path) -> None:
    write_json(path, {"precision": "fast"})
    assert load_preferences(path) == UserPreferences(precision=Precision.FAST)


INVALID_VALUES: dict[str, list[object]] = {
    "precision": ["turbo", 3, None],
    "device": ["tpu", True],
    "source_language": ["xx", 5, ""],
    "target_language": ["xx", 5, ""],
    "translation_quality": ["ótima", 1, None],
    "glossary": [5, ["x"]],
    "split_speakers": ["sim", 1, None],
    "outputs": [
        {"voice": False, "background": False, "subtitles": False},
        {"voice": "sim"},
        [True, True, True],
    ],
    "max_chars_per_line": [9, 81, 0, -42, "42", 42.5, True, None],
    "max_lines": [0, 4, "2", 1.0, False],
    "output_mode": ["nuvem", 1],
    "fixed_output_dir": [7, "", "   ", ["D:/"]],
    "last_open_dir": [[], 3, ""],
    "window_geometry": [3, {"x": 1}],
    "check_updates": ["sim", 0, None],
    "last_update_check": ["ontem", "2026-12-20T09:30:00", 5],
    "ignored_version": ["", "v3.5.0", "três", 3],
}
CASES = [(name, value) for name, values in INVALID_VALUES.items() for value in values]


@pytest.mark.parametrize(("name", "value"), CASES, ids=[f"{n}={v!r}" for n, v in CASES])
def test_invalid_field_falls_back_alone(
    path: Path, name: str, value: object, caplog: pytest.LogCaptureFixture
) -> None:
    write_json(path, {**custom_dict(), name: value})
    with caplog.at_level(logging.WARNING):
        loaded = load_preferences(path)
    expected = custom_dict()
    expected[name] = preferences_to_dict(UserPreferences())[name]
    if name == "fixed_output_dir":  # sem a pasta, o modo fixo também volta ao padrão
        expected["output_mode"] = OutputMode.VIDEO_FOLDER.value
    assert preferences_to_dict(loaded) == expected
    assert name in caplog.text
    assert path.exists()  # valor inválido não é arquivo corrompido


def test_every_field_has_invalid_cases() -> None:
    saved = set(preferences_to_dict(UserPreferences())) - {"schema_version"}
    assert saved == set(INVALID_VALUES)


def test_limits_are_accepted() -> None:
    low_chars, high_chars = config.GUI_MAX_CHARS_RANGE
    low_lines, high_lines = config.GUI_MAX_LINES_RANGE
    for chars, lines in ((low_chars, low_lines), (high_chars, high_lines)):
        prefs = preferences_from_dict({"max_chars_per_line": chars, "max_lines": lines})
        assert (prefs.max_chars_per_line, prefs.max_lines) == (chars, lines)


def test_null_optional_fields_are_valid() -> None:
    prefs = preferences_from_dict(
        {"source_language": None, "last_open_dir": None, "window_geometry": None}
    )
    assert prefs == UserPreferences()


def test_partial_outputs_keep_the_other_defaults() -> None:
    prefs = preferences_from_dict({"outputs": {"background": False}})
    assert prefs.outputs == OutputSelection(voice=True, background=False, subtitles=True)


def test_fixed_mode_without_folder_uses_the_video_folder(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        prefs = preferences_from_dict({"output_mode": "pasta_fixa", "fixed_output_dir": None})
    assert prefs.output_mode is OutputMode.VIDEO_FOLDER
    assert "pasta fixa sem caminho" in caplog.text


# --- Migração ---------------------------------------------------------------------------------


def test_current_version_is_not_changed() -> None:
    data = custom_dict()
    assert migrate(data) == data


def test_missing_version_is_treated_as_version_1(path: Path) -> None:
    data = custom_dict()
    del data["schema_version"]
    write_json(path, data)
    assert load_preferences(path) == CUSTOM


def test_migrations_run_in_sequence() -> None:
    def v1_to_v2(data: dict[str, Any]) -> dict[str, Any]:
        renamed = dict(data)
        renamed["precisao"] = renamed.pop("precision")
        return renamed

    def v2_to_v3(data: dict[str, Any]) -> dict[str, Any]:
        renamed = dict(data)
        renamed["precision"] = renamed.pop("precisao")
        return {**renamed, "migrado": True}

    migrated = migrate(
        {"schema_version": 1, "precision": "fast"}, {1: v1_to_v2, 2: v2_to_v3}, target=3
    )
    assert migrated == {"schema_version": 3, "precision": "fast", "migrado": True}


def test_migration_starts_at_the_file_version() -> None:
    def must_not_run(data: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError("a migração 1→2 não devia rodar")

    def v2_to_v3(data: dict[str, Any]) -> dict[str, Any]:
        return {**data, "migrado": True}

    migrated = migrate({"schema_version": 2}, {1: must_not_run, 2: v2_to_v3}, target=3)
    assert migrated == {"schema_version": 3, "migrado": True}


def test_missing_migration_gives_defaults(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        migrated = migrate({"schema_version": 1, "precision": "fast"}, {}, target=2)
    assert preferences_from_dict(migrated) == UserPreferences()
    assert "sem migração" in caplog.text


def test_newer_version_keeps_the_known_fields(path: Path, caplog: pytest.LogCaptureFixture) -> None:
    write_json(path, {**custom_dict(), "schema_version": 99, "novidade": 1})
    with caplog.at_level(logging.WARNING):
        assert load_preferences(path) == CUSTOM
    assert "mais nova" in caplog.text


def test_version_1_file_gets_the_update_options(path: Path) -> None:
    """Arquivo gravado pela versão 3.3 (formato 1), antes do aviso de versão nova."""
    version_1 = {
        key: value
        for key, value in custom_dict().items()
        if key not in ("check_updates", "last_update_check", "ignored_version")
    }
    write_json(path, {**version_1, "schema_version": 1})
    loaded = load_preferences(path)
    assert loaded.check_updates is True
    assert (loaded.last_update_check, loaded.ignored_version) == (None, None)
    assert loaded.precision is CUSTOM.precision  # o resto fica como estava
    assert loaded.window_geometry == CUSTOM.window_geometry
    assert loaded.schema_version == 2
    assert preferences.MIGRATIONS[1](version_1)["check_updates"] is True
    assert config.PREFERENCES_SCHEMA_VERSION == 2


def test_last_check_keeps_its_time_zone(path: Path) -> None:
    moment = datetime(2026, 12, 20, 6, 30, tzinfo=timezone(timedelta(hours=-3)))
    save_preferences(UserPreferences(last_update_check=moment), path)
    assert load_preferences(path).last_update_check == moment


# --- Gravação atômica -------------------------------------------------------------------------


def test_failed_replace_keeps_the_old_file(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    save_preferences(CUSTOM, path)
    before = path.read_bytes()

    def broken_replace(source: object, target: object) -> None:
        raise PermissionError("arquivo em uso")

    monkeypatch.setattr(os, "replace", broken_replace)
    with pytest.raises(PreferencesError) as caught:
        save_preferences(UserPreferences(), path)
    assert caught.value.user_message == "Não foi possível salvar as preferências."
    assert "arquivo em uso" in (caught.value.detail or "")
    assert path.read_bytes() == before
    assert list(path.parent.iterdir()) == [path]  # sem temporário esquecido


def test_unwritable_folder_raises_preferences_error(tmp_path: Path) -> None:
    blocker = tmp_path / "arquivo"
    blocker.write_text("não é pasta", encoding="utf-8")
    with pytest.raises(PreferencesError):
        save_preferences(CUSTOM, blocker / "preferencias.json")


def test_file_from_before_the_translation_keeps_the_other_choices(path: Path) -> None:
    old = custom_dict()
    del old["target_language"], old["translation_quality"]
    write_json(path, old)
    loaded = load_preferences(path)
    assert loaded.target_language is None
    assert loaded.translation_quality is TranslationQuality.STANDARD
    assert loaded.source_language == CUSTOM.source_language
