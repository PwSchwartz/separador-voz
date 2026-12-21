"""Comandos `separador falantes` e `separador refazer`, com o trabalho salvo numa pasta."""

from pathlib import Path

import pytest

from separador import cli, config
from separador.cancellation import CancelToken
from separador.errors import ProcessingCancelled, SeparadorError
from separador.models import (
    Device,
    ProgressCallback,
    ProgressEvent,
    RebuildResult,
    SavedJob,
    SpeakerChoices,
    StepName,
)
from separador.saved_jobs import save_job, saved_job_dir, saved_job_path
from tests.speaker_samples import anonymous, spoken
from tests.test_cli import invoke, isolated_cli  # noqa: F401 - fixture automática

FILM = spoken(
    (1, "Look, Celia, we have to follow our passions."),
    (2, "You're a jerk, Tom."),
    (3, "Captain, the robots are coming."),
    (1, "Then we fight."),
    (4, "Thom!"),
)


class FakeRebuilder:
    """Refaz de mentira: "falha" e "cancela" em `mode` escolhem o desfecho."""

    def __init__(self) -> None:
        self.calls: list[tuple[Path, SpeakerChoices]] = []
        self.mode = "ok"

    def run(
        self,
        output_folder: Path,
        choices: SpeakerChoices,
        on_progress: ProgressCallback,
        cancel: CancelToken,
    ) -> RebuildResult:
        self.calls.append((output_folder, choices))
        on_progress(ProgressEvent(StepName.BUILD_SUBTITLES, 0.5, 0.5, "Montando as legendas…"))
        if self.mode == "falha":
            raise SeparadorError("Não foi possível gravar a legenda.", "detalhe")
        if self.mode == "cancela":
            raise ProcessingCancelled("Cancelado.")
        translated = output_folder / "legenda.pt.srt"
        return RebuildResult(
            output_folder / "legenda.srt", translated, 12, 1.5, Device.CPU, ("aviso de teste",)
        )


@pytest.fixture
def rebuilder(monkeypatch: pytest.MonkeyPatch) -> FakeRebuilder:
    fake = FakeRebuilder()
    monkeypatch.setattr(cli, "subtitle_rebuilder_factory", lambda: fake)
    return fake


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    output = tmp_path / "Tears of Steel"
    output.mkdir()
    choices = SpeakerChoices(merged={3: 1}, excluded=frozenset({2}), names={1: "Thom"})
    save_job(output, SavedJob("tears_of_steel.mov", FILM, choices=choices))
    return output


# --- falantes --------------------------------------------------------------------------------


def test_speakers_lists_each_person_with_the_saved_choices(folder: Path) -> None:
    result = invoke("falantes", folder)
    assert result.exit_code == config.EXIT_OK, result.output
    rows = [line for line in result.output.splitlines() if line.strip().startswith("│")]
    cells = [[cell.strip() for cell in row.strip("│ ").split("│")] for row in rows]
    assert [row[:4] for row in cells[1:]] == [
        ["1", "Thom", "sim", "—"],
        ["2", "—", "não", "—"],
        ["3", "Thom", "sim", "1"],
        ["4", "—", "sim", "—"],
    ]
    assert [row[5] for row in cells[1:]] == ["2", "1", "1", "1"]
    assert "tears_of_steel.mov" in result.output


@pytest.mark.parametrize("which", [".separador", ".separador/trabalho.json"])
def test_speakers_accepts_the_hidden_folder_or_the_file(folder: Path, which: str) -> None:
    assert invoke("falantes", folder / which).exit_code == config.EXIT_OK


def test_speakers_of_a_job_without_the_split(tmp_path: Path) -> None:
    save_job(tmp_path, SavedJob("video.mp4", anonymous(FILM)))
    result = invoke("falantes", tmp_path)
    assert result.exit_code == config.EXIT_OK
    assert "sem separar as falas por pessoa" in result.output


def test_speakers_without_a_job(tmp_path: Path) -> None:
    result = invoke("falantes", tmp_path)
    assert result.exit_code == config.EXIT_ERROR
    assert "Não há um trabalho salvo" in result.output


def test_speakers_of_a_damaged_job(folder: Path) -> None:
    saved_job_path(folder).write_text("{", encoding="utf-8")
    result = invoke("falantes", folder)
    assert result.exit_code == config.EXIT_ERROR
    assert "danificado" in result.output


# --- refazer ---------------------------------------------------------------------------------


def test_rebuild_with_every_option(folder: Path, rebuilder: FakeRebuilder) -> None:
    result = invoke(
        "refazer", folder,
        "--excluir", "2",
        "--juntar", "3+1",
        "--juntar", "4+3",
        "--nome", "1=Thom",
        "--nome", "2=  Celia ",
        "--mostrar-nomes",
    )  # fmt: skip
    assert result.exit_code == config.EXIT_OK, result.output
    assert rebuilder.calls == [
        (
            folder,
            SpeakerChoices(
                merged={3: 1, 4: 1},
                excluded=frozenset({2}),
                names={1: "Thom", 2: "Celia"},
                show_names=True,
            ),
        )
    ]
    assert "legenda.srt, legenda.pt.srt" in result.output
    assert "Aviso: aviso de teste" in result.output


def test_rebuild_without_options_starts_from_scratch(
    folder: Path, rebuilder: FakeRebuilder
) -> None:
    """Os comandos dependem só do que se pede: as escolhas guardadas não valem."""
    assert invoke("refazer", folder).exit_code == config.EXIT_OK
    assert rebuilder.calls == [(folder, SpeakerChoices())]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (("--excluir", "9"), "“9” não é uma das pessoas deste vídeo (1, 2, 3, 4)"),
        (("--excluir", "um"), "“um” não é uma das pessoas"),
        (("--juntar", "3"), "diga duas pessoas ou mais"),
        (("--juntar", "3+3"), "diga duas pessoas ou mais"),
        (("--nome", "Thom"), "use o formato N=NOME"),
        (("--nome", "1="), "use o formato N=NOME"),
        (("--nome", "7=Thom"), "“7” não é uma das pessoas"),
    ],
)
def test_rebuild_refuses_wrong_choices(
    folder: Path, rebuilder: FakeRebuilder, options: tuple[str, ...], message: str
) -> None:
    result = invoke("refazer", folder, *options)
    assert result.exit_code == config.EXIT_ERROR
    assert message in " ".join(result.output.split())
    assert rebuilder.calls == []


def test_rebuild_choices_need_the_split(tmp_path: Path, rebuilder: FakeRebuilder) -> None:
    save_job(tmp_path, SavedJob("video.mp4", anonymous(FILM)))
    assert invoke("refazer", tmp_path).exit_code == config.EXIT_OK  # só as regras de legenda
    result = invoke("refazer", tmp_path, "--mostrar-nomes")
    assert result.exit_code == config.EXIT_ERROR
    assert "sem separar as falas por pessoa" in result.output


@pytest.mark.parametrize(
    ("mode", "code", "message"),
    [
        ("falha", config.EXIT_ERROR, "Erro: Não foi possível gravar a legenda."),
        ("cancela", config.EXIT_CANCELLED, "As legendas anteriores continuam"),
    ],
)
def test_rebuild_failures(
    folder: Path, rebuilder: FakeRebuilder, mode: str, code: int, message: str
) -> None:
    rebuilder.mode = mode
    result = invoke("refazer", folder)
    assert result.exit_code == code
    assert message in result.output


def test_rebuild_does_not_touch_the_preferences(
    folder: Path, rebuilder: FakeRebuilder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "app_data_dir", lambda: tmp_path / "dados")
    invoke("refazer", folder, "--excluir", "2")
    assert not (tmp_path / "dados" / config.PREFERENCES_FILENAME).exists()
    assert saved_job_dir(folder).is_dir()
