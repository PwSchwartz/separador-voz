"""Testes de gravação e leitura de SRT."""

import logging
import math
import os
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from separador import config
from separador.errors import SubtitleError
from separador.models import Cue, SubtitleRules
from separador.subtitles import srt
from separador.subtitles.builder import build_cues
from separador.subtitles.srt import format_timestamp, parse_timestamp, read_srt, write_srt
from tests.test_builder_properties import RawWord, make_transcript, raw_segments, subtitle_rules

BOM = b"\xef\xbb\xbf"


def cue(index: int, start: float, end: float, *lines: str) -> Cue:
    return Cue(index=index, start=start, end=end, lines=lines)


def write_bytes(tmp_path: Path, data: bytes) -> Path:
    path = tmp_path / "entrada.srt"
    path.write_bytes(data)
    return path


# --- format_timestamp / parse_timestamp ----------------------------------------------


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0, "00:00:00,000"),
        (0.0, "00:00:00,000"),
        (1.5, "00:00:01,500"),
        (0.0004, "00:00:00,000"),
        (0.0005, "00:00:00,001"),
        (0.9994, "00:00:00,999"),
        (0.9995, "00:00:01,000"),  # em binário vale 0,99949999...; não pode virar ",999"
        (59.9999, "00:01:00,000"),  # sem ",1000"
        (3599.9996, "01:00:00,000"),
        (3723.004, "01:02:03,004"),
        (25 * 3600 + 61.001, "25:01:01,001"),  # vídeo com mais de 24 h
        (100 * 3600, "100:00:00,000"),
    ],
)
def test_format_timestamp(seconds: float, expected: str) -> None:
    assert format_timestamp(seconds) == expected


@pytest.mark.parametrize("seconds", [-0.001, -1.0, -0.0000001, math.nan, math.inf])
def test_format_timestamp_rejects_negative_and_non_finite(seconds: float) -> None:
    with pytest.raises(SubtitleError):
        format_timestamp(seconds)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("00:00:01,500", 1.5),
        ("00:00:01.500", 1.5),  # ponto em vez de vírgula
        ("01:02:03,004", 3723.004),
        ("125:00:00,000", 450000.0),
        ("0:0:1,5", 1.5),  # dígitos a menos: milissegundos como fração decimal
        (" 00:00:02,000 ", 2.0),
    ],
)
def test_parse_timestamp(text: str, expected: float) -> None:
    assert parse_timestamp(text) == pytest.approx(expected)


@pytest.mark.parametrize(
    "text", ["", "00:00:01", "00:61:00,000", "00:00:60,000", "aa:00:01,000", "00:00:01,0000"]
)
def test_parse_timestamp_rejects_invalid(text: str) -> None:
    with pytest.raises(ValueError):
        parse_timestamp(text)


@given(st.integers(0, 400 * 3600 * 1000))
def test_timestamp_round_trip(milliseconds: int) -> None:
    text = format_timestamp(milliseconds / 1000)
    assert round(parse_timestamp(text) * 1000) == milliseconds
    assert format_timestamp(parse_timestamp(text)) == text


# --- write_srt --------------------------------------------------------------------------


def test_written_file_has_bom_crlf_and_accents(tmp_path: Path) -> None:
    cues = [
        cue(1, 1.0, 2.5, "ação, você, é", "coração"),
        cue(2, 3.0, 4.25, "Ótimo!"),
    ]
    path = write_srt(cues, tmp_path / "legenda.srt")
    data = path.read_bytes()
    assert data.startswith(BOM)
    assert data.count(b"\n") == data.count(b"\r\n")  # nenhum LF solto
    assert (
        data
        == BOM
        + (
            "1\r\n00:00:01,000 --> 00:00:02,500\r\nação, você, é\r\ncoração\r\n\r\n"
            "2\r\n00:00:03,000 --> 00:00:04,250\r\nÓtimo!\r\n\r\n"
        ).encode()
    )


def test_write_returns_path_and_renumbers_from_one(tmp_path: Path) -> None:
    target = tmp_path / "legenda.srt"
    assert write_srt([cue(7, 0.0, 1.0, "um"), cue(9, 2.0, 3.0, "dois")], target) == target
    assert [c.index for c in read_srt(target)] == [1, 2]


def test_write_uses_config_encoding_and_newline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "SRT_ENCODING", "utf-8")
    monkeypatch.setattr(config, "SRT_NEWLINE", "\n")
    data = write_srt([cue(1, 0.0, 1.0, "ação")], tmp_path / "x.srt").read_bytes()
    assert data == "1\n00:00:00,000 --> 00:00:01,000\nação\n\n".encode()


def test_empty_list_writes_valid_empty_file_and_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="separador.subtitles.srt"):
        path = write_srt([], tmp_path / "vazia.srt")
    assert path.read_bytes() in (b"", BOM)
    assert read_srt(path) == []
    assert any(r.levelno == logging.WARNING for r in caplog.records)


def test_tiny_cue_keeps_at_least_one_millisecond(tmp_path: Path) -> None:
    path = write_srt([cue(1, 0.0001, 0.0004, "rápido")], tmp_path / "x.srt")
    assert "00:00:00,000 --> 00:00:00,001" in path.read_text(encoding="utf-8-sig")
    assert read_srt(path)[0].end == pytest.approx(0.001)


@pytest.mark.parametrize("bad_line", ["", "   ", "duas\nlinhas", "com\rretorno"])
def test_write_rejects_lines_that_break_the_format(tmp_path: Path, bad_line: str) -> None:
    target = tmp_path / "x.srt"
    with pytest.raises(SubtitleError):
        write_srt([cue(1, 0.0, 1.0, "ok", bad_line)], target)
    assert not target.exists()


def test_write_replaces_existing_file_and_leaves_no_temp(tmp_path: Path) -> None:
    target = tmp_path / "legenda.srt"
    target.write_text("antigo", encoding="utf-8")
    write_srt([cue(1, 0.0, 1.0, "novo")], target)
    assert read_srt(target)[0].lines == ("novo",)
    assert [p.name for p in tmp_path.iterdir()] == ["legenda.srt"]


def test_failed_write_keeps_old_file_and_removes_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "legenda.srt"
    target.write_bytes(b"antigo")

    def fail_replace(src: object, dst: object) -> None:
        raise PermissionError("arquivo aberto em outro programa")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(SubtitleError) as caught:
        write_srt([cue(1, 0.0, 1.0, "novo")], target)
    assert "outro programa" in caught.value.user_message
    assert target.read_bytes() == b"antigo"
    assert [p.name for p in tmp_path.iterdir()] == ["legenda.srt"]


def test_interrupted_write_removes_temp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupt(fd: int) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "fsync", interrupt)
    with pytest.raises(KeyboardInterrupt):
        write_srt([cue(1, 0.0, 1.0, "x")], tmp_path / "legenda.srt")
    assert list(tmp_path.iterdir()) == []


def test_write_to_missing_folder_raises(tmp_path: Path) -> None:
    with pytest.raises(SubtitleError):
        write_srt([cue(1, 0.0, 1.0, "x")], tmp_path / "nao-existe" / "legenda.srt")


# --- read_srt: variações de formato ------------------------------------------------------

EXPECTED = [cue(1, 1.0, 2.5, "ação, você, é", "coração"), cue(2, 3.0, 4.25, "Ótimo!")]

STANDARD = (
    "1\n00:00:01,000 --> 00:00:02,500\nação, você, é\ncoração\n\n"
    "2\n00:00:03,000 --> 00:00:04,250\nÓtimo!\n"
)


VARIATIONS = {
    "sem BOM, LF": STANDARD.encode(),
    "com BOM": BOM + STANDARD.encode(),
    "BOM e CRLF": BOM + STANDARD.replace("\n", "\r\n").encode(),
    "CR (Mac antigo)": STANDARD.replace("\n", "\r").encode(),
    "linhas em branco extras": ("\n\n" + STANDARD.replace("\n\n", "\n\n\n\n") + "\n\n").encode(),
    "ponto nos milissegundos": STANDARD.replace(",000", ".000")
    .replace(",500", ".500")
    .replace(",250", ".250")
    .encode(),
    "numeração fora de ordem": STANDARD.replace("1\n00", "41\n00")
    .replace("2\n00", "7\n00")
    .encode(),
    "sem linha em branco entre blocos": STANDARD.replace("\n\n2", "\n2").encode(),
    "espaços sobrando": STANDARD.replace("é\n", "é   \n").replace("1\n", "1  \n", 1).encode(),
    "seta sem espaços": STANDARD.replace(" --> ", "-->").encode(),
    "coordenadas na linha de tempo": STANDARD.replace(
        "02,500\n", "02,500  X1:100 X2:600 Y1:50 Y2:90\n"
    ).encode(),
}


@pytest.mark.parametrize("data", list(VARIATIONS.values()), ids=list(VARIATIONS))
def test_read_accepts_real_world_variations(tmp_path: Path, data: bytes) -> None:
    assert read_srt(write_bytes(tmp_path, data)) == EXPECTED


def test_read_renumbers_keeping_file_order(tmp_path: Path) -> None:
    data = "5\n00:00:01,000 --> 00:00:02,000\nA\n\n3\n00:00:03,000 --> 00:00:04,000\nB\n"
    cues = read_srt(write_bytes(tmp_path, data.encode()))
    assert [(c.index, c.lines) for c in cues] == [(1, ("A",)), (2, ("B",))]


def test_read_keeps_numeric_text_line(tmp_path: Path) -> None:
    data = "1\n00:00:01,000 --> 00:00:02,000\nPlacar:\n2\n\n2\n00:00:03,000 --> 00:00:04,000\nB\n"
    cues = read_srt(write_bytes(tmp_path, data.encode()))
    assert cues[0].lines == ("Placar:", "2")
    assert len(cues) == 2


@pytest.mark.parametrize("data", [b"", BOM, b"\r\n\r\n  \r\n"])
def test_read_empty_file(tmp_path: Path, data: bytes) -> None:
    assert read_srt(write_bytes(tmp_path, data)) == []


# --- read_srt: blocos malformados -------------------------------------------------------

GOOD = "1\n00:00:01,000 --> 00:00:02,000\nOi\n\n"


MALFORMED = {
    "número inválido": (GOOD + "dois\n00:00:03,000 --> 00:00:04,000\nB\n", 5),
    "sem número": (GOOD + "00:00:03,000 --> 00:00:04,000\nB\n", 5),
    "seta errada": (GOOD + "2\n00:00:03,000 -> 00:00:04,000\nB\n", 6),
    "sem milissegundos": (GOOD + "2\n00:00:03 --> 00:00:04\nB\n", 6),
    "minutos acima de 59": (GOOD + "2\n00:61:00,000 --> 00:62:00,000\nB\n", 6),
    "fim antes do início": (GOOD + "2\n00:00:04,000 --> 00:00:03,000\nB\n", 6),
    "duração zero": (GOOD + "2\n00:00:03,000 --> 00:00:03,000\nB\n", 6),
    "sem texto": (GOOD + "2\n00:00:03,000 --> 00:00:04,000\n\n", 6),
    "bloco cortado no fim": (GOOD + "2\n", 5),
    "texto solto": ("\n\n" + GOOD.replace("Oi", "Oi\n\nsolto"), 7),
}


@pytest.mark.parametrize(("data", "line"), list(MALFORMED.values()), ids=list(MALFORMED))
def test_read_malformed_block_reports_line(tmp_path: Path, data: str, line: int) -> None:
    with pytest.raises(SubtitleError) as caught:
        read_srt(write_bytes(tmp_path, data.replace("\n", "\r\n").encode()))
    assert f"linha {line}:" in caught.value.user_message
    assert "entrada.srt" in caught.value.user_message


def test_read_rejects_non_utf8(tmp_path: Path) -> None:
    data = "1\n00:00:01,000 --> 00:00:02,000\nação\n".encode("cp1252")
    with pytest.raises(SubtitleError, match="UTF-8"):
        read_srt(write_bytes(tmp_path, data))


def test_read_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(SubtitleError):
        read_srt(tmp_path / "nao-existe.srt")


# --- Ida e volta com legendas geradas pelo builder ---------------------------------------


@settings(max_examples=200, deadline=None)
@given(raw_segments, subtitle_rules())
def test_builder_cues_round_trip(segments: list[list[RawWord]], rules: SubtitleRules) -> None:
    cues = build_cues(make_transcript(segments), rules)
    with tempfile.TemporaryDirectory() as folder:
        path = write_srt(cues, Path(folder) / "legenda.srt")
        read_back = read_srt(path)
        # Mesmos blocos; os tempos só mudam pelo arredondamento ao milissegundo.
        assert [(c.index, c.lines) for c in read_back] == [(c.index, c.lines) for c in cues]
        for original, loaded in zip(cues, read_back, strict=True):
            assert loaded.start == srt.to_milliseconds(original.start) / 1000
            assert loaded.end == srt.to_milliseconds(original.end) / 1000
        # Gravar de novo o que foi lido gera exatamente o mesmo arquivo.
        again = write_srt(read_back, Path(folder) / "de-novo.srt")
        assert again.read_bytes() == path.read_bytes()
