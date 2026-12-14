"""Gravação e leitura de legendas no formato SRT.

Formato de cada bloco: número, linha de tempo "HH:MM:SS,mmm --> HH:MM:SS,mmm",
linhas de texto e uma linha em branco. A gravação é atômica; a leitura é tolerante
às variações comuns de arquivos editados à mão (por exemplo, no Subtitle Edit).
"""

import logging
import math
import os
import re
import tempfile
from collections.abc import Sequence
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from separador import config
from separador.errors import SubtitleError
from separador.models import Cue

logger = logging.getLogger(__name__)

_MS_PER_SECOND = 1000
_MS_PER_MINUTE = 60 * _MS_PER_SECOND
_MS_PER_HOUR = 60 * _MS_PER_MINUTE
_ARROW = " --> "

_TIMESTAMP = re.compile(r"(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})")
# Linha de tempo; aceita espaços variados em volta da seta e coordenadas no final
# (algumas ferramentas acrescentam "X1:... X2:...").
_TIMING = re.compile(r"(?P<start>[\d:,.]+)\s*-->\s*(?P<end>[\d:,.]+)(?:\s+.*)?")
_BLOCK_NUMBER = re.compile(r"[0-9]+")

NumberedLine = tuple[int, str]  # (número da linha no arquivo, a partir de 1; texto)


# --- Tempos -----------------------------------------------------------------------------


def format_timestamp(seconds: float) -> str:
    """Tempo no formato SRT HH:MM:SS,mmm, arredondado ao milissegundo mais próximo.

    Horas passam de 24 (e de 99) se preciso. Tempo negativo ou não finito lança
    SubtitleError.
    """
    return _format_milliseconds(to_milliseconds(seconds))


def to_milliseconds(seconds: float) -> int:
    """Segundos em milissegundos inteiros, com arredondamento "meio para cima".

    Usa a representação decimal mais curta do float, para que 0.9995 vire 1000 ms
    (em binário ele vale 0.99949999..., e o arredondamento direto daria 999).
    """
    if not math.isfinite(seconds) or seconds < 0:
        raise SubtitleError(f"Tempo de legenda inválido: {seconds} s (deve ser zero ou mais).")
    milliseconds = Decimal(repr(float(seconds))) * _MS_PER_SECOND
    return int(milliseconds.quantize(Decimal(1), rounding=ROUND_HALF_UP))


def _format_milliseconds(total: int) -> str:
    hours, rest = divmod(total, _MS_PER_HOUR)
    minutes, rest = divmod(rest, _MS_PER_MINUTE)
    seconds, milliseconds = divmod(rest, _MS_PER_SECOND)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"


def parse_timestamp(text: str) -> float:
    """Converte "HH:MM:SS,mmm" (ou com ponto nos milissegundos) em segundos.

    Lança ValueError se o texto não for um tempo SRT válido.
    """
    match = _TIMESTAMP.fullmatch(text.strip())
    if match is None:
        raise ValueError(f"tempo fora do formato HH:MM:SS,mmm: {text!r}")
    hours, minutes, seconds = (int(group) for group in match.group(1, 2, 3))
    if minutes >= 60 or seconds >= 60:
        raise ValueError(f"minutos ou segundos acima de 59: {text!r}")
    # "5" nos milissegundos é fração decimal: 0,5 s = 500 ms.
    milliseconds = int(match.group(4).ljust(3, "0"))
    total = hours * _MS_PER_HOUR + minutes * _MS_PER_MINUTE
    return (total + seconds * _MS_PER_SECOND + milliseconds) / _MS_PER_SECOND


# --- Gravação ---------------------------------------------------------------------------


def write_srt(cues: Sequence[Cue], path: Path) -> Path:
    """Grava os blocos em `path` (codificação e fim de linha do config) e devolve o caminho.

    Os blocos são numerados de 1 a n na ordem recebida. A gravação é atômica: um
    arquivo existente só é substituído quando o novo está completo.
    """
    if not cues:
        logger.warning("Nenhum bloco de legenda: gravando um SRT vazio em %s.", path)
    _write_atomically(path, render_srt(cues).encode(config.SRT_ENCODING))
    logger.info("Legenda gravada em %s (%d blocos).", path, len(cues))
    return path


def render_srt(cues: Sequence[Cue]) -> str:
    """Texto SRT completo dos blocos, com o fim de linha do config."""
    return "".join(_render_block(number, cue) for number, cue in enumerate(cues, start=1))


def _render_block(number: int, cue: Cue) -> str:
    start = to_milliseconds(cue.start)
    # Um bloco mais curto que 1 ms pode arredondar para duração zero; garante 1 ms.
    end = max(to_milliseconds(cue.end), start + 1)
    timing = _format_milliseconds(start) + _ARROW + _format_milliseconds(end)
    lines = [str(number), timing, *_checked_lines(number, cue), ""]
    return "".join(line + config.SRT_NEWLINE for line in lines)


def _checked_lines(number: int, cue: Cue) -> list[str]:
    """Linhas do bloco sem espaços nas pontas; linha vazia ou com quebra é inválida."""
    lines = [line.strip() for line in cue.lines]
    if any(not line or "\n" in line or "\r" in line for line in lines):
        raise SubtitleError(
            f"O bloco de legenda {number} tem uma linha vazia ou com quebra de linha "
            "e não pode ser gravado em SRT."
        )
    return lines


def _write_atomically(path: Path, data: bytes) -> None:
    """Grava num temporário da mesma pasta e só então substitui o destino."""
    try:
        handle, temp_name = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
        )
    except OSError as error:
        raise _write_error(path, error) from error
    temp = Path(temp_name)
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
    except BaseException as error:
        temp.unlink(missing_ok=True)
        if isinstance(error, OSError):
            raise _write_error(path, error) from error
        raise


def _write_error(path: Path, error: OSError) -> SubtitleError:
    return SubtitleError(
        f"Não foi possível gravar a legenda em “{path}”. Verifique se a pasta existe e se "
        "o arquivo não está aberto em outro programa.",
        f"{type(error).__name__}: {error}",
    )


# --- Leitura ----------------------------------------------------------------------------


def read_srt(path: Path) -> list[Cue]:
    """Lê um SRT e devolve os blocos renumerados de 1 a n, na ordem do arquivo.

    Aceita arquivo com ou sem BOM, LF ou CRLF, linhas em branco extras, ponto nos
    milissegundos, numeração fora de ordem e blocos sem a linha em branco entre eles.
    Bloco malformado lança SubtitleError indicando a linha.
    """
    blocks = split_blocks(_read_lines(path))
    return [parse_block(block, number, path) for number, block in enumerate(blocks, start=1)]


def _read_lines(path: Path) -> list[NumberedLine]:
    try:
        text = path.read_bytes().decode(config.SRT_READ_ENCODING)
    except OSError as error:
        raise SubtitleError(
            f"Não foi possível ler o arquivo de legenda “{path}”.",
            f"{type(error).__name__}: {error}",
        ) from error
    except UnicodeDecodeError as error:
        raise SubtitleError(
            f"O arquivo de legenda “{path.name}” não está em UTF-8. "
            "Salve-o como UTF-8 no editor de legendas e tente de novo.",
            str(error),
        ) from error
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return list(enumerate(text.split("\n"), start=1))


def split_blocks(lines: Sequence[NumberedLine]) -> list[list[NumberedLine]]:
    """Separa as linhas em blocos, por linhas em branco ou pelo início de um novo bloco."""
    blocks: list[list[NumberedLine]] = []
    current: list[NumberedLine] = []
    for position, (number, text) in enumerate(lines):
        if not text.strip():
            if current:
                blocks.append(current)
            current = []
            continue
        if len(current) >= 2 and _starts_block(lines, position):
            blocks.append(current)
            current = []
        current.append((number, text))
    if current:
        blocks.append(current)
    return blocks


def _starts_block(lines: Sequence[NumberedLine], position: int) -> bool:
    """Linha com só um número seguida de uma linha de tempo: começo de bloco."""
    if position + 1 >= len(lines):
        return False
    number_line, timing_line = lines[position][1].strip(), lines[position + 1][1].strip()
    return _BLOCK_NUMBER.fullmatch(number_line) is not None and _is_timing(timing_line)


def _is_timing(text: str) -> bool:
    try:
        _parse_timing(text)
    except ValueError:
        return False
    return True


def parse_block(block: Sequence[NumberedLine], number: int, path: Path) -> Cue:
    """Converte as linhas de um bloco em Cue com o índice `number`."""
    first_line, first_text = block[0]
    if _BLOCK_NUMBER.fullmatch(first_text.strip()) is None:
        raise _block_error(path, first_line, f"esperado o número do bloco, veio “{first_text}”")
    if len(block) < 2:
        raise _block_error(path, first_line, "bloco sem a linha de tempo")
    timing_line, timing_text = block[1]
    try:
        start, end = _parse_timing(timing_text)
    except ValueError as error:
        raise _block_error(path, timing_line, f"linha de tempo inválida ({error})") from error
    if end <= start:
        raise _block_error(path, timing_line, "o fim do bloco deve ser posterior ao início")
    lines = tuple(text.strip() for _, text in block[2:])
    if not lines:
        raise _block_error(path, timing_line, "bloco sem texto")
    return Cue(index=number, start=start, end=end, lines=lines)


def _parse_timing(text: str) -> tuple[float, float]:
    match = _TIMING.fullmatch(text.strip())
    if match is None:
        raise ValueError(f"esperado “início --> fim”, veio {text.strip()!r}")
    return parse_timestamp(match["start"]), parse_timestamp(match["end"])


def _block_error(path: Path, line: int, problem: str) -> SubtitleError:
    return SubtitleError(
        f"O arquivo de legenda “{path.name}” tem um bloco inválido na linha {line}: {problem}."
    )
