"""FFmpeg e ffprobe: localização, leitura das faixas de áudio e extração para WAV.

As funções build_*, parse_* e select_tracks são puras (não executam nada) para
facilitar os testes; as demais executam os programas externos.
"""

import json
import logging
import os
import shutil
import subprocess
import sys
import threading
from collections import deque
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import IO, Any

from separador import config
from separador.cancellation import CancelToken
from separador.errors import AudioExtractionError, FFmpegNotFoundError, InvalidInputError
from separador.models import AudioTrack, FractionCallback, MediaInfo

logger = logging.getLogger(__name__)


# --- Localização ----------------------------------------------------------------


def find_ffmpeg() -> Path:
    """Caminho do ffmpeg; lança FFmpegNotFoundError se não for encontrado."""
    return _find_tool("ffmpeg")


def find_ffprobe() -> Path:
    """Caminho do ffprobe; lança FFmpegNotFoundError se não for encontrado."""
    return _find_tool("ffprobe")


def _find_tool(name: str) -> Path:
    """Procura na variável de ambiente, na pasta ao lado do .exe e no PATH."""
    for candidate in _candidate_paths(name):
        if candidate.is_file():
            return candidate
    found = shutil.which(name)
    if found:
        return Path(found)
    raise FFmpegNotFoundError(
        f"O programa '{name}' (parte do FFmpeg) não foi encontrado. Instale o FFmpeg "
        "com o comando 'winget install Gyan.FFmpeg' e abra o aplicativo de novo.",
        detail=(
            f"Procurado em {config.FFMPEG_DIR_ENV_VAR}, na pasta "
            f"'{config.FFMPEG_BUNDLED_DIRNAME}' ao lado do executável e no PATH."
        ),
    )


def _candidate_paths(name: str) -> list[Path]:
    executable = _executable_name(name)
    paths: list[Path] = []
    env_dir = os.environ.get(config.FFMPEG_DIR_ENV_VAR)
    if env_dir:
        paths.append(Path(env_dir) / executable)
    if getattr(sys, "frozen", False):
        bundled = Path(sys.executable).parent / config.FFMPEG_BUNDLED_DIRNAME
        paths.append(bundled / executable)
    return paths


def _executable_name(name: str) -> str:
    platform = sys.platform  # variável evita que o mypy descarte um dos ramos
    return f"{name}.exe" if platform == "win32" else name


# --- Leitura das faixas (ffprobe) -------------------------------------------------


def build_probe_args(ffprobe: Path, input_path: Path) -> list[str]:
    """Argumentos do ffprobe para listar as faixas de áudio em JSON."""
    return [
        str(ffprobe),
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        "-select_streams",
        "a",
        str(input_path),
    ]


def parse_probe_output(text: str) -> MediaInfo:
    """Interpreta o JSON do ffprobe; lança InvalidInputError se não houver áudio."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InvalidInputError(
            "Não foi possível ler as informações do arquivo.", detail=str(exc)
        ) from exc
    root = _as_dict(data)
    streams = [_as_dict(item) for item in _as_list(root.get("streams"))]
    audio = [stream for stream in streams if stream.get("codec_type") == "audio"]
    if not audio:
        raise InvalidInputError("O arquivo não tem nenhuma faixa de áudio.")
    tracks = tuple(_parse_track(index, stream) for index, stream in enumerate(audio))
    duration = _to_float(_as_dict(root.get("format")).get("duration"))
    return MediaInfo(duration=duration, audio_tracks=tracks)


def _parse_track(index: int, stream: dict[str, Any]) -> AudioTrack:
    return AudioTrack(
        index=index,
        codec=str(stream.get("codec_name") or "desconhecido"),
        channels=int(_to_float(stream.get("channels"))),
        sample_rate=int(_to_float(stream.get("sample_rate"))),
        title=_track_title(_as_dict(stream.get("tags"))),
    )


def _track_title(tags: dict[str, Any]) -> str | None:
    """Título da faixa (tag "title", como o OBS grava), sem diferenciar maiúsculas."""
    for key, value in tags.items():
        if key.lower() == "title" and str(value).strip():
            return str(value).strip()
    return None


def _as_dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: object) -> list[Any]:
    return value if isinstance(value, list) else []


def _to_float(value: object) -> float:
    if isinstance(value, (int, float, str)):
        try:
            return float(value)
        except ValueError:
            return 0.0
    return 0.0


def probe_media(path: Path) -> MediaInfo:
    """Lê duração e faixas de áudio do arquivo com o ffprobe."""
    args = build_probe_args(find_ffprobe(), path)
    logger.debug("Executando: %s", args)
    try:
        result = subprocess.run(
            args,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_creation_flags(),
            check=False,
        )
    except OSError as exc:
        raise AudioExtractionError("Não foi possível executar o ffprobe.", str(exc)) from exc
    if result.returncode != 0:
        raise InvalidInputError(
            f"Não foi possível ler o arquivo '{path.name}'. "
            "Ele pode estar corrompido ou em um formato não suportado.",
            detail=_tail(result.stderr.splitlines()),
        )
    return parse_probe_output(result.stdout)


# --- Seleção de faixas ------------------------------------------------------------


def select_tracks(info: MediaInfo, track: int | None) -> tuple[int, ...]:
    """Índices das faixas a extrair: a escolhida ou, se None, todas.

    Lança InvalidInputError, listando as faixas, se o índice não existir.
    """
    count = len(info.audio_tracks)
    if track is None:
        return tuple(range(count))
    if not 0 <= track < count:
        raise InvalidInputError(
            f"A faixa de áudio {track} não existe. "
            f"Faixas disponíveis: {describe_tracks(info.audio_tracks)}."
        )
    return (track,)


def describe_tracks(tracks: Iterable[AudioTrack]) -> str:
    """Descrição curta das faixas para mensagens ao usuário."""
    return "; ".join(
        f"{t.index} = {t.title or 'sem título'} ({t.codec}, {t.channels} canais)" for t in tracks
    )


# --- Extração (ffmpeg) --------------------------------------------------------------


def build_extract_args(
    ffmpeg: Path, input_path: Path, output_path: Path, tracks: Sequence[int]
) -> list[str]:
    """Argumentos do ffmpeg para gerar o WAV (uma faixa ou a mistura de várias)."""
    if not tracks:
        raise InvalidInputError("Nenhuma faixa de áudio foi selecionada.")
    return [
        str(ffmpeg),
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(input_path),
        *_map_args(tracks),
        "-vn",
        "-ac",
        str(config.AUDIO_CHANNELS),
        "-ar",
        str(config.SAMPLE_RATE),
        "-c:a",
        config.AUDIO_CODEC,
        "-f",
        "wav",
        "-progress",
        "pipe:1",
        "-nostats",
        str(output_path),
    ]


def _map_args(tracks: Sequence[int]) -> list[str]:
    if len(tracks) == 1:
        return ["-map", f"0:a:{tracks[0]}"]
    inputs = "".join(f"[0:a:{index}]" for index in tracks)
    graph = f"{inputs}amix=inputs={len(tracks)}:normalize=0[aout]"
    return ["-filter_complex", graph, "-map", "[aout]"]


def parse_progress_seconds(line: str) -> float | None:
    """Tempo processado (segundos) de uma linha "out_time_us=..." do -progress."""
    key, separator, value = line.strip().partition("=")
    if key != "out_time_us" or not separator:
        return None
    try:
        microseconds = int(value)
    except ValueError:
        return None  # o ffmpeg escreve "N/A" antes de começar
    return max(microseconds, 0) / 1_000_000


def progress_fraction(seconds: float, duration: float) -> float:
    """Fração de 0 a 1; com duração desconhecida (0) devolve 0."""
    if duration <= 0:
        return 0.0
    return min(max(seconds / duration, 0.0), 1.0)


def extract_audio(
    input_path: Path,
    output_path: Path,
    track: int | None,
    on_progress: FractionCallback,
    cancel: CancelToken,
    info: MediaInfo | None = None,
) -> Path:
    """Extrai o áudio para WAV PCM 16 bits, estéreo, 48 kHz.

    `track` é o índice entre as faixas de áudio (0 = primeira); None usa a única
    faixa ou mistura todas. `info` evita repetir o ffprobe quando já foi lido.
    Lança InvalidInputError, AudioExtractionError ou ProcessingCancelled.
    """
    cancel.raise_if_cancelled()
    media = info if info is not None else probe_media(input_path)
    tracks = select_tracks(media, track)
    if len(tracks) > 1:
        logger.warning(
            "O arquivo tem %d faixas de áudio (%s); todas serão misturadas.",
            len(tracks),
            describe_tracks(media.audio_tracks),
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    args = build_extract_args(find_ffmpeg(), input_path, output_path, tracks)
    logger.info("Extraindo áudio de %s para %s", input_path, output_path)
    logger.debug("Executando: %s", args)
    on_progress(0.0)
    _run_ffmpeg(args, output_path, media.duration, on_progress, cancel)
    return output_path


def _run_ffmpeg(
    args: list[str],
    output_path: Path,
    duration: float,
    on_progress: FractionCallback,
    cancel: CancelToken,
) -> None:
    """Executa o ffmpeg acompanhando progresso e cancelamento."""
    process = _start_process(args)
    stderr_tail: deque[str] = deque(maxlen=config.FFMPEG_STDERR_TAIL_LINES)
    reader = threading.Thread(target=_collect_lines, args=(process.stderr, stderr_tail))
    reader.start()
    try:
        last = _follow_progress(process, duration, on_progress, cancel)
    except BaseException:
        _stop_process(process)
        reader.join()
        output_path.unlink(missing_ok=True)
        raise
    process.wait()
    reader.join()
    if process.returncode != 0:
        output_path.unlink(missing_ok=True)
        raise AudioExtractionError(
            "Não foi possível extrair o áudio do arquivo. "
            "Verifique se ele não está corrompido e tente de novo.",
            detail=f"ffmpeg saiu com código {process.returncode}: {_tail(stderr_tail)}",
        )
    if last < 1.0:
        on_progress(1.0)


def _start_process(args: list[str]) -> "subprocess.Popen[str]":
    try:
        return subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_creation_flags(),
        )
    except OSError as exc:
        raise AudioExtractionError("Não foi possível executar o FFmpeg.", str(exc)) from exc


def _follow_progress(
    process: "subprocess.Popen[str]",
    duration: float,
    on_progress: FractionCallback,
    cancel: CancelToken,
) -> float:
    """Lê a saída de progresso; devolve a última fração informada."""
    last = 0.0
    if process.stdout is None:
        return last
    for line in process.stdout:
        cancel.raise_if_cancelled()
        seconds = parse_progress_seconds(line)
        if seconds is None:
            continue
        fraction = progress_fraction(seconds, duration)
        if fraction > last:
            last = fraction
            on_progress(fraction)
    cancel.raise_if_cancelled()
    return last


def _stop_process(process: "subprocess.Popen[str]") -> None:
    if process.poll() is None:
        logger.info("Encerrando o FFmpeg.")
        process.kill()
    process.wait()


def _collect_lines(stream: IO[str] | None, sink: deque[str]) -> None:
    """Lê o stderr em paralelo, para o buffer do pipe nunca encher."""
    if stream is None:
        return
    for line in stream:
        sink.append(line.rstrip())


def _tail(lines: Iterable[str]) -> str:
    kept = [line for line in lines if line.strip()]
    return "\n".join(kept[-config.FFMPEG_STDERR_TAIL_LINES :])


def _creation_flags() -> int:
    """CREATE_NO_WINDOW no Windows (não abre console na v2); 0 nos outros."""
    flag: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return flag
