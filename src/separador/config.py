"""Configurações e constantes do aplicativo (única fonte do nome e da versão)."""

import os
import sys
from pathlib import Path
from typing import Final

from separador import __version__
from separador.models import Precision

APP_NAME: Final[str] = "Separador de Voz e Legendas"
APP_VERSION: Final[str] = __version__

# Áudio
SAMPLE_RATE: Final[int] = 48000  # padrão do Vegas
AUDIO_CHANNELS: Final[int] = 2
AUDIO_CODEC: Final[str] = "pcm_s16le"  # WAV PCM 16 bits
EXTRACTED_AUDIO_FILENAME: Final[str] = "audio.wav"

# FFmpeg
FFMPEG_DIR_ENV_VAR: Final[str] = "SEPARADOR_FFMPEG_DIR"
FFMPEG_BUNDLED_DIRNAME: Final[str] = "ffmpeg"  # pasta ao lado do .exe (v2)
FFMPEG_STDERR_TAIL_LINES: Final[int] = 20

# Modelos de IA
DEMUCS_MODEL: Final[str] = "htdemucs"
WHISPER_MODELS: Final[dict[Precision, str]] = {
    Precision.FAST: "small",
    Precision.BALANCED: "medium",
    Precision.MAX: "large-v3",
}
MIN_VRAM_GB: Final[dict[Precision, float]] = {
    Precision.FAST: 2.0,
    Precision.BALANCED: 4.0,
    Precision.MAX: 6.0,
}
PRECISION_LABELS: Final[dict[Precision, str]] = {
    Precision.FAST: "rápida",
    Precision.BALANCED: "equilibrada",
    Precision.MAX: "máxima",
}

# Hardware
NVIDIA_SMI_TIMEOUT_SECONDS: Final[float] = 5.0

# Arquivos de saída
OUTPUT_VOICE: Final[str] = "voz.wav"
OUTPUT_BACKGROUND: Final[str] = "fundo.wav"
OUTPUT_SUBTITLES: Final[str] = "legenda.srt"

# Entrada
SUPPORTED_VIDEO_EXTENSIONS: Final[tuple[str, ...]] = (
    ".mp4",
    ".mkv",
    ".mov",
    ".avi",
    ".wav",
    ".mp3",
    ".flac",
)


# Logging
LOG_FILENAME: Final[str] = "separador.log"
LOG_MAX_BYTES: Final[int] = 1_000_000  # 1 MB
LOG_BACKUP_COUNT: Final[int] = 3
LOG_CONSOLE_FORMAT: Final[str] = "%(levelname)s: %(message)s"
LOG_FILE_FORMAT: Final[str] = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"


def translated_subtitles_filename(language: str) -> str:
    """Nome do arquivo da legenda traduzida, por exemplo "legenda.en.srt"."""
    base = Path(OUTPUT_SUBTITLES)
    return f"{base.stem}.{language}{base.suffix}"


def app_data_dir() -> Path:
    """Pasta de dados do aplicativo (só calcula o caminho; não cria a pasta).

    Windows: %LOCALAPPDATA%/<APP_NAME>; outros sistemas: ~/.local/share/<APP_NAME>.
    """
    platform = sys.platform  # variável evita que o mypy descarte um dos ramos
    if platform == "win32":
        local = os.environ.get("LOCALAPPDATA")
        base = Path(local) if local else Path.home() / "AppData" / "Local"
    else:
        base = Path.home() / ".local" / "share"
    return base / APP_NAME


# Pesos dos modelos baixados (caches do Hugging Face Hub e do torch.hub apontam para cá).
MODELS_DIR: Final[Path] = app_data_dir() / "models"

# Separação (Demucs)
DEMUCS_VOICE_STEM: Final[str] = "vocals"  # os demais stems somados formam o fundo
# Janela que o modelo processa de cada vez, em segundos. 7,8 s é o máximo (e o padrão)
# do htdemucs; valores menores usam menos VRAM, com qualidade um pouco menor.
DEMUCS_SEGMENT_SECONDS: Final[float] = 7.8
# Sobreposição entre essas janelas internas (0,25 = padrão do demucs).
DEMUCS_OVERLAP: Final[float] = 0.25
# Deslocamentos aleatórios por janela (padrão do demucs). Mais = um pouco melhor e mais lento.
DEMUCS_SHIFTS: Final[int] = 1
# Trecho lido, separado e gravado por vez: limita o uso de memória em gravações longas
# e define a frequência do progresso e do cancelamento.
SEPARATION_CHUNK_SECONDS: Final[float] = 30.0
# Sobreposição entre trechos, unida com crossfade linear (esconde as emendas).
SEPARATION_CHUNK_OVERLAP_SECONDS: Final[float] = 2.0
