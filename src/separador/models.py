"""Dataclasses tipadas que as etapas do pipeline trocam entre si.

Todos os tempos são em segundos (float).
"""

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum, auto
from pathlib import Path
from typing import TypeAlias

from separador.errors import InvalidDataError


class Device(StrEnum):
    """Dispositivo de processamento dos motores de IA."""

    AUTO = auto()
    CPU = auto()
    CUDA = auto()


class Precision(StrEnum):
    """Nível de precisão (troca entre velocidade e qualidade)."""

    FAST = auto()
    BALANCED = auto()
    MAX = auto()


class TranslationQuality(StrEnum):
    """Modelo da tradução: o padrão (rápido) ou o maior, de texto mais natural."""

    STANDARD = auto()
    NATURAL = auto()


class StepName(StrEnum):
    """Etapas do pipeline, na ordem em que são executadas."""

    DOWNLOAD_MODELS = auto()  # só nos trabalhos em que falta algum modelo no disco
    EXTRACT_AUDIO = auto()
    SEPARATE = auto()
    TRANSCRIBE = auto()
    DIARIZE = auto()
    BUILD_SUBTITLES = auto()
    TRANSLATE = auto()
    EXPORT = auto()


def _validate_time_range(start: float, end: float, what: str) -> None:
    """Valida que o início não é negativo e que o fim não vem antes do início."""
    if start < 0:
        raise InvalidDataError(f"{what}: o início não pode ser negativo ({start}).")
    if end < start:
        raise InvalidDataError(f"{what}: o fim ({end}) não pode ser anterior ao início ({start}).")


@dataclass(frozen=True, slots=True)
class AudioTrack:
    """Faixa de áudio encontrada no arquivo de entrada."""

    index: int
    codec: str
    channels: int
    sample_rate: int
    title: str | None


@dataclass(frozen=True, slots=True)
class GpuInfo:
    """GPU NVIDIA encontrada pelo nvidia-smi (VRAM em GB)."""

    index: int
    name: str
    total_vram_gb: float
    free_vram_gb: float
    driver_version: str

    def __post_init__(self) -> None:
        if self.index < 0:
            raise InvalidDataError(f"GPU: o índice não pode ser negativo ({self.index}).")
        if self.total_vram_gb < 0 or self.free_vram_gb < 0:
            raise InvalidDataError("GPU: a quantidade de VRAM não pode ser negativa.")


@dataclass(frozen=True, slots=True)
class HardwareInfo:
    """Hardware disponível para os motores."""

    gpus: tuple[GpuInfo, ...]
    cpu_count: int

    def __post_init__(self) -> None:
        if self.cpu_count < 1:
            raise InvalidDataError(f"Hardware: número de CPUs inválido ({self.cpu_count}).")

    @property
    def best_gpu(self) -> GpuInfo | None:
        """A GPU com mais VRAM total (a de menor índice em caso de empate), ou None."""
        if not self.gpus:
            return None
        return max(self.gpus, key=lambda gpu: gpu.total_vram_gb)


@dataclass(frozen=True, slots=True)
class DeviceDecision:
    """Dispositivo escolhido para o processamento e o motivo, em português."""

    device: Device
    gpu: GpuInfo | None
    reason: str

    def __post_init__(self) -> None:
        if self.device is Device.AUTO:
            raise InvalidDataError("Decisão de dispositivo: deve ser CPU ou CUDA, nunca AUTO.")
        if self.device is Device.CUDA and self.gpu is None:
            raise InvalidDataError("Decisão de dispositivo: CUDA exige uma GPU.")


@dataclass(frozen=True, slots=True)
class MediaInfo:
    """Informações de um arquivo de mídia lidas pelo ffprobe."""

    duration: float
    audio_tracks: tuple[AudioTrack, ...]

    def __post_init__(self) -> None:
        if self.duration < 0:
            raise InvalidDataError(f"Mídia: a duração não pode ser negativa ({self.duration}).")


@dataclass(frozen=True, slots=True)
class Word:
    """Palavra transcrita, com tempos e confiança.

    `speaker` é o número de quem fala (a partir de 1), ou None se isso não foi investigado.
    """

    text: str
    start: float
    end: float
    probability: float
    speaker: int | None = None

    def __post_init__(self) -> None:
        _validate_time_range(self.start, self.end, "Palavra")
        if not 0 <= self.probability <= 1:
            raise InvalidDataError(
                f"Palavra: a probabilidade deve estar entre 0 e 1 ({self.probability})."
            )


@dataclass(frozen=True, slots=True)
class Segment:
    """Trecho contínuo de fala transcrita."""

    text: str
    start: float
    end: float
    words: tuple[Word, ...]

    def __post_init__(self) -> None:
        _validate_time_range(self.start, self.end, "Segmento")


@dataclass(frozen=True, slots=True)
class NameCorrection:
    """Nome corrigido na transcrição; `similarity` só existe na troca por semelhança de escrita."""

    original: str
    corrected: str
    time: float  # em segundos, no vídeo
    similarity: float | None = None


@dataclass(frozen=True, slots=True)
class Transcript:
    """Resultado completo da transcrição; `corrections` são as trocas já feitas pelo glossário."""

    language: str
    segments: tuple[Segment, ...]
    corrections: tuple[NameCorrection, ...] = ()

    @property
    def words(self) -> tuple[Word, ...]:
        """Todas as palavras de todos os segmentos, em ordem."""
        return tuple(word for segment in self.segments for word in segment.words)


@dataclass(frozen=True, slots=True)
class Cue:
    """Bloco de legenda (uma entrada do .srt).

    `speakers` diz quem fala: uma pessoa pelo bloco todo, ou uma por linha nos blocos de
    diálogo. Fica vazio se isso não foi investigado, e não vai para o .srt.
    """

    index: int
    start: float
    end: float
    lines: tuple[str, ...]
    speakers: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.index < 1:
            raise InvalidDataError(f"Legenda: o índice deve ser 1 ou maior ({self.index}).")
        if not self.lines:
            raise InvalidDataError("Legenda: o bloco precisa ter ao menos uma linha.")
        if self.start < 0:
            raise InvalidDataError(f"Legenda: o início não pode ser negativo ({self.start}).")
        if self.end <= self.start:
            raise InvalidDataError(
                f"Legenda: o fim ({self.end}) deve ser posterior ao início ({self.start})."
            )
        if len(self.speakers) > 1 and len(self.speakers) != len(self.lines):
            raise InvalidDataError("Legenda: um diálogo precisa de uma linha para cada pessoa.")

    @property
    def text(self) -> str:
        """Linhas do bloco unidas por quebra de linha."""
        return "\n".join(self.lines)


@dataclass(frozen=True, slots=True)
class SubtitleRules:
    """Regras de montagem das legendas."""

    max_chars_per_line: int = 42
    max_lines: int = 2
    min_duration: float = 1.0
    max_duration: float = 6.0
    pause_split: float = 0.6
    max_chars_per_second: float = 17.0  # velocidade máxima de leitura
    min_gap: float = 0.08  # intervalo mínimo entre blocos, em segundos
    # Idioma do texto: decide a junção das palavras e a quebra das linhas. É preenchido por
    # rules_for_language a partir da transcrição; None segue as regras gerais, com espaços.
    language: str | None = None

    def __post_init__(self) -> None:
        values = {
            "máximo de caracteres por linha": self.max_chars_per_line,
            "máximo de linhas": self.max_lines,
            "duração mínima": self.min_duration,
            "duração máxima": self.max_duration,
            "pausa para quebra": self.pause_split,
            "velocidade máxima de leitura": self.max_chars_per_second,
        }
        for name, value in values.items():
            if value <= 0:
                raise InvalidDataError(f"Regras de legenda: {name} deve ser positivo ({value}).")
        if self.min_duration >= self.max_duration:
            raise InvalidDataError(
                "Regras de legenda: a duração mínima deve ser menor que a máxima "
                f"({self.min_duration} >= {self.max_duration})."
            )
        if self.min_gap < 0:
            raise InvalidDataError(
                f"Regras de legenda: o intervalo mínimo não pode ser negativo ({self.min_gap})."
            )


@dataclass(frozen=True, slots=True)
class GlossaryEntry:
    """Nome ou termo de um glossário do usuário.

    `term` é a forma certa, como aparece no jogo; `variants`, as formas erradas conhecidas;
    `translation` None mantém o termo igual na tradução, como nos nomes próprios.
    """

    term: str
    variants: tuple[str, ...] = ()
    translation: str | None = None

    def __post_init__(self) -> None:
        """Tira espaços a mais, variações vazias, repetidas ou iguais ao termo."""
        term = " ".join(self.term.split())
        if not term:
            raise InvalidDataError("Glossário: o termo não pode ser vazio.")
        variants = dict.fromkeys(" ".join(variant.split()) for variant in self.variants)
        kept = tuple(variant for variant in variants if variant and variant != term)
        translation = " ".join((self.translation or "").split())
        object.__setattr__(self, "term", term)
        object.__setattr__(self, "variants", kept)
        object.__setattr__(self, "translation", translation or None)


@dataclass(frozen=True, slots=True)
class Glossary:
    """Glossário do usuário (em geral, um para cada jogo)."""

    name: str
    entries: tuple[GlossaryEntry, ...] = ()

    def __post_init__(self) -> None:
        name = " ".join(self.name.split())
        if not name:
            raise InvalidDataError("O nome do glossário não pode ser vazio.")
        object.__setattr__(self, "name", name)

    @property
    def terms(self) -> tuple[str, ...]:
        """As formas certas, na ordem do glossário."""
        return tuple(entry.term for entry in self.entries)


@dataclass(frozen=True, slots=True)
class GlossaryTerm:
    """Termo com tradução fixa; `target` igual a `source` mantém o termo como está."""

    source: str
    target: str

    def __post_init__(self) -> None:
        if not self.source.strip() or not self.target.strip():
            raise InvalidDataError("Glossário: o termo e a tradução não podem ser vazios.")


@dataclass(frozen=True, slots=True)
class TranslatedSubtitles:
    """Legenda traduzida; `untranslated` conta as frases que ficaram no idioma original."""

    cues: tuple[Cue, ...]
    untranslated: int = 0


@dataclass(frozen=True, slots=True)
class OutputSelection:
    """Quais arquivos de saída o usuário quer gerar."""

    voice: bool = True
    background: bool = True
    subtitles: bool = True

    def __post_init__(self) -> None:
        if not (self.voice or self.background or self.subtitles):
            raise InvalidDataError("Selecione ao menos uma saída: voz, fundo ou legenda.")


@dataclass(frozen=True, slots=True)
class JobConfig:
    """Configuração de um processamento.

    A existência dos arquivos não é validada aqui; isso cabe ao pipeline.
    """

    input_path: Path
    output_dir: Path
    audio_track: int | None = None
    source_language: str | None = None
    target_language: str | None = None  # None = não traduzir
    translation_quality: TranslationQuality = TranslationQuality.STANDARD
    precision: Precision = Precision.BALANCED
    device: Device = Device.AUTO
    outputs: OutputSelection = field(default_factory=OutputSelection)
    subtitle_rules: SubtitleRules = field(default_factory=SubtitleRules)
    glossary: Glossary | None = None  # nomes e termos do jogo
    split_speakers: bool = False  # separar as falas da legenda por pessoa
    keep_work_files: bool = False  # manter a pasta de trabalho (ou KEEP_WORK_FILES no config)


@dataclass(frozen=True, slots=True)
class JobResult:
    """Resultado de um processamento concluído.

    `device_used` é CUDA só se todos os motores terminaram na GPU; `warnings` traz
    avisos para o usuário, em português (por exemplo, a volta para a CPU), e
    `step_seconds` o tempo de cada etapa executada. `cues` e `translated_cues` são os
    blocos das legendas gravadas; com a separação por pessoa, dizem quem fala em cada um.
    """

    voice_path: Path | None
    background_path: Path | None
    subtitle_path: Path | None
    translated_subtitle_path: Path | None
    detected_language: str | None
    elapsed_seconds: float
    output_folder: Path
    device_used: Device
    warnings: tuple[str, ...]
    step_seconds: dict[StepName, float]
    names_corrected: int | None = None  # trocas feitas pelo glossário; None sem glossário
    cues: tuple[Cue, ...] = ()
    translated_cues: tuple[Cue, ...] = ()
    saved_job_path: Path | None = None  # trabalho.json, para refazer as legendas depois

    @property
    def files(self) -> tuple[Path, ...]:
        """Os arquivos gerados, na ordem em que são mostrados ao usuário."""
        paths = (
            self.voice_path,
            self.background_path,
            self.subtitle_path,
            self.translated_subtitle_path,
        )
        return tuple(path for path in paths if path is not None)

    @property
    def speakers(self) -> tuple[int, ...]:
        """Os números das pessoas que falam na legenda, em ordem; vazio sem a separação."""
        return tuple(sorted({speaker for cue in self.cues for speaker in cue.speakers}))


class UpdateStatus(StrEnum):
    """Resultado da consulta à página de versões."""

    NEWER = auto()  # há uma versão mais nova
    CURRENT = auto()  # esta já é a mais recente
    FAILED = auto()  # não foi possível verificar


@dataclass(frozen=True, slots=True)
class UpdateCheck:
    """O que a consulta encontrou: `version`, `url` e `notes` são os da última Release."""

    status: UpdateStatus
    version: str | None = None
    url: str | None = None
    notes: str = ""


@dataclass(frozen=True, slots=True)
class SpeakerChoices:
    """O que o usuário escolheu para cada pessoa no painel de falantes.

    `merged` leva cada pessoa juntada à que fica no lugar dela (a de menor número do grupo).
    `excluded` e `names` usam o número da que fica. `show_names` escreve o nome de quem fala
    no começo da fala.
    """

    merged: Mapping[int, int] = field(default_factory=dict)
    excluded: frozenset[int] = frozenset()
    names: Mapping[int, str] = field(default_factory=dict)
    show_names: bool = False

    def __post_init__(self) -> None:
        merged = dict(self.merged)
        numbers = [*merged, *merged.values(), *self.excluded, *self.names]
        if any(number < 1 for number in numbers):
            raise InvalidDataError("Falantes: as pessoas são numeradas a partir de 1.")
        for speaker, kept in merged.items():
            if speaker == kept or kept in merged or kept > speaker:
                raise InvalidDataError(
                    f"Falantes: a pessoa {speaker} não pode ser juntada à pessoa {kept}."
                )
        names: dict[int, str] = {}
        for speaker, name in self.names.items():
            clean = " ".join(name.split())
            if clean:
                names[merged.get(speaker, speaker)] = clean
        excluded = frozenset(merged.get(speaker, speaker) for speaker in self.excluded)
        object.__setattr__(self, "merged", merged)
        object.__setattr__(self, "excluded", excluded)
        object.__setattr__(self, "names", names)

    def group_of(self, speaker: int) -> int:
        """A pessoa que fica no lugar desta (ela mesma, se não foi juntada a outra)."""
        return self.merged.get(speaker, speaker)

    def is_included(self, speaker: int) -> bool:
        return self.group_of(speaker) not in self.excluded

    def name_of(self, speaker: int) -> str | None:
        """O nome dado pelo usuário, ou None."""
        return self.names.get(self.group_of(speaker))


@dataclass(frozen=True, slots=True)
class SavedJob:
    """O que basta para refazer as legendas de um vídeo sem processar o áudio de novo.

    A transcrição é a usada na legenda: já com os nomes do glossário e com quem diz cada
    palavra. `rules` são as regras pedidas (as do idioma são aplicadas ao montar).
    """

    video_name: str
    transcript: Transcript
    rules: SubtitleRules = field(default_factory=SubtitleRules)
    target_language: str | None = None
    translation_quality: TranslationQuality = TranslationQuality.STANDARD
    device: Device = Device.AUTO
    glossary: Glossary | None = None
    choices: SpeakerChoices = field(default_factory=SpeakerChoices)

    @property
    def speakers(self) -> tuple[int, ...]:
        """Os números das pessoas encontradas, em ordem; vazio sem a separação por pessoa."""
        found = {word.speaker for word in self.transcript.words if word.speaker is not None}
        return tuple(sorted(found))


@dataclass(frozen=True, slots=True)
class SpeakerSummary:
    """Quanto uma pessoa fala: o tempo somado das falas, em segundos, e quantas são.

    `members` são as pessoas juntadas nela, ela inclusive.
    """

    number: int
    seconds: float
    utterances: int
    members: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class RebuildResult:
    """Legendas refeitas a partir do trabalho salvo; `translated_path` None sem tradução."""

    subtitle_path: Path
    translated_path: Path | None
    cue_count: int
    elapsed_seconds: float
    device_used: Device
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ExportedFiles:
    """Arquivos gravados na pasta de saída pela etapa de exportação."""

    voice_path: Path | None
    background_path: Path | None
    subtitle_path: Path | None
    translated_subtitle_path: Path | None = None


@dataclass(frozen=True, slots=True)
class AiModel:
    """Modelo de IA que o aplicativo baixa da internet e guarda no disco.

    `engine` é o nome do motor que o usa (o do registro de motores). `precision` é a
    precisão e `translation` a qualidade de tradução a que ele corresponde; None se serve
    para todas, ou se não é um modelo de tradução.
    """

    name: str  # nome mostrado ao usuário, por exemplo "Whisper small"
    engine: str
    size_mb: int  # tamanho aproximado do download
    precision: Precision | None = None
    translation: TranslationQuality | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise InvalidDataError("Modelo de IA: o nome não pode ser vazio.")
        if self.size_mb <= 0:
            raise InvalidDataError(
                f"Modelo de IA: o tamanho deve ser positivo ({self.size_mb} MB)."
            )


@dataclass(frozen=True, slots=True)
class ModelFile:
    """Arquivo de um modelo de IA: nome, tamanho exato e SHA-256 do conteúdo."""

    name: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        if not self.name.strip() or self.size <= 0:
            raise InvalidDataError(f"Arquivo de modelo inválido: {self.name!r}, {self.size} bytes.")
        if not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise InvalidDataError(f"SHA-256 inválido para {self.name}: {self.sha256!r}.")


@dataclass(frozen=True, slots=True)
class ModelPin:
    """Versão exata de um modelo: repositório, revisão (commit completo) e arquivos.

    Nomes de ramo ou de tag não servem como revisão, porque podem mudar de lugar.
    """

    repo_id: str
    revision: str
    files: tuple[ModelFile, ...]

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise InvalidDataError(f"Revisão inválida para {self.repo_id}: {self.revision!r}.")
        if not self.files:
            raise InvalidDataError(f"O modelo {self.repo_id} não tem arquivos.")

    @property
    def size(self) -> int:
        """Bytes de todos os arquivos."""
        return sum(file.size for file in self.files)


@dataclass(frozen=True, slots=True)
class ModelStatus:
    """Situação de um modelo no disco.

    `disk_bytes` é o espaço ocupado; sem `installed`, é o que sobrou de um download
    interrompido, que continua dali na próxima vez.
    """

    model: AiModel
    installed: bool
    disk_bytes: int

    def __post_init__(self) -> None:
        if self.disk_bytes < 0:
            raise InvalidDataError(
                f"Modelo de IA: o espaço em disco não pode ser negativo ({self.disk_bytes})."
            )


@dataclass(frozen=True, slots=True)
class DownloadProgress:
    """Andamento do download: bytes do modelo atual e `fraction` de todos os pedidos."""

    model: AiModel
    received_bytes: int
    total_bytes: int
    fraction: float

    def __post_init__(self) -> None:
        if not 0 <= self.received_bytes <= self.total_bytes or self.total_bytes == 0:
            raise InvalidDataError(
                f"Download: {self.received_bytes} de {self.total_bytes} bytes não faz sentido."
            )
        if not 0 <= self.fraction <= 1:
            raise InvalidDataError(f"Download: a fração deve estar entre 0 e 1 ({self.fraction}).")


@dataclass(frozen=True, slots=True)
class SubtitleTranslationJob:
    """Pedido para traduzir um arquivo de legenda que já existe."""

    input_path: Path
    target_language: str
    source_language: str | None = None  # None = descobrir pelo texto
    quality: TranslationQuality = TranslationQuality.STANDARD
    device: Device = Device.AUTO
    subtitle_rules: SubtitleRules = field(default_factory=SubtitleRules)
    glossary: Glossary | None = None


@dataclass(frozen=True, slots=True)
class SubtitleTranslationResult:
    """Resultado da tradução de um arquivo; `output_path` None se ela foi pulada."""

    output_path: Path | None
    source_language: str | None
    cue_count: int
    elapsed_seconds: float
    device_used: Device
    warnings: tuple[str, ...]


# Bytes já recebidos e total de bytes de um modelo.
BytesCallback: TypeAlias = Callable[[int, int], None]
DownloadCallback: TypeAlias = Callable[[DownloadProgress], None]


@dataclass(frozen=True, slots=True)
class ProgressEvent:
    """Aviso de progresso: `fraction` é o da etapa e `overall` o do trabalho inteiro."""

    step: StepName
    fraction: float
    overall: float
    message: str

    def __post_init__(self) -> None:
        if not 0 <= self.fraction <= 1:
            raise InvalidDataError(f"Progresso: a fração deve estar entre 0 e 1 ({self.fraction}).")
        if not 0 <= self.overall <= 1:
            raise InvalidDataError(
                f"Progresso: o progresso geral deve estar entre 0 e 1 ({self.overall})."
            )


ProgressCallback: TypeAlias = Callable[[ProgressEvent], None]


@dataclass(frozen=True, slots=True)
class SeparationResult:
    """Arquivos gerados pela separação de voz e fundo."""

    voice_path: Path
    background_path: Path


# Progresso de 0 a 1 de uma única etapa.
FractionCallback: TypeAlias = Callable[[float], None]
