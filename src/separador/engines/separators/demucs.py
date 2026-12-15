"""Motor de separação de voz com o Demucs (modelo htdemucs).

O áudio é lido, separado e gravado em trechos (SEPARATION_CHUNK_SECONDS), para
que gravações de horas não precisem caber na memória. Trechos vizinhos se
sobrepõem e são unidos com crossfade linear, o que esconde as emendas. Entre
os trechos o motor informa o progresso e verifica o cancelamento.

Do demucs usa-se apenas o modelo (pretrained.get_model e apply.apply_model);
leitura e gravação de áudio são feitas com soundfile e a reamostragem com julius.
O torch é importado aqui, e não em módulos leves, para não atrasar a abertura da
CLI: o registro (engines/defaults.py) só importa este módulo ao criar o motor.
"""

import gc
import logging
import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import soundfile as sf
import torch
import yaml
from julius.resample import resample_frac

from separador import config
from separador.cancellation import CancelToken
from separador.engines.gpu_fallback import describe_exception, gpu_fallback_reason
from separador.engines.model_cache import (
    cached_hub_file,
    is_connection_error,
    offline_error,
    use_models_dir,
)
from separador.errors import (
    InvalidDataError,
    ModelDownloadError,
    ProcessingCancelled,
    SeparationError,
)
from separador.models import Device, FractionCallback, ModelDownload, SeparationResult

logger = logging.getLogger(__name__)

# Áudio no formato do soundfile: (amostras, canais), float32.
Audio = npt.NDArray[np.float32]


class StemModel(Protocol):
    """Modelo que separa um trecho em stems (o Demucs real ou um falso nos testes)."""

    @property
    def samplerate(self) -> int:
        """Taxa de amostragem em que o modelo trabalha."""
        ...

    @property
    def sources(self) -> Sequence[str]:
        """Nomes dos stems, na ordem em que separate() os devolve."""
        ...

    def separate(self, audio: Audio, device: str) -> npt.NDArray[np.float32]:
        """Recebe (canais, amostras) na taxa do modelo e devolve (stems, canais, amostras).

        Pode lançar torch.cuda.OutOfMemoryError quando `device` é "cuda".
        """
        ...


# --- Divisão em trechos e crossfade -----------------------------------------------


@dataclass(frozen=True, slots=True)
class ChunkSpan:
    """Trecho [start, end) em amostras do áudio de entrada."""

    start: int
    end: int


def plan_chunks(total: int, chunk: int, overlap: int) -> list[ChunkSpan]:
    """Divide `total` amostras em trechos de até `chunk`, sobrepostos em `overlap`.

    Áudio que cabe num trecho vira um trecho só. Exige 0 <= 2 * overlap < chunk,
    para que as sobreposições de um trecho nunca se encontrem.
    """
    if overlap < 0 or 2 * overlap >= chunk:
        raise InvalidDataError(
            f"Trechos inválidos: sobreposição {overlap} para trechos de {chunk} amostras."
        )
    if total <= 0:
        return []
    spans: list[ChunkSpan] = []
    start = 0
    while True:
        end = min(start + chunk, total)
        spans.append(ChunkSpan(start, end))
        if end == total:
            return spans
        start += chunk - overlap


def crossfade_curves(length: int) -> tuple[Audio, Audio]:
    """Curvas lineares (entrada, saída) de `length` amostras que somam exatamente 1."""
    fade_in = ((np.arange(length, dtype=np.float32) + 0.5) / length).astype(np.float32)
    return fade_in, (1.0 - fade_in).astype(np.float32)


class CrossfadeWriter:
    """Une trechos sobrepostos com crossfade e entrega o resultado em ordem, sem repetir."""

    def __init__(self, sink: Callable[[Audio], None]) -> None:
        self._sink = sink
        self._pending: Audio | None = None  # final do trecho anterior, já com fade-out

    def add(self, block: Audio, overlap_before: int, overlap_after: int) -> None:
        """Acrescenta um trecho (amostras, canais) que sobrepõe os vizinhos nessas medidas."""
        if overlap_before + overlap_after > len(block):
            raise InvalidDataError("Trecho menor que as sobreposições.")
        head = block[:overlap_before]
        if overlap_before:
            if self._pending is None or len(self._pending) != overlap_before:
                raise InvalidDataError("Sobreposição incoerente com o trecho anterior.")
            fade_in, _ = crossfade_curves(overlap_before)
            head = self._pending + head * fade_in[:, None]
        body_end = len(block) - overlap_after
        self._sink(np.concatenate([head, block[overlap_before:body_end]]))
        if overlap_after:
            _, fade_out = crossfade_curves(overlap_after)
            self._pending = block[body_end:] * fade_out[:, None]
        else:
            self._pending = None


# --- Conversões de áudio ----------------------------------------------------------


def fit_length(audio: Audio, length: int) -> Audio:
    """Corta ou completa com silêncio para ter exatamente `length` amostras."""
    if len(audio) >= length:
        return audio[:length]
    padding = np.zeros((length - len(audio), audio.shape[1]), dtype=np.float32)
    return np.concatenate([audio, padding])


def resample(audio: Audio, from_rate: int, to_rate: int, length: int) -> Audio:
    """Reamostra (amostras, canais) de `from_rate` para `to_rate`, com `length` amostras."""
    if from_rate != to_rate:
        tensor = torch.from_numpy(np.ascontiguousarray(audio.T))
        converted = resample_frac(tensor, from_rate, to_rate, output_length=length)
        audio = converted.numpy().T.astype(np.float32, copy=False)
    return fit_length(audio, length)


def to_stereo(audio: Audio) -> Audio:
    """Mono vira dois canais iguais; mais de dois canais ficam só com os dois primeiros."""
    if audio.shape[1] == 1:
        return np.repeat(audio, 2, axis=1)
    return audio[:, :2]


def split_stems(
    stems: npt.NDArray[np.float32], sources: Sequence[str]
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """(stems, canais, amostras) → (voz, fundo); o fundo é a soma dos outros stems."""
    if config.DEMUCS_VOICE_STEM not in sources:
        raise SeparationError(
            "O modelo de separação não produz a faixa de voz.",
            detail=f"stems do modelo: {list(sources)}",
        )
    voice_index = list(sources).index(config.DEMUCS_VOICE_STEM)
    others = [i for i in range(len(sources)) if i != voice_index]
    background = stems[others].sum(axis=0) if others else np.zeros_like(stems[voice_index])
    return stems[voice_index], background.astype(np.float32, copy=False)


def to_output_frame(frame: int, input_rate: int) -> int:
    """Posição equivalente, em amostras de SAMPLE_RATE, de uma amostra da entrada."""
    return round(frame * config.SAMPLE_RATE / input_rate)


# --- Modelo Demucs real -----------------------------------------------------------


class _DemucsModel:
    """Adapta um modelo do demucs à interface StemModel."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self._segment = min(config.DEMUCS_SEGMENT_SECONDS, _max_segment(model))

    @property
    def samplerate(self) -> int:
        return int(self._model.samplerate)

    @property
    def sources(self) -> Sequence[str]:
        return tuple(self._model.sources)

    def separate(self, audio: Audio, device: str) -> npt.NDArray[np.float32]:
        from demucs.apply import apply_model

        mix = torch.from_numpy(np.ascontiguousarray(audio)).unsqueeze(0)
        with torch.no_grad():
            estimates = apply_model(
                self._model,
                mix,
                shifts=config.DEMUCS_SHIFTS,
                split=True,
                overlap=config.DEMUCS_OVERLAP,
                segment=self._segment,
                device=device,
                progress=False,
            )
        result: npt.NDArray[np.float32] = estimates[0].cpu().numpy().astype(np.float32)
        return result


def _max_segment(model: Any) -> float:
    """Maior janela aceita pelo modelo (o htdemucs não aceita mais do que treinou)."""
    limit: Any = getattr(model, "max_allowed_segment", None)
    if limit is None:
        limit = getattr(model, "segment", math.inf)
    return float(limit)


def load_demucs_model(name: str = config.DEMUCS_MODEL) -> StemModel:
    """Carrega (e na primeira vez baixa para MODELS_DIR) o modelo pré-treinado."""
    _use_models_dir()
    from demucs.pretrained import get_model

    logger.info("Carregando o modelo de separação %s", name)
    return _DemucsModel(get_model(name))


def is_demucs_model_cached(name: str = config.DEMUCS_MODEL) -> bool:
    """True se o modelo (a definição do conjunto e todos os pesos) já foi baixado.

    Segue o caminho de demucs.hf.get_hf_model, consultando só o cache em MODELS_DIR.
    """
    from demucs.hf import DEFAULT_NAMESPACE, hf_repo_name

    repo_id = f"{DEFAULT_NAMESPACE}/{hf_repo_name(name)}"
    bag_file = cached_hub_file(repo_id, f"{name}.yaml")
    if bag_file is None:
        return False
    signatures = bag_signatures(bag_file.read_text(encoding="utf-8"))
    return bool(signatures) and all(
        cached_hub_file(repo_id, f"{signature}.safetensors") is not None for signature in signatures
    )


def bag_signatures(bag_yaml: str) -> list[str]:
    """Assinaturas dos modelos listados na definição (YAML) de um conjunto do Demucs."""
    bag = yaml.safe_load(bag_yaml)
    models = bag.get("models") if isinstance(bag, dict) else None
    if not isinstance(models, list):
        return []
    return [str(signature) for signature in models]


def demucs_display_name(name: str = config.DEMUCS_MODEL) -> str:
    """Nome do modelo mostrado ao usuário."""
    return f"Demucs {name}"


def _use_models_dir() -> None:
    """Faz o Hugging Face Hub e o torch.hub (legado) guardarem os pesos em MODELS_DIR."""
    use_models_dir()
    torch.hub.set_dir(str(config.MODELS_DIR / "torch"))


# --- Motor -----------------------------------------------------------------------


class DemucsSeparator:
    """Separa voz e fundo com o Demucs; implementa o Protocol Separator."""

    name: str = "demucs"

    def __init__(
        self,
        model_loader: Callable[[], StemModel] = load_demucs_model,
        chunk_seconds: float = config.SEPARATION_CHUNK_SECONDS,
        overlap_seconds: float = config.SEPARATION_CHUNK_OVERLAP_SECONDS,
        is_model_cached: Callable[[], bool] = is_demucs_model_cached,
    ) -> None:
        self._model_loader = model_loader
        self._is_model_cached = is_model_cached
        self._model: StemModel | None = None
        self._chunk_seconds = chunk_seconds
        self._overlap_seconds = overlap_seconds
        self.last_device: Device | None = None
        self.last_fallback_reason: str | None = None

    def separate(
        self,
        audio_path: Path,
        output_dir: Path,
        device: Device,
        on_progress: FractionCallback,
        cancel: CancelToken,
    ) -> SeparationResult:
        """Grava voz e fundo (WAV PCM 16 bits, estéreo, 48 kHz) em `output_dir`.

        Se a GPU falhar em algum trecho, ele é refeito na CPU, que segue até o fim.
        """
        cancel.raise_if_cancelled()
        self.last_device = _resolve_device(device)
        self.last_fallback_reason = None
        result = SeparationResult(
            voice_path=output_dir / config.OUTPUT_VOICE,
            background_path=output_dir / config.OUTPUT_BACKGROUND,
        )
        try:
            self._separate_to(audio_path, result, on_progress, cancel)
        except (ProcessingCancelled, SeparationError, ModelDownloadError):
            _remove_outputs(result)
            raise
        except Exception as exc:
            _remove_outputs(result)
            raise SeparationError(
                "Não foi possível separar a voz do fundo.",
                detail=f"{type(exc).__name__}: {exc}",
            ) from exc
        return result

    def pending_download(self) -> ModelDownload | None:
        """O modelo a baixar antes da separação, ou None se ele já estiver carregado ou no disco."""
        if self._model is not None:
            return None
        try:
            cached = self._is_model_cached()
        except Exception as exc:  # a consulta só decide um aviso; nunca interrompe a etapa
            logger.warning("Não foi possível consultar o cache do modelo de separação: %s", exc)
            return None
        if cached:
            return None
        return ModelDownload(demucs_display_name(), config.DEMUCS_DOWNLOAD_MB)

    def release(self) -> None:
        """Descarta o modelo e devolve ao driver a memória da GPU que o PyTorch guardou."""
        if self._model is None:
            return
        self._model = None
        _free_gpu_memory()
        logger.info("Modelo de separação liberado da memória.")

    def _get_model(self) -> StemModel:
        """Carrega o modelo na primeira vez e o reaproveita depois."""
        if self._model is None:
            try:
                self._model = self._model_loader()
            except Exception as exc:
                if is_connection_error(exc):
                    raise offline_error(demucs_display_name(), exc) from exc
                raise SeparationError(
                    "Não foi possível carregar o modelo de separação. Na primeira vez ele é "
                    "baixado da internet: verifique a conexão e tente de novo.",
                    detail=f"{type(exc).__name__}: {exc}",
                ) from exc
        return self._model

    def _separate_to(
        self,
        audio_path: Path,
        result: SeparationResult,
        on_progress: FractionCallback,
        cancel: CancelToken,
    ) -> None:
        model = self._get_model()
        on_progress(0.0)
        with (
            sf.SoundFile(str(audio_path)) as source,
            _open_output(result.voice_path) as voice_out,
            _open_output(result.background_path) as background_out,
        ):
            input_rate = int(source.samplerate)
            spans = plan_chunks(
                int(source.frames),
                round(self._chunk_seconds * input_rate),
                round(self._overlap_seconds * input_rate),
            )
            if not spans:
                raise SeparationError("O áudio a separar está vazio.")
            logger.info(
                "Separando %s em %d trecho(s) no dispositivo %s",
                audio_path.name,
                len(spans),
                self.last_device,
            )

            def write(block: Audio) -> None:
                voice_out.write(np.clip(block[:, :2], -1.0, 1.0))
                background_out.write(np.clip(block[:, 2:], -1.0, 1.0))

            writer = CrossfadeWriter(write)
            for index, span in enumerate(spans):
                cancel.raise_if_cancelled()
                source.seek(span.start)
                audio = to_stereo(
                    source.read(span.end - span.start, dtype="float32", always_2d=True)
                )
                block = self._process_chunk(model, audio, input_rate, span)
                before, after = _overlaps(spans, index, input_rate)
                writer.add(block, before, after)
                on_progress(span.end / spans[-1].end)

    def _process_chunk(
        self, model: StemModel, audio: Audio, input_rate: int, span: ChunkSpan
    ) -> Audio:
        """Separa um trecho; devolve voz e fundo lado a lado (4 canais) a 48 kHz."""
        model_length = round(len(audio) * model.samplerate / input_rate)
        model_input = resample(audio, input_rate, model.samplerate, model_length)
        stems = self._run_model(model, model_input.T)
        voice, background = split_stems(stems, model.sources)
        block = np.concatenate([voice.T, background.T], axis=1).astype(np.float32, copy=False)
        output_length = to_output_frame(span.end, input_rate) - to_output_frame(
            span.start, input_rate
        )
        return resample(block, model.samplerate, config.SAMPLE_RATE, output_length)

    def _run_model(self, model: StemModel, audio: Audio) -> npt.NDArray[np.float32]:
        """Roda o modelo; qualquer falha na GPU refaz o trecho na CPU, que segue até o fim."""
        if self.last_device is Device.CUDA:
            try:
                return model.separate(audio, "cuda")
            except ProcessingCancelled:
                raise
            except Exception as exc:
                reason = gpu_fallback_reason(exc)
                detail = describe_exception(exc)
            # Fora do except: o traceback já foi liberado e a memória da GPU pode voltar.
            self._fall_back_to_cpu(reason, detail)
        return model.separate(audio, "cpu")

    def _fall_back_to_cpu(self, reason: str, detail: str) -> None:
        _free_gpu_memory()
        logger.warning("Separação: %s Detalhe: %s", reason, detail)
        self.last_device = Device.CPU
        self.last_fallback_reason = reason


def _free_gpu_memory() -> None:
    """Coleta o lixo e esvazia o cache de memória da GPU do PyTorch (sem GPU, nada faz)."""
    gc.collect()
    try:
        torch.cuda.empty_cache()
    except Exception as exc:  # com o CUDA quebrado, até liberar a memória pode falhar
        logger.debug("torch.cuda.empty_cache falhou: %s", exc)


def _overlaps(spans: Sequence[ChunkSpan], index: int, input_rate: int) -> tuple[int, int]:
    """Sobreposição (antes, depois) do trecho `index`, em amostras de saída."""
    span = spans[index]
    before = 0
    after = 0
    if index > 0:
        previous_end = to_output_frame(spans[index - 1].end, input_rate)
        before = previous_end - to_output_frame(span.start, input_rate)
    if index + 1 < len(spans):
        next_start = to_output_frame(spans[index + 1].start, input_rate)
        after = to_output_frame(span.end, input_rate) - next_start
    return before, after


def _resolve_device(device: Device) -> Device:
    """AUTO vira CUDA se o PyTorch enxergar uma GPU, senão CPU."""
    if device is Device.AUTO:
        return Device.CUDA if torch.cuda.is_available() else Device.CPU
    return device


@contextmanager
def _open_output(path: Path) -> Iterator[sf.SoundFile]:
    """Abre um WAV PCM 16 bits estéreo em SAMPLE_RATE para gravação."""
    with sf.SoundFile(
        str(path),
        mode="w",
        samplerate=config.SAMPLE_RATE,
        channels=config.AUDIO_CHANNELS,
        subtype="PCM_16",
        format="WAV",
    ) as file:
        yield file


def _remove_outputs(result: SeparationResult) -> None:
    for path in (result.voice_path, result.background_path):
        path.unlink(missing_ok=True)
