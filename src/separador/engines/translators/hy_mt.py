"""Motor de tradução com o Hy-MT3 (Tencent), em GGUF Q4, pelo llama.cpp.

Dois tamanhos, escolhidos pela qualidade pedida: 1.8B (padrão) e 7B ("tradução natural").
A tradução é sempre direta, sem passar pelo inglês. O pedido segue o formato da ficha do
modelo: em inglês, com o nome do idioma de destino por extenso e sem mensagem de sistema.

Qualquer falha da GPU faz a tradução inteira ser refeita na CPU, com o mesmo modelo.
"""

import logging
import re
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from typing import Protocol

from separador import config
from separador.cancellation import CancelToken
from separador.engines.gpu_fallback import describe_exception, gpu_fallback_reason
from separador.engines.model_cache import require_model_dir
from separador.engines.model_catalog import HY_MT_ENGINE, HY_MT_SOURCES
from separador.engines.translators.llama_server import LlamaServer, find_llama_server
from separador.errors import ModelDownloadError, ProcessingCancelled, TranslationError
from separador.hardware import detect_hardware
from separador.models import Device, FractionCallback, GlossaryTerm, TranslationQuality

logger = logging.getLogger(__name__)


class ServerLike(Protocol):
    """O que o motor usa do LlamaServer (os testes trocam por um falso)."""

    def complete(self, prompt: str) -> str: ...

    def close(self) -> None: ...


ServerFactory = Callable[[TranslationQuality, Device, CancelToken], ServerLike]


# --- Pedido ao modelo ----------------------------------------------------------------


def build_prompt(text: str, target_language: str, glossary: Sequence[GlossaryTerm] = ()) -> str:
    """Pedido no formato da ficha do modelo, com os termos do glossário que estão no texto."""
    target = config.HY_MT_LANGUAGE_NAMES[target_language]
    terms = [term for term in glossary if has_term(text, term.source)]
    if not terms:
        return (
            f"Translate the following text into {target}. Note that you should only output the "
            f"translated result without any additional explanation:\n\n{text}"
        )
    references = "\n".join(f"{term.source} translates to {term.target}" for term in terms)
    return (
        f"Reference the following translations:\n{references}\n\n"
        f"Translate the following text into {target}. Note that you must ONLY output the "
        f"translated result without any additional explanation:\n\n{text}"
    )


def has_term(text: str, term: str) -> bool:
    """Indica se o termo está no texto, sem diferenciar maiúsculas.

    Nos alfabetos com espaços, só como palavra inteira: "chest" não está em "orchestra".
    """
    start = r"(?<!\w)" if term[0].isascii() else ""
    end = r"(?!\w)" if term[-1].isascii() else ""
    return re.search(start + re.escape(term) + end, text, re.IGNORECASE) is not None


# --- Motor ---------------------------------------------------------------------------


def start_server(quality: TranslationQuality, device: Device, cancel: CancelToken) -> ServerLike:
    """Abre o llama-server com o modelo da revisão fixada, já baixado em MODELS_DIR."""
    source = HY_MT_SOURCES[quality]
    folder = require_model_dir(source.model.name, source.pin)
    return LlamaServer(find_llama_server(), folder / source.pin.files[0].name, device, cancel)


class HyMtTranslator:
    """Traduz com o Hy-MT3; implementa o Protocol Translator."""

    name: str = HY_MT_ENGINE

    def __init__(self, server_factory: ServerFactory = start_server) -> None:
        self._server_factory = server_factory
        self._server: ServerLike | None = None
        self._loaded: tuple[TranslationQuality, Device] | None = None
        self.last_device: Device | None = None
        self.last_fallback_reason: str | None = None

    def translate(
        self,
        texts: Sequence[str],
        source_language: str | None,
        target_language: str,
        quality: TranslationQuality,
        device: Device,
        on_progress: FractionCallback,
        cancel: CancelToken,
        glossary: Sequence[GlossaryTerm] = (),
    ) -> list[str]:
        """Traduz cada texto; o modelo descobre sozinho o idioma de origem."""
        cancel.raise_if_cancelled()
        if target_language not in config.HY_MT_LANGUAGE_NAMES:
            raise TranslationError(f"Idioma de destino não disponível: {target_language}.")
        self.last_device = _resolve_device(device)
        self.last_fallback_reason = None
        prompts = [build_prompt(text, target_language, glossary) for text in texts]
        try:
            return self._translate_with_fallback(prompts, quality, on_progress, cancel)
        except (ProcessingCancelled, TranslationError, ModelDownloadError):
            raise
        except Exception as exc:
            raise TranslationError(
                "Não foi possível traduzir a legenda.", detail=f"{type(exc).__name__}: {exc}"
            ) from exc

    def _translate_with_fallback(
        self,
        prompts: Sequence[str],
        quality: TranslationQuality,
        on_progress: FractionCallback,
        cancel: CancelToken,
    ) -> list[str]:
        """Tenta a GPU; qualquer falha dela encerra o programa e refaz tudo na CPU."""
        if self.last_device is Device.CUDA:
            try:
                return self._translate_on(prompts, quality, Device.CUDA, on_progress, cancel)
            except (ProcessingCancelled, ModelDownloadError):  # a CPU não resolveria
                raise
            except Exception as exc:
                reason = gpu_fallback_reason(exc)
                logger.warning("Tradução: %s Detalhe: %s", reason, describe_exception(exc))
            self.last_device = Device.CPU
            self.last_fallback_reason = reason
        return self._translate_on(prompts, quality, Device.CPU, on_progress, cancel)

    def _translate_on(
        self,
        prompts: Sequence[str],
        quality: TranslationQuality,
        device: Device,
        on_progress: FractionCallback,
        cancel: CancelToken,
    ) -> list[str]:
        on_progress(0.0)
        server = self._get_server(quality, device, cancel)
        try:
            return self._complete_all(server, prompts, on_progress, cancel)
        except BaseException:
            # Encerrar o programa também derruba os pedidos que ainda estavam em andamento.
            self.release()
            raise

    def _complete_all(
        self,
        server: ServerLike,
        prompts: Sequence[str],
        on_progress: FractionCallback,
        cancel: CancelToken,
    ) -> list[str]:
        """Faz vários pedidos ao mesmo tempo e devolve as respostas na ordem dos textos."""
        total = sum(map(len, prompts))
        done = 0
        executor = ThreadPoolExecutor(config.HY_MT_PARALLEL_REQUESTS, "traducao")
        try:
            futures: dict[Future[str], int] = {
                executor.submit(server.complete, prompt): len(prompt) for prompt in prompts
            }
            pending = set(futures)
            while pending:
                cancel.raise_if_cancelled()
                finished, pending = wait(
                    pending, config.LLAMA_POLL_SECONDS, return_when=FIRST_COMPLETED
                )
                for future in finished:
                    future.result()  # propaga a falha do pedido
                    done += futures[future]
                if finished:
                    on_progress(done / total)
            return [future.result() for future in futures]
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def release(self) -> None:
        """Encerra o programa, o que devolve a memória, inclusive a da GPU."""
        server, self._server, self._loaded = self._server, None, None
        if server is not None:
            server.close()
            logger.info("Modelo de tradução liberado da memória.")

    def _get_server(
        self, quality: TranslationQuality, device: Device, cancel: CancelToken
    ) -> ServerLike:
        """Servidor com este modelo neste dispositivo; troca o que estiver aberto, se preciso."""
        if self._server is None or self._loaded != (quality, device):
            self.release()
            self._server = self._server_factory(quality, device, cancel)
            self._loaded = (quality, device)
        return self._server


def _resolve_device(device: Device) -> Device:
    if device is Device.AUTO:
        return Device.CUDA if detect_hardware().gpus else Device.CPU
    return device
