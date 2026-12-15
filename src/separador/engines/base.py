"""Interfaces (typing.Protocol) que todo motor de IA deve implementar.

Regras comuns a todos os motores:
- `name` identifica o motor no registro (engines/registry.py) e nos logs;
- o motor deve chamar `cancel.raise_if_cancelled()` periodicamente, para que o
  usuário possa interromper o processamento; nesse caso ProcessingCancelled
  é propagado sem ser convertido em outro erro;
- falhas do motor são lançadas como a subclasse de SeparadorError indicada em
  cada método, com mensagem em português e detalhe técnico em `detail`;
- motores que usam GPU voltam para a CPU diante de qualquer falha da GPU (com
  aviso no log) e só lançam erro se a CPU também falhar; o cancelamento nunca
  dispara essa volta. Depois de cada chamada, `last_device` diz o dispositivo
  efetivamente usado (CPU ou CUDA) e `last_fallback_reason` explica, em
  português, por que a GPU foi abandonada (None se não foi);
- na primeira vez o motor baixa o modelo da internet. Sem conexão para isso, lança
  ModelDownloadError (e não a subclasse do método), sem tentar a CPU: o download não
  depende do dispositivo. `pending_download()` informa, antes da etapa e sem acessar a
  rede, se esse download ainda vai acontecer; na dúvida devolve None, nunca lança erro;
- `release()` descarta o modelo carregado e devolve a memória (inclusive a da
  GPU); a próxima chamada carrega o modelo de novo. Chamar mais de uma vez, ou
  antes de qualquer uso, não tem efeito nem lança erro.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from separador.cancellation import CancelToken
from separador.models import (
    Device,
    FractionCallback,
    ModelDownload,
    Precision,
    SeparationResult,
    Transcript,
)


class Separator(Protocol):
    """Separa a voz do restante do áudio (música, efeitos, ambiente)."""

    name: str
    last_device: Device | None
    last_fallback_reason: str | None

    def separate(
        self,
        audio_path: Path,
        output_dir: Path,
        device: Device,
        on_progress: FractionCallback,
        cancel: CancelToken,
    ) -> SeparationResult:
        """Separa `audio_path` em dois arquivos WAV gravados em `output_dir`.

        Recebe o áudio já extraído, a pasta de saída (que já existe), o
        dispositivo desejado, um callback de progresso (0 a 1) e o sinal de
        cancelamento. Devolve os caminhos da voz e do fundo.

        Lança SeparationError em caso de falha e ProcessingCancelled se o
        cancelamento for pedido.
        """
        ...

    def pending_download(self) -> ModelDownload | None:
        """Modelo que `separate` ainda vai baixar, ou None se ele já estiver no disco."""
        ...

    def release(self) -> None:
        """Libera o modelo e a memória que ele ocupa (pode ser chamado várias vezes)."""
        ...


class Transcriber(Protocol):
    """Transcreve a fala de um áudio, com tempos por palavra."""

    name: str
    last_device: Device | None
    last_fallback_reason: str | None

    def transcribe(
        self,
        audio_path: Path,
        language: str | None,
        precision: Precision,
        device: Device,
        on_progress: FractionCallback,
        cancel: CancelToken,
    ) -> Transcript:
        """Transcreve `audio_path` (normalmente a faixa de voz já separada).

        `language` é o código do idioma falado ou None para detectar
        automaticamente; `precision` escolhe o tamanho do modelo. Devolve a
        transcrição com o idioma (detectado ou informado), os segmentos e as
        palavras com tempos em segundos.

        Lança TranscriptionError em caso de falha e ProcessingCancelled se o
        cancelamento for pedido.
        """
        ...

    def pending_download(self, precision: Precision) -> ModelDownload | None:
        """Modelo da `precision` que `transcribe` ainda vai baixar; None se já estiver no disco."""
        ...

    def release(self) -> None:
        """Libera o modelo e a memória que ele ocupa (pode ser chamado várias vezes)."""
        ...


class Translator(Protocol):
    """Traduz textos curtos (as linhas de legenda) entre idiomas."""

    name: str

    def translate(
        self,
        texts: Sequence[str],
        source_language: str,
        target_language: str,
        cancel: CancelToken,
    ) -> list[str]:
        """Traduz cada texto de `source_language` para `target_language`.

        Devolve uma lista com a mesma quantidade de itens e na mesma ordem de
        `texts`: o item i é a tradução de texts[i].

        Lança TranslationError em caso de falha e ProcessingCancelled se o
        cancelamento for pedido.
        """
        ...
