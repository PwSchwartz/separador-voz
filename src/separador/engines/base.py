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
- motores não baixam modelos: o pipeline baixa antes, pelo ModelStore, os que faltam no
  disco, sempre na revisão fixada em config.py. Se mesmo assim o modelo não estiver
  completo, o motor lança ModelDownloadError (e não a subclasse do método), sem tentar a
  CPU: o problema não depende do dispositivo;
- `release()` descarta o modelo carregado e devolve a memória (inclusive a da
  GPU); a próxima chamada carrega o modelo de novo. Chamar mais de uma vez, ou
  antes de qualquer uso, não tem efeito nem lança erro.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from separador.cancellation import CancelToken
from separador.models import (
    AiModel,
    BytesCallback,
    Device,
    FractionCallback,
    GlossaryTerm,
    ModelStatus,
    Precision,
    SeparationResult,
    Transcript,
    TranslationQuality,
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
        hotwords: Sequence[str] = (),
    ) -> Transcript:
        """Transcreve `audio_path` (normalmente a faixa de voz já separada).

        `language` é o código do idioma falado ou None para detectar
        automaticamente; `precision` escolhe o tamanho do modelo. `hotwords` são
        nomes e termos que podem aparecer na fala, para o modelo reconhecê-los
        melhor. Devolve a transcrição com o idioma (detectado ou informado), os segmentos e as
        palavras com tempos em segundos.

        Lança TranscriptionError em caso de falha e ProcessingCancelled se o
        cancelamento for pedido.
        """
        ...

    def release(self) -> None:
        """Libera o modelo e a memória que ele ocupa (pode ser chamado várias vezes)."""
        ...


class Diarizer(Protocol):
    """Descobre quem diz cada palavra de uma transcrição (diarização).

    Roda sempre na CPU: é rápido nela, e assim não disputa a memória da GPU.
    """

    name: str

    def identify(
        self,
        audio_path: Path,
        transcript: Transcript,
        on_progress: FractionCallback,
        cancel: CancelToken,
    ) -> tuple[int, ...]:
        """Número de quem diz cada palavra de `transcript.words`, na mesma ordem.

        `audio_path` é a faixa de voz já separada, a mesma que foi transcrita. As pessoas são
        numeradas a partir de 1, na ordem em que falam pela primeira vez.

        Lança DiarizationError em caso de falha e ProcessingCancelled se o
        cancelamento for pedido.
        """
        ...

    def release(self) -> None:
        """Libera os modelos e a memória que eles ocupam (pode ser chamado várias vezes)."""
        ...


class Translator(Protocol):
    """Traduz textos curtos (as frases da legenda) entre idiomas."""

    name: str
    last_device: Device | None
    last_fallback_reason: str | None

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
        """Traduz cada texto de `source_language` para `target_language`, sem pivô.

        `source_language` None quer dizer desconhecido; `quality` escolhe o modelo, e
        `glossary` traz os termos que têm tradução fixa ou devem ser mantidos.

        Devolve uma lista com a mesma quantidade de itens e na mesma ordem de
        `texts`: o item i é a tradução de texts[i], ou "" se o modelo não conseguiu
        traduzir esse texto (uma frase ruim não derruba a legenda inteira).

        Lança TranslationError em caso de falha e ProcessingCancelled se o
        cancelamento for pedido.
        """
        ...

    def release(self) -> None:
        """Libera o modelo e a memória que ele ocupa (pode ser chamado várias vezes)."""
        ...


class ModelStore(Protocol):
    """Modelos de IA guardados no disco: o que existe, o que falta e como baixar.

    Consultar (`models`, `status`, `disk_usage`) não acessa a rede nem carrega as
    bibliotecas de IA.
    """

    def models(self) -> tuple[AiModel, ...]:
        """Todos os modelos que o aplicativo pode usar."""
        ...

    def status(self) -> tuple[ModelStatus, ...]:
        """Situação de cada modelo no disco, na ordem de `models`."""
        ...

    def disk_usage(self) -> int:
        """Bytes ocupados por tudo o que foi baixado, inclusive downloads pela metade."""
        ...

    def check_connection(self, model: AiModel, cancel: CancelToken) -> None:
        """Verifica em poucos segundos se dá para baixar `model`.

        Lança ModelDownloadError se não houver conexão e ProcessingCancelled se o
        cancelamento for pedido.
        """
        ...

    def download(self, model: AiModel, on_progress: BytesCallback, cancel: CancelToken) -> None:
        """Baixa `model`, continuando de onde um download anterior parou.

        O progresso é em bytes (recebidos e total). Interrompido por erro
        (ModelDownloadError) ou cancelamento (ProcessingCancelled), o que já chegou fica
        guardado, e o modelo só passa a constar como baixado quando está completo.
        """
        ...

    def delete_all(self) -> None:
        """Apaga todos os modelos do disco; lança ModelStorageError se não conseguir."""
        ...
