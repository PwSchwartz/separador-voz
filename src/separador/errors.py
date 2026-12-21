"""Exceções do projeto; todas herdam de SeparadorError."""


class SeparadorError(Exception):
    """Erro base do projeto.

    `user_message` é o texto em português mostrado na interface; `detail` é a
    informação técnica destinada ao log.
    """

    def __init__(self, user_message: str, detail: str | None = None) -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.detail = detail

    def __str__(self) -> str:
        if self.detail:
            return f"{self.user_message} ({self.detail})"
        return self.user_message


class InvalidDataError(SeparadorError):
    """Dados internos inválidos (por exemplo, tempos incoerentes em um modelo)."""


class InvalidInputError(SeparadorError):
    """Arquivo ou parâmetro de entrada fornecido pelo usuário é inválido."""


class FFmpegNotFoundError(SeparadorError):
    """O FFmpeg não foi encontrado no sistema."""


class AudioExtractionError(SeparadorError):
    """Falha ao extrair o áudio do arquivo de entrada."""


class SeparationError(SeparadorError):
    """Falha ao separar voz e fundo."""


class TranscriptionError(SeparadorError):
    """Falha ao transcrever o áudio."""


class DiarizationError(SeparadorError):
    """Falha ao descobrir quem diz cada fala."""


class ModelDownloadError(SeparadorError):
    """Falha ao baixar um modelo de IA (em geral, falta de conexão)."""


class ModelStorageError(SeparadorError):
    """Falha ao apagar os modelos de IA guardados no disco."""


class SubtitleError(SeparadorError):
    """Falha ao montar ou gravar a legenda."""


class ExportError(SeparadorError):
    """Falha ao gravar os arquivos finais na pasta de saída."""


class TranslationError(SeparadorError):
    """Falha ao traduzir a legenda."""


class HardwareError(SeparadorError):
    """Hardware insuficiente ou indisponível para a configuração pedida."""


class PreferencesError(SeparadorError):
    """Falha ao gravar as preferências do usuário."""


class GlossaryError(SeparadorError):
    """Falha ao ler, gravar, importar ou exportar um glossário."""


class SavedJobError(SeparadorError):
    """Falha ao ler ou gravar o trabalho salvo (trabalho.json) de uma pasta de saída."""


class ProcessingCancelled(SeparadorError):  # noqa: N818 - nome definido pelo roteiro
    """O processamento foi cancelado pelo usuário."""
