"""Interface de linha de comando (v1), feita com Typer e rich.

Fina: traduz os argumentos para JobConfig, chama o Pipeline e mostra o resultado.
O pipeline roda numa thread separada para que o Ctrl+C só acione o CancelToken
(e espere a limpeza); um segundo Ctrl+C força a saída.
"""

import io
import logging
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated, TypeVar

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table
from rich.text import Text

from separador import config
from separador.cancellation import CancelToken
from separador.errors import (
    GlossaryError,
    InvalidDataError,
    InvalidInputError,
    ProcessingCancelled,
    SeparadorError,
)
from separador.formatting import format_bytes, format_corrections
from separador.glossaries.csv_file import read_csv, write_csv
from separador.glossaries.store import GlossaryStore, filename_for
from separador.hardware import choose_device, detect_hardware, natural_translation_problem
from separador.logging_setup import configure_logging
from separador.model_manager import (
    ModelManager,
    ModelsOverview,
    model_usage,
    speaker_models_bytes,
    status_text,
)
from separador.models import (
    AiModel,
    Device,
    DownloadProgress,
    Glossary,
    HardwareInfo,
    JobConfig,
    JobResult,
    MediaInfo,
    OutputSelection,
    Precision,
    ProgressEvent,
    RebuildResult,
    SavedJob,
    SpeakerChoices,
    SubtitleRules,
    SubtitleTranslationJob,
    SubtitleTranslationResult,
    TranslationQuality,
    UpdateCheck,
    UpdateStatus,
)
from separador.pipeline import (
    REPORTED_TO_CALLER,
    UNEXPECTED_ERROR_MESSAGE,
    Pipeline,
    PipelineRunner,
    inspect_media,
)
from separador.saved_jobs import load_job, output_folder_of
from separador.steps.download_models import download_message
from separador.subtitle_rebuild import SubtitleRebuilder, SubtitleRebuildRunner, summaries_of
from separador.translation_job import SubtitleTranslationRunner, SubtitleTranslator
from separador.updates import check_for_update

logger = logging.getLogger(__name__)

T = TypeVar("T")


def use_utf8_output() -> None:
    """Saída sempre em UTF-8, com ou sem redirecionamento.

    No console do Windows o Python já usa UTF-8; redirecionada para um arquivo ou
    pipe, usaria a página de código do sistema (cp1252) e estragaria os acentos.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper) and stream.encoding.lower() != "utf-8":
            stream.reconfigure(encoding="utf-8")


use_utf8_output()


# Fábrica do pipeline; os testes trocam por uma que devolve um pipeline falso.
pipeline_factory: Callable[[], PipelineRunner] = Pipeline
# O mesmo para os modelos baixados (`separador modelos`).
model_manager_factory: Callable[[], ModelManager] = ModelManager
# E para a tradução de um .srt (`separador traduzir`).
subtitle_translator_factory: Callable[[], SubtitleTranslationRunner] = SubtitleTranslator
# E para os glossários (`separador glossarios` e --glossario).
glossary_store_factory: Callable[[], GlossaryStore] = GlossaryStore
# E para refazer as legendas de uma pasta já processada (`separador refazer`).
subtitle_rebuilder_factory: Callable[[], SubtitleRebuildRunner] = SubtitleRebuilder
# E para a consulta à página de versões (`separador atualizacoes`).
update_checker: Callable[[], UpdateCheck] = check_for_update


class PrecisionOption(StrEnum):
    """Valores aceitos em --precisao."""

    FAST = "rapida"
    BALANCED = "equilibrada"
    MAX = "maxima"


class DeviceOption(StrEnum):
    """Valores aceitos em --dispositivo."""

    AUTO = "auto"
    CUDA = "gpu"
    CPU = "cpu"


class TranslationOption(StrEnum):
    """Valores aceitos em --traducao."""

    STANDARD = "padrao"
    NATURAL = "natural"


DEVICE_LABELS: dict[Device, str] = {Device.CUDA: "GPU (CUDA)", Device.CPU: "CPU"}
_DEFAULT_RULES = SubtitleRules()
# Nomes usuais de variantes → o código usado aqui.
_LANGUAGE_ALIASES = {"pt-br": "pt", "zh-cn": "zh", "zh-hans": "zh"}
_LANGUAGE_CODES = ", ".join(config.SPOKEN_LANGUAGES)
_NATURAL_HELP = (
    "Usar o modelo de tradução maior: texto mais natural, mais lento; exige GPU com "
    f"{config.TRANSLATION_MIN_VRAM_GB[TranslationQuality.NATURAL]:.0f} GB de VRAM ou mais."
)
_GLOSSARY_HELP = (
    "Nomes e termos do jogo: um glossário de `separador glossarios` ou um arquivo .csv."
)
_SPEAKERS_SIZE = format_bytes(speaker_models_bytes())
_CSV_SUFFIX = ".csv"


def parse_language(value: str) -> str:
    """Código de um dos idiomas com tradução; aceita maiúsculas e nomes como pt-BR."""
    code = value.strip().lower().replace("_", "-")
    code = _LANGUAGE_ALIASES.get(code, code)
    if code not in config.SPOKEN_LANGUAGES:
        raise typer.BadParameter(
            f"idioma “{value}” não disponível. Use um destes: {_LANGUAGE_CODES}."
        )
    return code


app = typer.Typer(
    name="separador",
    help=(
        f"{config.APP_NAME}: separa a voz do fundo em gravações de gameplay e gera legendas .srt."
    ),
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
    context_settings={"help_option_names": ["-h", "--help", "--ajuda"]},
)

models_app = typer.Typer(help="Lista os modelos de IA baixados ou baixa os que faltam.")
app.add_typer(models_app, name="modelos")
glossaries_app = typer.Typer(help="Lista, importa e exporta os glossários de nomes e termos.")
app.add_typer(glossaries_app, name="glossarios")


class ForcedExitRequestError(Exception):
    """Segundo Ctrl+C: sair sem esperar a limpeza."""


@dataclass(frozen=True, slots=True)
class JobOptions:
    """Opções de `processar` comuns a todos os vídeos."""

    output_dir: Path | None
    track: int | None
    language: str | None
    target_language: str | None
    quality: TranslationQuality
    precision: PrecisionOption
    device: DeviceOption
    outputs: OutputSelection
    rules: SubtitleRules
    keep_work_files: bool
    glossary: Glossary | None = None
    split_speakers: bool = False


@dataclass(frozen=True, slots=True)
class VideoOutcome:
    """Resultado do processamento de um vídeo na linha de comando."""

    video: Path
    result: JobResult | None = None
    error: SeparadorError | None = None
    cancelled: bool = False


# --- Comandos --------------------------------------------------------------------------


def show_version(value: bool) -> None:
    if value:
        typer.echo(f"{config.APP_NAME} {config.APP_VERSION}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "--versao",
            help="Mostra o nome e a versão do aplicativo.",
            callback=show_version,
            is_eager=True,
        ),
    ] = False,
) -> None:
    """Separa a voz do fundo em gravações de gameplay e gera legendas .srt."""


@app.command("processar")
def process(
    videos: Annotated[
        list[Path],
        typer.Argument(metavar="VIDEO", help="Um ou mais vídeos, processados em sequência."),
    ],
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--saida",
            metavar="PASTA",
            help="Onde criar a pasta de cada vídeo (padrão: a pasta do próprio vídeo).",
        ),
    ] = None,
    track: Annotated[
        int | None,
        typer.Option(
            "--faixa",
            metavar="N",
            min=0,
            help="Índice da faixa de áudio, como em `separador faixas` (padrão: automático).",
        ),
    ] = None,
    language: Annotated[
        str | None,
        typer.Option(
            "--idioma", metavar="CODIGO", help="Idioma falado, como pt ou en (padrão: detectar)."
        ),
    ] = None,
    target_language: Annotated[
        str | None,
        typer.Option(
            "--traduzir",
            metavar="CODIGO",
            parser=parse_language,
            help=f"Gravar também a legenda traduzida para este idioma ({_LANGUAGE_CODES}).",
        ),
    ] = None,
    natural: Annotated[bool, typer.Option("--traducao-natural", help=_NATURAL_HELP)] = False,
    glossary: Annotated[
        str | None,
        typer.Option("--glossario", metavar="NOME|CSV", help=_GLOSSARY_HELP),
    ] = None,
    split_speakers: Annotated[
        bool,
        typer.Option(
            "--separar-falantes",
            help="Separar as falas da legenda por pessoa: bloco novo quando muda quem fala. "
            f"Na primeira vez, baixa cerca de {_SPEAKERS_SIZE}.",
        ),
    ] = False,
    precision: Annotated[
        PrecisionOption,
        typer.Option("--precisao", case_sensitive=False, help="Precisão da transcrição."),
    ] = PrecisionOption.BALANCED,
    device: Annotated[
        DeviceOption,
        typer.Option("--dispositivo", case_sensitive=False, help="Onde rodar os modelos de IA."),
    ] = DeviceOption.AUTO,
    no_voice: Annotated[bool, typer.Option("--sem-voz", help="Não gravar voz.wav.")] = False,
    no_background: Annotated[
        bool, typer.Option("--sem-fundo", help="Não gravar fundo.wav.")
    ] = False,
    no_subtitles: Annotated[
        bool, typer.Option("--sem-legenda", help="Não gerar legenda.srt (nem transcrever).")
    ] = False,
    max_chars: Annotated[
        int,
        typer.Option(
            "--max-caracteres",
            metavar="N",
            min=1,
            help=f"Caracteres por linha. {config.SUBTITLE_LANGUAGE_LIMITS_HINT}",
        ),
    ] = _DEFAULT_RULES.max_chars_per_line,
    max_lines: Annotated[
        int, typer.Option("--linhas", metavar="N", min=1, help="Linhas por bloco de legenda.")
    ] = _DEFAULT_RULES.max_lines,
    keep_work_files: Annotated[
        bool,
        typer.Option("--manter-temporarios", help="Manter a pasta .trabalho, para depuração."),
    ] = False,
    details: Annotated[
        bool,
        typer.Option("--detalhes", help="Mostrar o log no console e o detalhe técnico dos erros."),
    ] = False,
) -> None:
    """Separa voz e fundo e gera a legenda de um ou mais vídeos."""
    try:
        outputs = OutputSelection(not no_voice, not no_background, not no_subtitles)
        rules = SubtitleRules(max_chars_per_line=max_chars, max_lines=max_lines)
    except InvalidDataError as error:
        raise typer.BadParameter(error.user_message) from error
    if target_language is not None and no_subtitles:
        raise typer.BadParameter("--traduzir não combina com --sem-legenda.")
    if natural and target_language is None:
        raise typer.BadParameter("--traducao-natural precisa de --traduzir.")
    if glossary is not None and no_subtitles:
        raise typer.BadParameter("--glossario não combina com --sem-legenda.")
    if split_speakers and no_subtitles:
        raise typer.BadParameter("--separar-falantes não combina com --sem-legenda.")
    console = Console()
    log_path = setup_logging(console, details)
    try:
        options = JobOptions(
            output_dir, track, language, target_language, quality_for(natural), precision, device,
            outputs, rules, keep_work_files, find_glossary(glossary), split_speakers,
        )  # fmt: skip
        jobs = [build_job(video, options) for video in videos]
        pipeline = pipeline_factory()
        outcomes = process_videos(pipeline, jobs, console, details, log_path)
    except SeparadorError as error:
        show_error(console, error, details, log_path)
        raise typer.Exit(config.EXIT_ERROR) from error
    except ForcedExitRequestError:
        console.print(
            Text("Saída forçada: arquivos temporários podem ter ficado na pasta.", "yellow")
        )
        raise typer.Exit(config.EXIT_CANCELLED) from None
    if len(jobs) > 1:
        show_batch_summary(console, jobs, outcomes)
    raise typer.Exit(exit_code(outcomes))


@app.command("traduzir")
def translate(
    subtitle: Annotated[
        Path, typer.Argument(metavar="LEGENDA", help="Legenda .srt a traduzir (em UTF-8).")
    ],
    target_language: Annotated[
        str,
        typer.Option(
            "--para",
            metavar="CODIGO",
            parser=parse_language,
            help=f"Idioma da tradução ({_LANGUAGE_CODES}).",
        ),
    ],
    source_language: Annotated[
        str | None,
        typer.Option(
            "--de",
            metavar="CODIGO",
            parser=parse_language,
            help="Idioma da legenda (padrão: descobrir pelo texto).",
        ),
    ] = None,
    natural: Annotated[bool, typer.Option("--traducao-natural", help=_NATURAL_HELP)] = False,
    glossary: Annotated[
        str | None,
        typer.Option("--glossario", metavar="NOME|CSV", help=_GLOSSARY_HELP),
    ] = None,
    device: Annotated[
        DeviceOption,
        typer.Option("--dispositivo", case_sensitive=False, help="Onde rodar o modelo."),
    ] = DeviceOption.AUTO,
    max_chars: Annotated[
        int,
        typer.Option(
            "--max-caracteres",
            metavar="N",
            min=1,
            help=f"Caracteres por linha. {config.SUBTITLE_LANGUAGE_LIMITS_HINT}",
        ),
    ] = _DEFAULT_RULES.max_chars_per_line,
    max_lines: Annotated[
        int, typer.Option("--linhas", metavar="N", min=1, help="Linhas por bloco de legenda.")
    ] = _DEFAULT_RULES.max_lines,
    details: Annotated[
        bool,
        typer.Option("--detalhes", help="Mostrar o log no console e o detalhe técnico dos erros."),
    ] = False,
) -> None:
    """Traduz uma legenda .srt que já existe, como uma corrigida à mão."""
    console = Console()
    log_path = setup_logging(console, details)
    cancel = CancelToken()
    try:
        job = SubtitleTranslationJob(
            input_path=subtitle.expanduser().resolve(),
            target_language=target_language,
            source_language=source_language,
            quality=quality_for(natural),
            device=Device[device.name],
            subtitle_rules=SubtitleRules(max_chars_per_line=max_chars, max_lines=max_lines),
            glossary=find_glossary(glossary),
        )
        result = run_subtitle_translation(subtitle_translator_factory(), job, cancel, console)
    except ForcedExitRequestError:
        raise typer.Exit(config.EXIT_CANCELLED) from None
    except SeparadorError as error:
        if isinstance(error, ProcessingCancelled) or cancel.is_cancelled:
            console.print(Text("Cancelado.", "bold yellow"))
            raise typer.Exit(config.EXIT_CANCELLED) from error
        show_error(console, error, details, log_path)
        raise typer.Exit(config.EXIT_ERROR) from error
    show_translation(console, result)


@app.command("falantes")
def speakers(
    folder: Annotated[
        Path, typer.Argument(metavar="PASTA", help="Pasta de saída de um vídeo já processado.")
    ],
) -> None:
    """Lista as pessoas que falam na legenda de um vídeo já processado."""
    console = Console()
    log_path = setup_logging(console, details=False)
    try:
        job = load_job(output_folder_of(folder.expanduser().resolve()))
    except SeparadorError as error:
        show_error(console, error, False, log_path)
        raise typer.Exit(config.EXIT_ERROR) from error
    if not job.speakers:
        console.print(NO_SPEAKERS_MESSAGE)
        return
    console.print(speakers_table(job))
    if job.choices.show_names:
        console.print("O nome de quem fala aparece na legenda.")


@app.command("refazer")
def rebuild(
    folder: Annotated[
        Path, typer.Argument(metavar="PASTA", help="Pasta de saída de um vídeo já processado.")
    ],
    exclude: Annotated[
        str | None,
        typer.Option(
            "--excluir", metavar="N,N", help="Pessoas que saem da legenda, como em `falantes`."
        ),
    ] = None,
    merge: Annotated[
        list[str] | None,
        typer.Option(
            "--juntar",
            metavar="N+N",
            help="Pessoas que são uma só (por exemplo, 3+7); pode se repetir.",
        ),
    ] = None,
    names: Annotated[
        list[str] | None,
        typer.Option("--nome", metavar="N=NOME", help="Nome de uma pessoa; pode se repetir."),
    ] = None,
    show_names: Annotated[
        bool,
        typer.Option(
            "--mostrar-nomes", help="Escrever o nome de quem fala no começo da fala: [Thom] …"
        ),
    ] = False,
    details: Annotated[
        bool,
        typer.Option("--detalhes", help="Mostrar o log no console e o detalhe técnico dos erros."),
    ] = False,
) -> None:
    """Refaz as legendas de um vídeo já processado, sem processar o áudio de novo.

    Valem só as escolhas desta linha de comando: as feitas antes, aqui ou na janela, são
    substituídas.
    """
    console = Console()
    log_path = setup_logging(console, details)
    cancel = CancelToken()
    try:
        output_folder = output_folder_of(folder.expanduser().resolve())
        job = load_job(output_folder)
        choices = parse_choices(job, exclude, merge or [], names or [], show_names)
        result = run_rebuild(subtitle_rebuilder_factory(), output_folder, choices, cancel, console)
    except ForcedExitRequestError:
        raise typer.Exit(config.EXIT_CANCELLED) from None
    except SeparadorError as error:
        if isinstance(error, ProcessingCancelled) or cancel.is_cancelled:
            console.print(Text("Cancelado. As legendas anteriores continuam na pasta.", "yellow"))
            raise typer.Exit(config.EXIT_CANCELLED) from error
        show_error(console, error, details, log_path)
        raise typer.Exit(config.EXIT_ERROR) from error
    show_rebuild(console, result)


@app.command("atualizacoes")
def updates() -> None:
    """Verifica se há uma versão nova (só consulta a página de versões do GitHub)."""
    console = Console()
    setup_logging(console, details=False)
    with console.status("Consultando a página de versões…"):
        result = update_checker()
    if result.status is UpdateStatus.NEWER:
        console.print(
            Text.assemble(
                (f"Nova versão {result.version} disponível", "bold green"),
                f" (esta é a {config.APP_VERSION}).",
            )
        )
        console.print(Text(f"Novidades e download: {result.url}"))
    elif result.status is UpdateStatus.CURRENT:
        console.print(f"Você está na versão mais recente ({config.APP_VERSION}).")
    else:
        console.print(
            Text(
                "Não foi possível verificar. Confira a conexão com a internet e tente mais tarde.",
                "yellow",
            )
        )
        raise typer.Exit(config.EXIT_ERROR)


@app.command("faixas")
def tracks(
    video: Annotated[Path, typer.Argument(metavar="VIDEO", help="Vídeo a inspecionar.")],
) -> None:
    """Lista as faixas de áudio e a duração de um vídeo."""
    console = Console()
    log_path = setup_logging(console, details=False)
    try:
        info = inspect_media(video)
    except SeparadorError as error:
        show_error(console, error, False, log_path)
        raise typer.Exit(config.EXIT_ERROR) from error
    console.print(tracks_table(video, info))
    console.print(f"Duração: {format_clock(info.duration)}")


@app.command("hardware")
def hardware() -> None:
    """Mostra as GPUs encontradas e o dispositivo escolhido para cada precisão."""
    console = Console()
    setup_logging(console, details=False)
    info = detect_hardware()
    if info.gpus:
        console.print(gpus_table(info))
    else:
        console.print("Nenhuma GPU NVIDIA encontrada.")
    console.print(f"CPUs: {info.cpu_count}")
    console.print(decisions_table(info))
    problem = natural_translation_problem(Device.AUTO, info)
    console.print(f"Tradução natural: {'disponível.' if problem is None else problem}")


@models_app.callback(invoke_without_command=True)
def models(context: typer.Context) -> None:
    """Mostra quais modelos de IA estão baixados e o espaço que ocupam."""
    if context.invoked_subcommand is not None:
        return
    console = Console()
    setup_logging(console, details=False)
    show_models(console, model_manager_factory().overview())


@models_app.command("baixar")
def download_models(
    precision: Annotated[
        PrecisionOption,
        typer.Option("--precisao", case_sensitive=False, help="Precisão que vai ser usada."),
    ] = PrecisionOption.BALANCED,
    translation: Annotated[
        TranslationOption | None,
        typer.Option(
            "--traducao", case_sensitive=False, help="Baixar também este modelo de tradução."
        ),
    ] = None,
    speakers: Annotated[
        bool,
        typer.Option(
            "--falantes",
            help=f"Baixar também os modelos de --separar-falantes ({_SPEAKERS_SIZE}).",
        ),
    ] = False,
    details: Annotated[
        bool,
        typer.Option("--detalhes", help="Mostrar o log no console e o detalhe técnico dos erros."),
    ] = False,
) -> None:
    """Baixa já os modelos de uma precisão, para processar depois sem internet."""
    console = Console()
    log_path = setup_logging(console, details)
    manager = model_manager_factory()
    cancel = CancelToken()
    try:
        quality = None if translation is None else TranslationQuality[translation.name]
        downloaded = run_download(
            manager, Precision[precision.name], quality, speakers, cancel, console
        )
    except ForcedExitRequestError:
        raise typer.Exit(config.EXIT_CANCELLED) from None
    except SeparadorError as error:
        if isinstance(error, ProcessingCancelled) or cancel.is_cancelled:
            console.print(
                Text("Cancelado. O download continua de onde parou na próxima vez.", "yellow")
            )
            raise typer.Exit(config.EXIT_CANCELLED) from error
        show_error(console, error, details, log_path)
        raise typer.Exit(config.EXIT_ERROR) from error
    if not downloaded:
        console.print("Os modelos pedidos já estavam baixados.")
    show_models(console, manager.overview())


@glossaries_app.callback(invoke_without_command=True)
def glossaries(context: typer.Context) -> None:
    """Mostra os glossários que existem e onde eles ficam."""
    if context.invoked_subcommand is not None:
        return
    console = Console()
    setup_logging(console, details=False)
    show_glossaries(console, glossary_store_factory())


@glossaries_app.command("importar")
def import_glossary(
    file: Annotated[
        Path,
        typer.Argument(metavar="ARQUIVO.csv", help="Colunas: termo, variações e tradução."),
    ],
    name: Annotated[
        str | None,
        typer.Option("--nome", metavar="NOME", help="Nome do glossário (padrão: o do arquivo)."),
    ] = None,
    replace: Annotated[
        bool, typer.Option("--substituir", help="Trocar o glossário que já tiver este nome.")
    ] = False,
) -> None:
    """Cria um glossário a partir de um arquivo CSV."""
    console = Console()
    log_path = setup_logging(console, details=False)
    try:
        store = glossary_store_factory()
        glossary = read_csv(file.expanduser(), name)
        if not replace and store.find(glossary.name) is not None:
            raise GlossaryError(
                f"Já existe um glossário chamado “{glossary.name}”. Use --substituir para "
                "trocar os termos dele ou --nome para dar outro nome."
            )
        store.save(glossary)
    except SeparadorError as error:
        show_error(console, error, False, log_path)
        raise typer.Exit(config.EXIT_ERROR) from error
    console.print(Text(f"Glossário “{glossary.name}” salvo com {len(glossary.entries)} termo(s)."))


@glossaries_app.command("exportar")
def export_glossary(
    name: Annotated[str, typer.Argument(metavar="NOME", help="Nome do glossário.")],
    file: Annotated[
        Path | None,
        typer.Argument(
            metavar="ARQUIVO.csv", help="Onde gravar (padrão: <nome>.csv na pasta atual)."
        ),
    ] = None,
    replace: Annotated[
        bool, typer.Option("--substituir", help="Gravar por cima, se o arquivo já existir.")
    ] = False,
) -> None:
    """Grava um glossário em CSV, para abrir no Excel ou mandar para alguém."""
    console = Console()
    log_path = setup_logging(console, details=False)
    try:
        glossary = glossary_store_factory().get(name)
        path = (file or Path(filename_for(glossary.name) + _CSV_SUFFIX)).expanduser().resolve()
        if path.exists() and not replace:
            raise GlossaryError(f"“{path}” já existe. Use --substituir para gravar por cima.")
        write_csv(glossary, path)
    except SeparadorError as error:
        show_error(console, error, False, log_path)
        raise typer.Exit(config.EXIT_ERROR) from error
    console.print(Text(f"Glossário “{glossary.name}” gravado em {path}."))


def find_glossary(value: str | None) -> Glossary | None:
    """O glossário de --glossario: pelo nome ou, se terminar em .csv, lido do arquivo."""
    if value is None:
        return None
    if value.strip().lower().endswith(_CSV_SUFFIX):
        return read_csv(Path(value.strip()).expanduser())
    return glossary_store_factory().get(value)


# --- Falantes --------------------------------------------------------------------------

NO_SPEAKERS_MESSAGE = (
    "Este vídeo foi processado sem separar as falas por pessoa. Para separar, processe de novo "
    "com --separar-falantes."
)


def parse_choices(
    job: SavedJob,
    exclude: str | None,
    merge: Sequence[str],
    names: Sequence[str],
    show_names: bool,
) -> SpeakerChoices:
    """As escolhas pedidas em --excluir, --juntar e --nome, conferidas com as pessoas do vídeo."""
    known = set(job.speakers)
    if not known and (exclude or merge or names or show_names):
        raise InvalidInputError(NO_SPEAKERS_MESSAGE)
    excluded = frozenset(_people(exclude or "", ",", known, "--excluir"))
    merged: dict[int, int] = {}
    for group in merge:
        people = {merged.get(person, person) for person in _people(group, "+", known, "--juntar")}
        people |= {member for member, kept in merged.items() if kept in people}
        if len(people) < 2:
            raise InvalidInputError(f"--juntar {group}: diga duas pessoas ou mais, como 3+7.")
        kept = min(people)
        merged.update({person: kept for person in people if person != kept})
    named: dict[int, str] = {}
    for item in names:
        number, separator, name = item.partition("=")
        if not separator or not name.strip():
            raise InvalidInputError(f"--nome {item}: use o formato N=NOME, como 1=Thom.")
        person = _people(number, ",", known, "--nome")[0]
        named[merged.get(person, person)] = name.strip()[: config.SPEAKER_NAME_MAX_CHARS]
    return SpeakerChoices(merged, excluded, named, show_names)


def _people(text: str, separator: str, known: set[int], option: str) -> list[int]:
    """Os números de `text`, que precisam ser de pessoas do vídeo."""
    people: list[int] = []
    for piece in filter(None, (part.strip() for part in text.split(separator))):
        if not piece.isdigit() or int(piece) not in known:
            existing = ", ".join(map(str, sorted(known)))
            raise InvalidInputError(
                f"{option}: “{piece}” não é uma das pessoas deste vídeo ({existing})."
            )
        people.append(int(piece))
    return people


def run_rebuild(
    rebuilder: SubtitleRebuildRunner,
    folder: Path,
    choices: SpeakerChoices,
    cancel: CancelToken,
    console: Console,
) -> RebuildResult:
    """Refaz as legendas com barra de progresso; Ctrl+C cancela."""
    with progress_bar(console) as progress:
        task = progress.add_task("Preparando…", total=1.0)

        def on_progress(event: ProgressEvent) -> None:
            progress.update(task, completed=event.overall, description=event.message)

        return run_interruptible(
            lambda: rebuilder.run(folder, choices, on_progress, cancel),
            cancel,
            console,
            "Cancelando… (Ctrl+C de novo para sair já).",
        )


# --- Processamento ---------------------------------------------------------------------


def quality_for(natural: bool) -> TranslationQuality:
    """Qualidade pedida por --traducao-natural."""
    return TranslationQuality.NATURAL if natural else TranslationQuality.STANDARD


def build_job(video: Path, options: JobOptions) -> JobConfig:
    """JobConfig de um vídeo; sem --saida, a pasta do vídeo é usada."""
    video = video.expanduser().resolve()
    output_dir = options.output_dir.expanduser().resolve() if options.output_dir else video.parent
    return JobConfig(
        input_path=video,
        output_dir=output_dir,
        audio_track=options.track,
        source_language=options.language,
        target_language=options.target_language,
        translation_quality=options.quality,
        precision=Precision[options.precision.name],
        device=Device[options.device.name],
        outputs=options.outputs,
        subtitle_rules=options.rules,
        keep_work_files=options.keep_work_files,
        glossary=options.glossary,
        split_speakers=options.split_speakers,
    )


def process_videos(
    pipeline: PipelineRunner,
    jobs: Sequence[JobConfig],
    console: Console,
    details: bool,
    log_path: Path | None,
) -> list[VideoOutcome]:
    """Processa os vídeos em sequência; um erro não impede os seguintes, o Ctrl+C sim."""
    outcomes: list[VideoOutcome] = []
    for position, job in enumerate(jobs, start=1):
        console.rule(Text(f"{job.input_path.name}  ({position}/{len(jobs)})", style="bold"))
        outcome = process_video(pipeline, job, console)
        show_outcome(console, outcome, details, log_path)
        outcomes.append(outcome)
        if outcome.cancelled:
            break
    return outcomes


def process_video(pipeline: PipelineRunner, job: JobConfig, console: Console) -> VideoOutcome:
    """Roda um vídeo com barra de progresso."""
    cancel = CancelToken()
    with progress_bar(console) as progress:
        task = progress.add_task("Preparando…", total=1.0)

        def on_progress(event: ProgressEvent) -> None:
            progress.update(task, completed=event.overall, description=event.message)

        try:
            result = run_interruptible(
                lambda: pipeline.run(job, on_progress, cancel), cancel, console
            )
        except SeparadorError as error:
            # Com o cancelamento pedido, qualquer falha (como o FFmpeg interrompido) é cancelamento.
            if isinstance(error, ProcessingCancelled) or cancel.is_cancelled:
                return VideoOutcome(job.input_path, cancelled=True)
            return VideoOutcome(job.input_path, error=error)
        except ForcedExitRequestError:
            raise
        except Exception as exc:  # o Pipeline já converte; isto protege contra pipelines falsos
            logger.exception("Erro inesperado em %s.", job.input_path.name)
            unexpected = SeparadorError(UNEXPECTED_ERROR_MESSAGE, f"{type(exc).__name__}: {exc}")
            return VideoOutcome(job.input_path, error=unexpected)
    return VideoOutcome(job.input_path, result=result)


def run_subtitle_translation(
    translator: SubtitleTranslationRunner,
    job: SubtitleTranslationJob,
    cancel: CancelToken,
    console: Console,
) -> SubtitleTranslationResult:
    """Traduz com barra de progresso; Ctrl+C cancela."""
    with progress_bar(console) as progress:
        task = progress.add_task("Preparando…", total=1.0)

        def on_progress(event: ProgressEvent) -> None:
            progress.update(task, completed=event.overall, description=event.message)

        return run_interruptible(
            lambda: translator.run(job, on_progress, cancel),
            cancel,
            console,
            "Cancelando… (Ctrl+C de novo para sair já).",
        )


def run_download(
    manager: ModelManager,
    precision: Precision,
    translation: TranslationQuality | None,
    speakers: bool,
    cancel: CancelToken,
    console: Console,
) -> tuple[AiModel, ...]:
    """Baixa com barra de progresso; Ctrl+C cancela e guarda o que já chegou."""
    with progress_bar(console) as progress:
        task = progress.add_task("Verificando os modelos…", total=1.0)

        def on_progress(event: DownloadProgress) -> None:
            progress.update(task, completed=event.fraction, description=download_message(event))

        return run_interruptible(
            lambda: manager.download(precision, on_progress, cancel, translation, speakers),
            cancel,
            console,
            "Cancelando o download… (Ctrl+C de novo para sair já).",
        )


def progress_bar(console: Console) -> Progress:
    """Barra com o progresso geral, a porcentagem, o tempo decorrido e a mensagem da etapa."""
    return Progress(
        SpinnerColumn(),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TextColumn("{task.description}"),
        console=console,
    )


CANCELLING_MESSAGE = (
    "Cancelando… aguardando a limpeza dos arquivos temporários (Ctrl+C de novo para sair já)."
)


def run_interruptible(
    action: Callable[[], T],
    cancel: CancelToken,
    console: Console,
    cancelling: str = CANCELLING_MESSAGE,
) -> T:
    """Executa `action` numa thread; Ctrl+C aciona `cancel` e espera ela terminar.

    Um segundo Ctrl+C lança ForcedExitRequestError (a thread é daemon e morre com o processo).
    """
    results: list[T] = []
    failures: list[BaseException] = []

    def target() -> None:
        try:
            results.append(action())
        except BaseException as exc:  # repassada para a thread principal
            failures.append(exc)

    worker = threading.Thread(target=target, name="separador-pipeline", daemon=True)
    worker.start()
    try:
        wait_for(worker)
    except KeyboardInterrupt:
        cancel.cancel()
        console.print(Text(cancelling, "yellow"))
        try:
            wait_for(worker)
        except KeyboardInterrupt:
            raise ForcedExitRequestError from None
    if failures:
        raise failures[0]
    return results[0]


def wait_for(worker: threading.Thread) -> None:
    """Espera a thread em intervalos curtos, para o Ctrl+C ser atendido logo (no Windows)."""
    while worker.is_alive():
        worker.join(0.1)


def exit_code(outcomes: Sequence[VideoOutcome]) -> int:
    """0 tudo certo; 1 tudo falhou; 3 falha parcial; 130 cancelado."""
    if any(outcome.cancelled for outcome in outcomes):
        return config.EXIT_CANCELLED
    failed = sum(outcome.error is not None for outcome in outcomes)
    if failed == 0:
        return config.EXIT_OK
    return config.EXIT_ERROR if failed == len(outcomes) else config.EXIT_PARTIAL


# --- Saída no console ------------------------------------------------------------------


def show_outcome(
    console: Console, outcome: VideoOutcome, details: bool, log_path: Path | None
) -> None:
    if outcome.cancelled:
        console.print(Text("Cancelado.", "bold yellow"))
    elif outcome.error is not None:
        show_error(console, outcome.error, details, log_path)
    elif outcome.result is not None:
        show_result(console, outcome.result)


def show_result(console: Console, result: JobResult) -> None:
    """Resumo de um vídeo concluído."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column()
    grid.add_row("Pasta de saída", str(result.output_folder))
    grid.add_row("Arquivos", ", ".join(path.name for path in result.files))
    grid.add_row("Idioma detectado", result.detected_language or "—")
    if result.names_corrected is not None:
        grid.add_row("Glossário", format_corrections(result.names_corrected))
    grid.add_row("Dispositivo", DEVICE_LABELS.get(result.device_used, str(result.device_used)))
    grid.add_row("Tempo total", format_seconds(result.elapsed_seconds))
    console.print(grid)
    for warning in result.warnings:
        console.print(Text(f"Aviso: {warning}", "yellow"))


def show_translation(console: Console, result: SubtitleTranslationResult) -> None:
    """Resumo de uma legenda traduzida (ou só o aviso, se a tradução foi pulada)."""
    if result.output_path is not None:
        source = result.source_language
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold")
        grid.add_column()
        grid.add_row("Arquivo", str(result.output_path))
        grid.add_row("Idioma da legenda", config.SPOKEN_LANGUAGES.get(source or "", "—"))
        grid.add_row("Blocos", str(result.cue_count))
        grid.add_row("Dispositivo", DEVICE_LABELS.get(result.device_used, str(result.device_used)))
        grid.add_row("Tempo total", format_seconds(result.elapsed_seconds))
        console.print(grid)
    for warning in result.warnings:
        console.print(Text(f"Aviso: {warning}", "yellow"))


def speakers_table(job: SavedJob) -> Table:
    """Cada pessoa: nome, se está na legenda, com quem foi juntada, tempo e número de falas."""
    choices = job.choices
    table = Table(title=f"Pessoas em {job.video_name}" if job.video_name else "Pessoas")
    for header in ("Pessoa", "Nome", "Na legenda", "Juntada à", "Tempo de fala", "Falas"):
        table.add_column(header, justify="right" if header in ("Pessoa", "Falas") else "left")
    for summary in summaries_of(job, SpeakerChoices()):
        number = summary.number
        group = choices.group_of(number)
        table.add_row(
            str(number),
            Text(choices.name_of(number) or "—"),
            "sim" if choices.is_included(number) else "não",
            str(group) if group != number else "—",
            format_seconds(summary.seconds),
            str(summary.utterances),
        )
    return table


def show_rebuild(console: Console, result: RebuildResult) -> None:
    """Resumo das legendas refeitas."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column()
    files = [result.subtitle_path, result.translated_path]
    grid.add_row("Arquivos", ", ".join(path.name for path in files if path is not None))
    grid.add_row("Blocos", str(result.cue_count))
    grid.add_row("Tempo total", format_seconds(result.elapsed_seconds))
    console.print(grid)
    for warning in result.warnings:
        console.print(Text(f"Aviso: {warning}", "yellow"))


def show_error(
    console: Console, error: SeparadorError, details: bool, log_path: Path | None
) -> None:
    """Mensagem do erro em destaque; o detalhe técnico só com --detalhes."""
    console.print(Text.assemble(("Erro: ", "bold red"), (error.user_message, "red")))
    if details and error.detail:
        console.print(Text(f"Detalhe técnico: {error.detail}", "dim"))
    if log_path is not None:
        console.print(Text(f"Log: {log_path}", "dim"))


def show_batch_summary(
    console: Console, jobs: Sequence[JobConfig], outcomes: Sequence[VideoOutcome]
) -> None:
    """Tabela final quando há mais de um vídeo."""
    table = Table(title="Resumo")
    table.add_column("Vídeo")
    table.add_column("Resultado")
    table.add_column("Tempo", justify="right")
    for position, job in enumerate(jobs):
        outcome = outcomes[position] if position < len(outcomes) else None
        status, seconds = describe_outcome(outcome)
        table.add_row(job.input_path.name, status, seconds)
    console.print(table)


def describe_outcome(outcome: VideoOutcome | None) -> tuple[Text, str]:
    if outcome is None:
        return Text("não processado", "dim"), ""
    if outcome.cancelled:
        return Text("cancelado", "yellow"), ""
    if outcome.error is not None:
        return Text(f"erro: {outcome.error.user_message}", "red"), ""
    assert outcome.result is not None
    return Text("concluído", "green"), format_seconds(outcome.result.elapsed_seconds)


def tracks_table(video: Path, info: MediaInfo) -> Table:
    table = Table(title=f"Faixas de áudio de {video.name}")
    for header in ("Índice", "Título", "Codec", "Canais", "Taxa"):
        table.add_column(header, justify="right" if header != "Título" else "left")
    for track in info.audio_tracks:
        table.add_row(
            str(track.index),
            track.title or "—",
            track.codec,
            str(track.channels),
            f"{track.sample_rate} Hz",
        )
    return table


def gpus_table(info: HardwareInfo) -> Table:
    table = Table(title="GPUs NVIDIA")
    for header in ("Índice", "GPU", "VRAM total", "VRAM livre", "Driver"):
        table.add_column(header)
    for gpu in info.gpus:
        table.add_row(
            str(gpu.index),
            gpu.name,
            f"{gpu.total_vram_gb:.1f} GB",
            f"{gpu.free_vram_gb:.1f} GB",
            gpu.driver_version,
        )
    return table


def decisions_table(info: HardwareInfo) -> Table:
    table = Table(title="Dispositivo para cada precisão (--dispositivo auto)")
    for header in ("Precisão", "Modelo", "VRAM mínima", "Dispositivo", "Motivo"):
        table.add_column(header)
    for precision in Precision:
        decision = choose_device(Device.AUTO, precision, info)
        table.add_row(
            config.PRECISION_LABELS[precision],
            config.WHISPER_MODELS[precision],
            f"{config.MIN_VRAM_GB[precision]:.0f} GB",
            DEVICE_LABELS[decision.device],
            decision.reason,
        )
    return table


def show_models(console: Console, overview: ModelsOverview) -> None:
    """Situação de cada modelo, o espaço total e a pasta."""
    table = Table(title="Modelos de IA")
    for header in ("Modelo", "Uso", "Situação"):
        table.add_column(header)
    for status in overview.statuses:
        style = "green" if status.installed else "dim"
        table.add_row(
            status.model.name, model_usage(status.model), Text(status_text(status), style)
        )
    console.print(table)
    console.print(f"Espaço em disco ocupado: {format_bytes(overview.disk_bytes)}")
    console.print(Text(f"Pasta: {overview.folder}"))


def show_glossaries(console: Console, store: GlossaryStore) -> None:
    """Nome e quantidade de termos de cada glossário, e a pasta."""
    found = store.load_all()
    if found:
        table = Table(title="Glossários")
        table.add_column("Nome")
        table.add_column("Termos", justify="right")
        for glossary in found:
            table.add_row(Text(glossary.name), str(len(glossary.entries)))
        console.print(table)
    else:
        console.print(
            "Nenhum glossário. Crie um na janela do aplicativo ou com: "
            "separador glossarios importar ARQUIVO.csv"
        )
    console.print(Text(f"Pasta: {store.folder}"))


def format_seconds(seconds: float) -> str:
    """Tempo legível: "7,3 s" ou "2 min 05 s"."""
    if seconds < 60:
        return f"{seconds:.1f} s".replace(".", ",")
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest:02d} s"


def format_clock(seconds: float) -> str:
    """Duração no formato M:SS ou H:MM:SS."""
    hours, rest = divmod(round(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


# --- Logging ---------------------------------------------------------------------------


def log_directory() -> Path:
    """Pasta do arquivo de log (os testes trocam por uma temporária)."""
    return config.app_data_dir() / config.LOG_DIRNAME


def not_reported_to_caller(record: logging.LogRecord) -> bool:
    """Filtro do console: o erro e os avisos do trabalho já aparecem no resumo da CLI."""
    return not getattr(record, REPORTED_TO_CALLER, False)


def not_third_party_notice(record: logging.LogRecord) -> bool:
    """Filtro do console: avisos do huggingface_hub (abaixo de ERROR) ficam só no arquivo."""
    is_huggingface = record.name.split(".")[0] == config.HUGGINGFACE_LOGGER
    return not (is_huggingface and record.levelno < logging.ERROR)


def setup_logging(console: Console, details: bool) -> Path | None:
    """Log completo no arquivo; no console, só avisos e erros (tudo com --detalhes).

    O handler do rich escreve acima da barra de progresso, sem embaralhá-la.
    """
    handler = RichHandler(
        console=console, show_time=False, show_path=False, markup=False, rich_tracebacks=False
    )
    handler.setLevel(logging.INFO if details else logging.WARNING)
    handler.addFilter(not_reported_to_caller)
    if not details:
        handler.addFilter(not_third_party_notice)
    try:
        return configure_logging(logging.INFO, log_directory(), console_handler=handler)
    except OSError as error:
        configure_logging(logging.INFO, None, console_handler=handler)
        logger.warning("Não foi possível criar o arquivo de log: %s", error)
        return None
