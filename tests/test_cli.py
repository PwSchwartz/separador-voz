"""Testes da linha de comando com CliRunner, pipeline falso e dados simulados."""

import logging
import threading
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from separador import cli, config
from separador.cancellation import CancelToken
from separador.errors import InvalidInputError, ProcessingCancelled, SeparadorError
from separador.glossaries.csv_file import read_csv
from separador.glossaries.store import GlossaryStore
from separador.model_manager import ModelManager
from separador.models import (
    AudioTrack,
    Device,
    DeviceDecision,
    Glossary,
    GlossaryEntry,
    GpuInfo,
    HardwareInfo,
    JobConfig,
    JobResult,
    MediaInfo,
    OutputSelection,
    Precision,
    ProgressCallback,
    ProgressEvent,
    StepName,
    SubtitleRules,
    SubtitleTranslationJob,
    SubtitleTranslationResult,
    TranslationQuality,
)
from separador.pipeline import REPORTED_TO_CALLER
from separador.preferences import OutputMode, UserPreferences, load_preferences, save_preferences
from tests.fakes import (
    CAMPPLUS,
    DEMUCS,
    HY_MT_LARGE,
    LARGE,
    MEDIUM,
    NEMOTRON,
    SMALL,
    FakeModelStore,
)

runner = CliRunner()


class FakePipeline:
    """Pipeline falso: o comportamento de cada vídeo depende do nome do arquivo.

    "falha*" lança SeparadorError; "bug*" lança RuntimeError; "cancela*" lança
    ProcessingCancelled; "espera*" espera o cancelamento e então lança
    `after_cancel`; os demais terminam com sucesso.
    """

    def __init__(self) -> None:
        self.jobs: list[JobConfig] = []
        self.after_cancel: SeparadorError = ProcessingCancelled("Cancelado.")
        self.started = threading.Event()
        self.names_corrected: int | None = None

    def run(self, job: JobConfig, on_progress: ProgressCallback, cancel: CancelToken) -> JobResult:
        self.jobs.append(job)
        self.started.set()
        name = job.input_path.name
        on_progress(ProgressEvent(StepName.EXTRACT_AUDIO, 0.0, 0.0, "Usando a GPU de teste."))
        logging.getLogger("separador.teste").info("informação interna")
        logging.getLogger("separador.teste").warning("aviso interno")
        if name.startswith("falha"):
            raise SeparadorError("Não foi possível separar a voz.", "CUDA error 999")
        if name.startswith("bug"):
            raise RuntimeError("bug interno")
        if name.startswith("cancela"):
            raise ProcessingCancelled("Cancelado.")
        if name.startswith("espera"):
            while not cancel.is_cancelled:
                cancel_wait()
            raise self.after_cancel
        on_progress(ProgressEvent(StepName.EXPORT, 1.0, 1.0, "Concluído."))
        return replace(make_result(job), names_corrected=self.names_corrected)


def cancel_wait() -> None:
    threading.Event().wait(0.01)


def make_result(job: JobConfig, warnings: tuple[str, ...] = ()) -> JobResult:
    folder = job.output_dir / job.input_path.stem
    return JobResult(
        voice_path=folder / "voz.wav",
        background_path=folder / "fundo.wav",
        subtitle_path=folder / "legenda.srt",
        translated_subtitle_path=None,
        detected_language="en",
        elapsed_seconds=7.29,
        output_folder=folder,
        device_used=Device.CUDA,
        warnings=warnings,
        step_seconds={StepName.SEPARATE: 1.0},
    )


@pytest.fixture(autouse=True)
def isolated_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Log em pasta temporária, console largo e logger raiz restaurado no fim."""
    monkeypatch.setattr(cli, "log_directory", lambda: tmp_path / "logs")
    monkeypatch.setenv("COLUMNS", "250")
    root = logging.getLogger()
    level, handlers = root.level, list(root.handlers)
    yield
    for handler in list(root.handlers):
        if handler not in handlers:
            root.removeHandler(handler)
            handler.close()
    root.setLevel(level)


@pytest.fixture
def pipeline(monkeypatch: pytest.MonkeyPatch) -> FakePipeline:
    fake = FakePipeline()
    created: list[FakePipeline] = []

    def factory() -> FakePipeline:
        created.append(fake)
        assert len(created) == 1, "o mesmo Pipeline deve servir para todos os vídeos"
        return fake

    monkeypatch.setattr(cli, "pipeline_factory", factory)
    return fake


def invoke(*args: str | Path) -> Result:
    return runner.invoke(cli.app, [str(arg) for arg in args])


# --- --version e ajuda -----------------------------------------------------------------


def test_version() -> None:
    result = invoke("--version")
    assert result.exit_code == 0
    assert result.output.strip() == f"{config.APP_NAME} {config.APP_VERSION}"


def test_help_lists_commands_in_portuguese() -> None:
    result = invoke("--help")
    assert result.exit_code == 0
    for command in ("processar", "faixas", "hardware"):
        assert command in result.output


# --- processar: conversão das opções ---------------------------------------------------


def test_defaults_become_job_config(tmp_path: Path, pipeline: FakePipeline) -> None:
    video = tmp_path / "jogo.mkv"
    result = invoke("processar", video)
    assert result.exit_code == config.EXIT_OK, result.output
    [job] = pipeline.jobs
    assert job == JobConfig(
        input_path=video.resolve(),
        output_dir=video.resolve().parent,  # padrão: a pasta do próprio vídeo
        audio_track=None,
        source_language=None,
        target_language=None,
        precision=Precision.BALANCED,
        device=Device.AUTO,
        outputs=OutputSelection(),
        subtitle_rules=SubtitleRules(),
        keep_work_files=False,
    )


def test_gui_preferences_are_ignored(
    tmp_path: Path, pipeline: FakePipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A CLI depende só das opções da linha de comando (previsível para scripts)."""
    data_dir = tmp_path / "dados"
    monkeypatch.setattr(config, "app_data_dir", lambda: data_dir)
    saved = UserPreferences(
        precision=Precision.MAX,
        device=Device.CPU,
        source_language="ja",
        split_speakers=True,
        outputs=OutputSelection(voice=False, background=True, subtitles=False),
        max_chars_per_line=20,
        max_lines=1,
        output_mode=OutputMode.FIXED_FOLDER,
        fixed_output_dir=tmp_path,
    )
    save_preferences(saved)
    video = tmp_path / "jogo.mkv"
    result = invoke("processar", video)
    assert result.exit_code == config.EXIT_OK, result.output
    [job] = pipeline.jobs
    assert job == JobConfig(input_path=video.resolve(), output_dir=video.resolve().parent)
    assert load_preferences() == saved  # nem lidas para valer, nem regravadas


def test_every_option_becomes_job_config(tmp_path: Path, pipeline: FakePipeline) -> None:
    result = invoke(
        "processar", tmp_path / "jogo.mkv",
        "--saida", tmp_path / "saida",
        "--faixa", "1",
        "--idioma", "pt",
        "--traduzir", "EN",
        "--traducao-natural",
        "--separar-falantes",
        "--precisao", "maxima",
        "--dispositivo", "cpu",
        "--sem-voz",
        "--sem-fundo",
        "--max-caracteres", "30",
        "--linhas", "3",
        "--manter-temporarios",
    )  # fmt: skip
    assert result.exit_code == config.EXIT_OK, result.output
    [job] = pipeline.jobs
    assert job.output_dir == (tmp_path / "saida").resolve()
    assert job.audio_track == 1
    assert job.source_language == "pt"
    assert job.target_language == "en"
    assert job.translation_quality is TranslationQuality.NATURAL
    assert job.split_speakers is True
    assert job.precision is Precision.MAX
    assert job.device is Device.CPU
    assert job.outputs == OutputSelection(voice=False, background=False, subtitles=True)
    assert job.subtitle_rules == SubtitleRules(max_chars_per_line=30, max_lines=3)
    assert job.keep_work_files is True


@pytest.mark.parametrize(
    "options",
    [
        ("--traduzir", "xx"),
        ("--traduzir", "en", "--sem-legenda"),
        ("--traducao-natural",),
    ],
)
def test_invalid_translation_options(
    tmp_path: Path, pipeline: FakePipeline, options: tuple[str, ...]
) -> None:
    result = invoke("processar", tmp_path / "a.mkv", *options)
    assert result.exit_code == config.EXIT_USAGE
    assert pipeline.jobs == []


@pytest.mark.parametrize(
    ("value", "expected"),
    [("rapida", Precision.FAST), ("equilibrada", Precision.BALANCED), ("MAXIMA", Precision.MAX)],
)
def test_precision_values(
    tmp_path: Path, pipeline: FakePipeline, value: str, expected: Precision
) -> None:
    assert invoke("processar", tmp_path / "a.mkv", "--precisao", value).exit_code == 0
    assert pipeline.jobs[0].precision is expected


@pytest.mark.parametrize(
    ("value", "expected"), [("auto", Device.AUTO), ("gpu", Device.CUDA), ("cpu", Device.CPU)]
)
def test_device_values(
    tmp_path: Path, pipeline: FakePipeline, value: str, expected: Device
) -> None:
    assert invoke("processar", tmp_path / "a.mkv", "--dispositivo", value).exit_code == 0
    assert pipeline.jobs[0].device is expected


@pytest.mark.parametrize(
    "args",
    [
        ["--faixa", "-1"],
        ["--precisao", "lenta"],
        ["--dispositivo", "tpu"],
        ["--max-caracteres", "0"],
        ["--linhas", "0"],
        ["--sem-voz", "--sem-fundo", "--sem-legenda"],
    ],
    ids=["faixa negativa", "precisão", "dispositivo", "caracteres", "linhas", "nenhuma saída"],
)
def test_invalid_arguments_exit_2_without_running(
    tmp_path: Path, pipeline: FakePipeline, args: list[str]
) -> None:
    result = invoke("processar", tmp_path / "a.mkv", *args)
    assert result.exit_code == config.EXIT_USAGE
    assert pipeline.jobs == []


def test_no_output_selected_message(tmp_path: Path, pipeline: FakePipeline) -> None:
    result = invoke("processar", tmp_path / "a.mkv", "--sem-voz", "--sem-fundo", "--sem-legenda")
    assert "Selecione ao menos uma saída" in result.output


def test_missing_video_argument() -> None:
    assert invoke("processar").exit_code == config.EXIT_USAGE


# --- processar: vários vídeos, erros e resumo ------------------------------------------


def test_success_shows_summary_of_the_video(tmp_path: Path, pipeline: FakePipeline) -> None:
    result = invoke("processar", tmp_path / "jogo.mkv")
    out = result.output
    assert "jogo.mkv" in out
    assert "Pasta de saída" in out and str(tmp_path / "jogo") in out
    assert "voz.wav, fundo.wav, legenda.srt" in out
    assert "Idioma detectado" in out and "en" in out
    assert "GPU (CUDA)" in out
    assert "7,3 s" in out
    assert "Resumo" not in out  # tabela final só com mais de um vídeo


def test_warnings_are_shown(
    tmp_path: Path, pipeline: FakePipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        pipeline, "run", lambda job, on_progress, cancel: make_result(job, ("GPU falhou.",))
    )
    result = invoke("processar", tmp_path / "jogo.mkv")
    assert "Aviso: GPU falhou." in result.output


def test_failure_in_the_middle_continues_and_exits_3(
    tmp_path: Path, pipeline: FakePipeline
) -> None:
    result = invoke("processar", tmp_path / "a.mkv", tmp_path / "falha.mkv", tmp_path / "c.mkv")
    assert result.exit_code == config.EXIT_PARTIAL
    assert [job.input_path.name for job in pipeline.jobs] == ["a.mkv", "falha.mkv", "c.mkv"]
    out = result.output
    assert "Resumo" in out
    assert out.count("concluído") == 2
    assert "erro: Não foi possível separar a voz." in out


def test_all_failed_exits_1(tmp_path: Path, pipeline: FakePipeline) -> None:
    result = invoke("processar", tmp_path / "falha1.mkv", tmp_path / "falha2.mkv")
    assert result.exit_code == config.EXIT_ERROR


def test_error_without_details_hides_technical_detail(
    tmp_path: Path, pipeline: FakePipeline
) -> None:
    result = invoke("processar", tmp_path / "falha.mkv")
    assert result.exit_code == config.EXIT_ERROR
    assert "Erro: Não foi possível separar a voz." in result.output
    assert "CUDA error 999" not in result.output
    assert str(tmp_path / "logs" / config.LOG_FILENAME) in result.output


def test_error_with_details_shows_technical_detail(tmp_path: Path, pipeline: FakePipeline) -> None:
    result = invoke("processar", tmp_path / "falha.mkv", "--detalhes")
    assert "Detalhe técnico: CUDA error 999" in result.output


def test_unexpected_exception_becomes_generic_error(tmp_path: Path, pipeline: FakePipeline) -> None:
    result = invoke("processar", tmp_path / "bug.mkv")
    assert result.exit_code == config.EXIT_ERROR
    assert "Ocorreu um erro inesperado. Veja o arquivo de log." in result.output


def test_pipeline_creation_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> FakePipeline:
        raise SeparadorError("Motor de separação 'x' não encontrado.")

    monkeypatch.setattr(cli, "pipeline_factory", broken)
    result = invoke("processar", tmp_path / "a.mkv")
    assert result.exit_code == config.EXIT_ERROR
    assert "Motor de separação 'x' não encontrado." in result.output


# --- Cancelamento ----------------------------------------------------------------------


def test_cancelled_video_stops_the_batch_and_exits_130(
    tmp_path: Path, pipeline: FakePipeline
) -> None:
    result = invoke("processar", tmp_path / "a.mkv", tmp_path / "cancela.mkv", tmp_path / "c.mkv")
    assert result.exit_code == config.EXIT_CANCELLED
    assert "Cancelado." in result.output
    assert [job.input_path.name for job in pipeline.jobs] == ["a.mkv", "cancela.mkv"]
    assert "não processado" in result.output


def ctrl_c(times: int, monkeypatch: pytest.MonkeyPatch, pipeline: FakePipeline) -> None:
    """Simula Ctrl+C nas primeiras `times` esperas da thread do pipeline."""
    real_wait = cli.wait_for
    remaining = [times]

    def wait(worker: threading.Thread) -> None:
        if remaining[0] > 0:
            pipeline.started.wait(5)
            remaining[0] -= 1
            raise KeyboardInterrupt
        real_wait(worker)

    monkeypatch.setattr(cli, "wait_for", wait)


def test_ctrl_c_cancels_waits_for_cleanup_and_exits_130(
    tmp_path: Path, pipeline: FakePipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctrl_c(1, monkeypatch, pipeline)
    result = invoke("processar", tmp_path / "espera.mkv")
    assert result.exit_code == config.EXIT_CANCELLED
    assert "Cancelando…" in result.output
    assert "Cancelado." in result.output


def test_error_after_cancel_counts_as_cancelled(
    tmp_path: Path, pipeline: FakePipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Por exemplo, o FFmpeg interrompido no meio: a falha é consequência do cancelamento.
    pipeline.after_cancel = SeparadorError("Falha ao extrair o áudio.")
    ctrl_c(1, monkeypatch, pipeline)
    result = invoke("processar", tmp_path / "espera.mkv")
    assert result.exit_code == config.EXIT_CANCELLED
    assert "Falha ao extrair" not in result.output


def test_second_ctrl_c_forces_exit(
    tmp_path: Path, pipeline: FakePipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctrl_c(2, monkeypatch, pipeline)
    result = invoke("processar", tmp_path / "espera.mkv", tmp_path / "b.mkv")
    assert result.exit_code == config.EXIT_CANCELLED
    assert "Saída forçada" in result.output
    assert len(pipeline.jobs) == 1


OK = cli.VideoOutcome(Path("ok"))
FAILED = cli.VideoOutcome(Path("falhou"), error=SeparadorError("x"))
CANCELLED = cli.VideoOutcome(Path("cancelado"), cancelled=True)


@pytest.mark.parametrize(
    ("outcomes", "expected"),
    [
        ([OK], config.EXIT_OK),
        ([OK, OK], config.EXIT_OK),
        ([FAILED], config.EXIT_ERROR),
        ([FAILED, FAILED], config.EXIT_ERROR),
        ([OK, FAILED], config.EXIT_PARTIAL),
        ([FAILED, CANCELLED], config.EXIT_CANCELLED),
    ],
)
def test_exit_code(outcomes: list[cli.VideoOutcome], expected: int) -> None:
    assert cli.exit_code(outcomes) == expected


def test_exit_codes_in_config() -> None:
    assert (config.EXIT_OK, config.EXIT_ERROR, config.EXIT_USAGE) == (0, 1, 2)
    assert (config.EXIT_PARTIAL, config.EXIT_CANCELLED) == (3, 130)


# --- Logging ---------------------------------------------------------------------------


def test_console_shows_only_warnings_without_details(
    tmp_path: Path, pipeline: FakePipeline
) -> None:
    result = invoke("processar", tmp_path / "a.mkv")
    assert "aviso interno" in result.output
    assert "informação interna" not in result.output
    log = (tmp_path / "logs" / config.LOG_FILENAME).read_text(encoding="utf-8")
    assert "informação interna" in log  # o arquivo recebe tudo


def test_console_shows_info_with_details(tmp_path: Path, pipeline: FakePipeline) -> None:
    result = invoke("processar", tmp_path / "a.mkv", "--detalhes")
    assert "informação interna" in result.output


def test_records_reported_to_caller_are_not_repeated_on_console() -> None:
    record = logging.LogRecord("separador.pipeline", logging.ERROR, "", 0, "falhou", None, None)
    assert cli.not_reported_to_caller(record)
    setattr(record, REPORTED_TO_CALLER, True)
    assert not cli.not_reported_to_caller(record)


# --- faixas ----------------------------------------------------------------------------

MEDIA = MediaInfo(
    duration=3723.4,
    audio_tracks=(
        AudioTrack(0, "aac", 2, 48000, "Jogo"),
        AudioTrack(1, "opus", 1, 48000, "Microfone"),
        AudioTrack(2, "aac", 2, 44100, None),
    ),
)


def test_tracks_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "inspect_media", lambda path: MEDIA)
    result = invoke("faixas", tmp_path / "jogo.mkv")
    assert result.exit_code == 0
    out = result.output
    for text in ("Faixas de áudio de jogo.mkv", "Jogo", "Microfone", "opus", "44100 Hz", "—"):
        assert text in out
    assert "Duração: 1:02:03" in out


def test_tracks_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(path: Path) -> MediaInfo:
        raise InvalidInputError(f"Arquivo não encontrado: {path}")

    monkeypatch.setattr(cli, "inspect_media", missing)
    result = invoke("faixas", tmp_path / "sumiu.mkv")
    assert result.exit_code == config.EXIT_ERROR
    assert "Erro: Arquivo não encontrado" in result.output


# --- hardware --------------------------------------------------------------------------

GPU = GpuInfo(0, "NVIDIA GeForce RTX 4060 Laptop GPU", 8.0, 7.2, "581.42")


def fake_decision(requested: Device, precision: Precision, info: HardwareInfo) -> DeviceDecision:
    if precision is Precision.MAX:
        return DeviceDecision(Device.CPU, None, "VRAM insuficiente para a máxima. Usando a CPU.")
    return DeviceDecision(Device.CUDA, GPU, f"Usando a GPU {GPU.name}.")


def test_hardware_with_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "detect_hardware", lambda: HardwareInfo((GPU,), 16))
    monkeypatch.setattr(cli, "choose_device", fake_decision)
    result = invoke("hardware")
    assert result.exit_code == 0
    out = result.output
    for text in (GPU.name, "8.0 GB", "7.2 GB", "581.42", "CPUs: 16"):
        assert text in out
    for text in ("rápida", "small", "equilibrada", "medium", "máxima", "large-v3"):
        assert text in out
    assert "VRAM insuficiente para a máxima. Usando a CPU." in out
    assert out.count("GPU (CUDA)") == 2


def test_hardware_without_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "detect_hardware", lambda: HardwareInfo((), 4))
    monkeypatch.setattr(
        cli,
        "choose_device",
        lambda requested, precision, info: DeviceDecision(
            Device.CPU, None, "Nenhuma GPU NVIDIA foi encontrada. Usando a CPU."
        ),
    )
    result = invoke("hardware")
    assert "Nenhuma GPU NVIDIA encontrada." in result.output
    assert result.output.count("Nenhuma GPU NVIDIA foi encontrada. Usando a CPU.") == 3


# --- Formatação ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("seconds", "expected"), [(7.29, "7,3 s"), (59.94, "59,9 s"), (125.0, "2 min 05 s")]
)
def test_format_seconds(seconds: float, expected: str) -> None:
    assert cli.format_seconds(seconds) == expected


@pytest.mark.parametrize(("seconds", "expected"), [(15.0, "0:15"), (3723.4, "1:02:03")])
def test_format_clock(seconds: float, expected: str) -> None:
    assert cli.format_clock(seconds) == expected


@pytest.mark.parametrize(
    ("name", "level", "shown"),
    [
        ("huggingface_hub.utils._http", logging.WARNING, False),
        ("huggingface_hub", logging.ERROR, True),
        ("separador.engines", logging.WARNING, True),
        ("huggingface_hubx", logging.WARNING, True),
    ],
)
def test_third_party_notices_stay_out_of_the_console(name: str, level: int, shown: bool) -> None:
    record = logging.LogRecord(name, level, "", 0, "aviso", None, None)
    assert cli.not_third_party_notice(record) is shown


@pytest.mark.parametrize("details", [False, True])
def test_huggingface_warning_only_with_details(
    tmp_path: Path, pipeline: FakePipeline, monkeypatch: pytest.MonkeyPatch, details: bool
) -> None:
    def run_with_notice(
        job: JobConfig, on_progress: ProgressCallback, cancel: CancelToken
    ) -> JobResult:
        logging.getLogger("huggingface_hub.utils._http").warning("Please set a HF_TOKEN")
        return make_result(job)

    monkeypatch.setattr(pipeline, "run", run_with_notice)
    args: list[str | Path] = ["processar", tmp_path / "a.mkv", *(["--detalhes"] if details else [])]
    assert ("HF_TOKEN" in invoke(*args).output) is details
    log = (tmp_path / "logs" / config.LOG_FILENAME).read_text(encoding="utf-8")
    assert "HF_TOKEN" in log  # no arquivo de log, sempre


# --- modelos ------------------------------------------------------------------------------


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> FakeModelStore:
    fake = FakeModelStore([DEMUCS, SMALL])
    monkeypatch.setattr(cli, "model_manager_factory", lambda: ModelManager(fake))
    return fake


def test_models_lists_status_and_disk_usage(store: FakeModelStore) -> None:
    result = runner.invoke(cli.app, ["modelos"])
    assert result.exit_code == config.EXIT_OK
    lines = result.output.splitlines()
    rows = {name: next(line for line in lines if name in line) for name in ("small", "large-v3")}
    assert "Baixado (484 MB)" in rows["small"]
    assert "precisão rápida" in rows["small"]
    assert "Não baixado (3,1 GB)" in rows["large-v3"]
    assert "Espaço em disco ocupado: 568 MB" in result.output
    assert f"Pasta: {config.MODELS_DIR}" in result.output
    assert store.downloads == []


def test_models_download(store: FakeModelStore) -> None:
    result = runner.invoke(cli.app, ["modelos", "baixar", "--precisao", "maxima"])
    assert result.exit_code == config.EXIT_OK
    assert store.downloads == [LARGE]
    assert "Baixando o modelo Whisper large-v3: 100% (3,1 GB de 3,1 GB)" in result.output
    assert "Baixado (3,1 GB)" in result.output


def test_models_download_uses_the_default_precision(store: FakeModelStore) -> None:
    assert runner.invoke(cli.app, ["modelos", "baixar"]).exit_code == config.EXIT_OK
    assert store.downloads == [MEDIUM]


def test_models_download_with_translation(store: FakeModelStore) -> None:
    command = ["modelos", "baixar", "--precisao", "rapida", "--traducao", "natural"]
    result = runner.invoke(cli.app, command)
    assert result.exit_code == config.EXIT_OK
    assert store.downloads == [HY_MT_LARGE]


def test_models_download_with_the_speaker_models(store: FakeModelStore) -> None:
    command = ["modelos", "baixar", "--precisao", "rapida", "--falantes"]
    result = runner.invoke(cli.app, command)
    assert result.exit_code == config.EXIT_OK
    assert store.downloads == [NEMOTRON, CAMPPLUS]
    assert "Falas separadas por pessoa" in result.output


def test_models_already_downloaded(store: FakeModelStore) -> None:
    result = runner.invoke(cli.app, ["modelos", "baixar", "--precisao", "rapida"])
    assert result.exit_code == config.EXIT_OK
    assert "já estavam baixados" in result.output
    assert store.connection_checks == 0


def test_models_download_offline(store: FakeModelStore) -> None:
    store.offline = True
    result = runner.invoke(cli.app, ["modelos", "baixar", "--precisao", "maxima"])
    assert result.exit_code == config.EXIT_ERROR
    assert "Erro: Sem conexão para baixar o modelo Whisper large-v3." in result.output


def test_models_download_cancelled(store: FakeModelStore) -> None:
    def cancelled() -> None:
        raise ProcessingCancelled("Cancelado.")

    store.on_part = cancelled
    result = runner.invoke(cli.app, ["modelos", "baixar", "--precisao", "maxima"])
    assert result.exit_code == config.EXIT_CANCELLED
    assert "continua de onde parou" in result.output


def test_models_invalid_precision(store: FakeModelStore) -> None:
    result = runner.invoke(cli.app, ["modelos", "baixar", "--precisao", "otima"])
    assert result.exit_code == config.EXIT_USAGE
    assert store.downloads == []


# --- traduzir -----------------------------------------------------------------------------


class FakeSubtitleTranslator:
    """Tradução falsa: "falha*" e "cancela*" no nome do arquivo escolhem o desfecho."""

    def __init__(self) -> None:
        self.jobs: list[SubtitleTranslationJob] = []
        self.skip = False

    def run(
        self, job: SubtitleTranslationJob, on_progress: ProgressCallback, cancel: CancelToken
    ) -> SubtitleTranslationResult:
        self.jobs.append(job)
        on_progress(ProgressEvent(StepName.TRANSLATE, 0.5, 0.5, "Traduzindo a legenda…"))
        if job.input_path.name.startswith("falha"):
            raise SeparadorError("Não foi possível traduzir.", "detalhe interno")
        if job.input_path.name.startswith("cancela"):
            raise ProcessingCancelled("Cancelado.")
        output = None if self.skip else job.input_path.with_suffix(".en.srt")
        return SubtitleTranslationResult(output, "pt", 7, 3.0, Device.CUDA, ("aviso de teste",))


@pytest.fixture
def translator(monkeypatch: pytest.MonkeyPatch) -> FakeSubtitleTranslator:
    fake = FakeSubtitleTranslator()
    monkeypatch.setattr(cli, "subtitle_translator_factory", lambda: fake)
    return fake


def test_translate_with_defaults(tmp_path: Path, translator: FakeSubtitleTranslator) -> None:
    subtitle = tmp_path / "legenda.srt"
    result = invoke("traduzir", subtitle, "--para", "en")
    assert result.exit_code == config.EXIT_OK, result.output
    assert translator.jobs == [SubtitleTranslationJob(subtitle.resolve(), "en")]
    assert "legenda.en.srt" in result.output
    assert "Português" in result.output
    assert "Aviso: aviso de teste" in result.output


def test_every_translate_option(tmp_path: Path, translator: FakeSubtitleTranslator) -> None:
    result = invoke(
        "traduzir", tmp_path / "a.srt",
        "--para", "pt-BR",
        "--de", "ja",
        "--traducao-natural",
        "--dispositivo", "cpu",
        "--max-caracteres", "30",
        "--linhas", "1",
    )  # fmt: skip
    assert result.exit_code == config.EXIT_OK, result.output
    [job] = translator.jobs
    assert (job.target_language, job.source_language) == ("pt", "ja")
    assert job.quality is TranslationQuality.NATURAL
    assert job.device is Device.CPU
    assert job.subtitle_rules == SubtitleRules(max_chars_per_line=30, max_lines=1)


def test_skipped_translation_shows_only_the_warning(
    tmp_path: Path, translator: FakeSubtitleTranslator
) -> None:
    translator.skip = True
    result = invoke("traduzir", tmp_path / "a.srt", "--para", "en")
    assert result.exit_code == config.EXIT_OK
    assert "Aviso: aviso de teste" in result.output
    assert "Arquivo" not in result.output


@pytest.mark.parametrize(
    ("name", "code", "message"),
    [
        ("falha.srt", config.EXIT_ERROR, "Erro: Não foi possível traduzir."),
        ("cancela.srt", config.EXIT_CANCELLED, "Cancelado."),
    ],
)
def test_translate_failures(
    tmp_path: Path, translator: FakeSubtitleTranslator, name: str, code: int, message: str
) -> None:
    result = invoke("traduzir", tmp_path / name, "--para", "en")
    assert result.exit_code == code
    assert message in result.output


@pytest.mark.parametrize("options", [(), ("--para", "xx"), ("--para", "en", "--de", "xx")])
def test_translate_usage_errors(
    tmp_path: Path, translator: FakeSubtitleTranslator, options: tuple[str, ...]
) -> None:
    assert invoke("traduzir", tmp_path / "a.srt", *options).exit_code == config.EXIT_USAGE
    assert translator.jobs == []


# --- glossarios e --glossario ---------------------------------------------------------------

WITCHER = Glossary("The Witcher 3", (GlossaryEntry("Geralt", ("Gerald",)), GlossaryEntry("Ciri")))


@pytest.fixture
def glossaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GlossaryStore:
    """Loja de glossários numa pasta temporária, com um glossário."""
    store = GlossaryStore(tmp_path / "glossarios")
    store.save(WITCHER)
    monkeypatch.setattr(cli, "glossary_store_factory", lambda: store)
    return store


def test_process_with_glossary(
    tmp_path: Path, pipeline: FakePipeline, glossaries: GlossaryStore
) -> None:
    pipeline.names_corrected = 3
    result = invoke("processar", tmp_path / "a.mp4", "--glossario", "the witcher 3")
    assert result.exit_code == config.EXIT_OK, result.output
    assert [job.glossary for job in pipeline.jobs] == [WITCHER]
    assert "3 nomes corrigidos pelo glossário" in result.output


def test_process_without_glossary(tmp_path: Path, pipeline: FakePipeline) -> None:
    result = invoke("processar", tmp_path / "a.mp4")
    assert pipeline.jobs[0].glossary is None
    assert "Glossário" not in result.output


def test_glossary_from_a_csv_file(
    tmp_path: Path, translator: FakeSubtitleTranslator, glossaries: GlossaryStore
) -> None:
    path = tmp_path / "Amigo.CSV"
    path.write_text("Barley;Barely\n", encoding="utf-8")
    result = invoke("traduzir", tmp_path / "a.srt", "--para", "pt", "--glossario", path)
    assert result.exit_code == config.EXIT_OK, result.output
    expected = Glossary("Amigo", (GlossaryEntry("Barley", ("Barely",)),))
    assert [job.glossary for job in translator.jobs] == [expected]
    assert glossaries.load_all() == [WITCHER]  # o arquivo não é importado


def test_unknown_glossary(
    tmp_path: Path,
    pipeline: FakePipeline,
    translator: FakeSubtitleTranslator,
    glossaries: GlossaryStore,
) -> None:
    for command in (("processar", "a.mp4"), ("traduzir", "a.srt", "--para", "en")):
        result = invoke(*command, "--glossario", "Zelda")
        assert result.exit_code == config.EXIT_ERROR
        assert "Glossário “Zelda” não encontrado. Existentes: “The Witcher 3”." in result.output
    assert pipeline.jobs == []
    assert translator.jobs == []


def test_split_speakers_needs_the_subtitles(tmp_path: Path, pipeline: FakePipeline) -> None:
    result = invoke("processar", tmp_path / "a.mp4", "--separar-falantes", "--sem-legenda")
    assert result.exit_code == config.EXIT_USAGE
    assert pipeline.jobs == []


def test_glossary_needs_the_subtitles(tmp_path: Path, pipeline: FakePipeline) -> None:
    result = invoke("processar", "a.mp4", "--glossario", "x", "--sem-legenda")
    assert result.exit_code == config.EXIT_USAGE


def test_glossaries_list(glossaries: GlossaryStore) -> None:
    result = invoke("glossarios")
    assert result.exit_code == config.EXIT_OK
    assert "The Witcher 3" in result.output
    assert str(glossaries.folder) in result.output
    glossaries.delete("The Witcher 3")
    assert "Nenhum glossário" in invoke("glossarios").output


def test_import_glossary(tmp_path: Path, glossaries: GlossaryStore) -> None:
    path = tmp_path / "The Witcher 3.csv"
    path.write_text("termo;variacoes;traducao\nRoach;;Carpeado\n", encoding="utf-8")
    refused = invoke("glossarios", "importar", path)
    assert refused.exit_code == config.EXIT_ERROR
    assert "--substituir" in refused.output
    assert glossaries.load_all() == [WITCHER]
    named = invoke("glossarios", "importar", path, "--nome", "Outro")
    assert "Glossário “Outro” salvo com 1 termo(s)." in named.output
    assert invoke("glossarios", "importar", path, "--substituir").exit_code == config.EXIT_OK
    entries = (GlossaryEntry("Roach", (), "Carpeado"),)
    assert glossaries.load_all() == [Glossary("Outro", entries), Glossary(WITCHER.name, entries)]


def test_import_invalid_file(tmp_path: Path, glossaries: GlossaryStore) -> None:
    result = invoke("glossarios", "importar", tmp_path / "nada.csv")
    assert result.exit_code == config.EXIT_ERROR
    assert "Não foi possível ler" in result.output


def test_export_glossary(
    tmp_path: Path, glossaries: GlossaryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = invoke("glossarios", "exportar", "the witcher 3")
    assert result.exit_code == config.EXIT_OK, result.output
    path = tmp_path / "The Witcher 3.csv"
    assert read_csv(path) == WITCHER
    path.write_text("meu arquivo", encoding="utf-8")
    assert invoke("glossarios", "exportar", WITCHER.name).exit_code == config.EXIT_ERROR
    assert path.read_text(encoding="utf-8") == "meu arquivo"
    assert invoke("glossarios", "exportar", WITCHER.name, path, "--substituir").exit_code == 0
    assert read_csv(path) == WITCHER
    assert invoke("glossarios", "exportar", "Zelda").exit_code == config.EXIT_ERROR
