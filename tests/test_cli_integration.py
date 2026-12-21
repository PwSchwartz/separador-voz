"""Integração da linha de comando: `uv run separador processar` num subprocesso.

Usa o mesmo vídeo sintético de duas faixas do teste de integração do pipeline.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from separador import config
from tests.test_pipeline_integration import EXPECTED_WORDS, make_test_video, words_in_srt

pytestmark = [pytest.mark.models, pytest.mark.gpu, pytest.mark.ffmpeg]

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_cli_processes_synthetic_video(tmp_path: Path) -> None:
    uv = shutil.which("uv")
    if uv is None:
        pytest.fail("O uv não foi encontrado no PATH; ele é necessário para este teste.")
    video = make_test_video(tmp_path / "Gameplay teste.mkv")
    output_dir = tmp_path / "saida"

    completed = subprocess.run(
        [
            uv, "run", "separador", "processar", str(video),
            "--faixa", "0", "--saida", str(output_dir), "--precisao", "rapida",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        timeout=600,
        check=False,
    )  # fmt: skip
    stdout = completed.stdout.decode("utf-8")
    assert completed.returncode == config.EXIT_OK, stdout + completed.stderr.decode("utf-8")

    folder = output_dir / "Gameplay teste"
    names = {p.name for p in folder.iterdir()}
    assert names == {"voz.wav", "fundo.wav", "legenda.srt", config.SAVED_JOB_DIRNAME}
    assert (folder / config.SAVED_JOB_DIRNAME / config.SAVED_JOB_FILENAME).is_file()
    found = words_in_srt(folder / "legenda.srt")
    assert len(found & EXPECTED_WORDS) >= 6, f"palavras na legenda: {sorted(found)}"
    assert "voz.wav, fundo.wav, legenda.srt" in stdout
    assert "GPU (CUDA)" in stdout
