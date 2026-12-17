"""O catálogo precisa acompanhar o que os pacotes demucs e faster-whisper carregam."""

from importlib import resources

import pytest
import yaml
from faster_whisper.utils import _MODELS

from separador import config
from separador.engines.diarizers.engine import NemotronDiarizer
from separador.engines.model_catalog import (
    CAMPPLUS_SOURCE,
    CATALOG,
    DEMUCS_ENGINE,
    HY_MT_ENGINE,
    HY_MT_SOURCES,
    NEMOTRON_ENGINE,
    NEMOTRON_SOURCE,
    WHISPER_ENGINE,
    WHISPER_SOURCES,
)
from separador.engines.separators.demucs import DemucsSeparator
from separador.engines.transcribers.faster_whisper import FasterWhisperTranscriber
from separador.engines.translators.hy_mt import HyMtTranslator
from separador.models import Precision, TranslationQuality


def test_engine_names_match_the_registered_engines() -> None:
    assert DemucsSeparator.name == DEMUCS_ENGINE == config.DEFAULT_SEPARATOR
    assert FasterWhisperTranscriber.name == WHISPER_ENGINE == config.DEFAULT_TRANSCRIBER
    assert HyMtTranslator.name == HY_MT_ENGINE == config.DEFAULT_TRANSLATOR
    assert NemotronDiarizer.name == NEMOTRON_ENGINE == config.DEFAULT_DIARIZER


def test_one_model_per_precision_and_per_translation_quality() -> None:
    assert [source.model.precision for source in CATALOG] == [None, *Precision, *[None] * 4]
    assert [source.model.translation for source in CATALOG[4:6]] == list(TranslationQuality)
    assert all(source.model.translation is None for source in CATALOG[:4] + CATALOG[6:])
    assert [source.model.name for source in CATALOG] == [
        "Demucs htdemucs",
        "Whisper small",
        "Whisper medium",
        "Whisper large-v3",
        "Hy-MT3 1.8B",
        "Hy-MT3 7B",
        "Nemotron 3 Diarization",
        "CAM++",
    ]


def test_demucs_files_match_the_package() -> None:
    from demucs.hf import DEFAULT_NAMESPACE, hf_repo_name

    assert f"{DEFAULT_NAMESPACE}/{hf_repo_name(config.DEMUCS_MODEL)}" == config.DEMUCS_PIN.repo_id
    bag = resources.files("demucs").joinpath("remote", f"{config.DEMUCS_MODEL}.yaml")
    signatures = yaml.safe_load(bag.read_text(encoding="utf-8"))["models"]
    expected = {f"{config.DEMUCS_MODEL}.yaml", *(f"{name}.safetensors" for name in signatures)}
    assert {file.name for file in config.DEMUCS_PIN.files} == expected


@pytest.mark.parametrize("precision", list(Precision))
def test_whisper_pins_match_the_package(precision: Precision) -> None:
    pin = config.WHISPER_PINS[precision]
    assert pin.repo_id == _MODELS[config.WHISPER_MODELS[precision]]
    names = {file.name for file in pin.files}
    # Sem o tokenizer.json, o faster-whisper baixaria um de outro repositório.
    assert {"config.json", "tokenizer.json", "model.bin"} <= names
    assert any(name.startswith("vocabulary.") for name in names)


def test_each_precision_uses_its_own_whisper_pin() -> None:
    for precision, name in config.WHISPER_MODELS.items():
        source = WHISPER_SOURCES[name]
        assert source.model.precision is precision
        assert source.pin is config.WHISPER_PINS[precision]


def test_download_sizes_come_from_the_pins() -> None:
    sizes = [source.model.size_mb for source in CATALOG]
    assert sizes == [84, 486, 1531, 3091, 1348, 5146, 398, 28]


def test_speaker_models_are_the_measured_ones() -> None:
    nemotron, campplus = NEMOTRON_SOURCE, CAMPPLUS_SOURCE
    assert nemotron.model.engine == campplus.model.engine == NEMOTRON_ENGINE
    # O .onnx abre o .onnx_data que está na mesma pasta: um não serve sem o outro.
    names = [file.name for file in nemotron.pin.files]
    assert sorted(names) == ["onnx/model.onnx", "onnx/model.onnx_data"]
    assert config.NEMOTRON_MODEL_FILE in names
    [file] = campplus.pin.files
    assert "campplus" in file.name
    assert file.name.endswith(".onnx")


@pytest.mark.parametrize("quality", list(TranslationQuality))
def test_translation_models_are_single_gguf_files_from_tencent(
    quality: TranslationQuality,
) -> None:
    pin = HY_MT_SOURCES[quality].pin
    assert pin is config.HY_MT_PINS[quality]
    assert pin.repo_id.startswith("tencent/Hy-MT3-")
    [file] = pin.files
    assert file.name.endswith("-Q4_K_M.gguf")
