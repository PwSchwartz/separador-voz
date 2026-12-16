"""O catálogo precisa acompanhar o que os pacotes demucs e faster-whisper carregam."""

from importlib import resources

import pytest
import yaml
from faster_whisper.utils import _MODELS

from separador import config
from separador.engines.model_catalog import (
    CATALOG,
    DEMUCS_ENGINE,
    WHISPER_ENGINE,
    WHISPER_SOURCES,
)
from separador.engines.separators.demucs import DemucsSeparator
from separador.engines.transcribers.faster_whisper import FasterWhisperTranscriber
from separador.models import Precision


def test_engine_names_match_the_registered_engines() -> None:
    assert DemucsSeparator.name == DEMUCS_ENGINE == config.DEFAULT_SEPARATOR
    assert FasterWhisperTranscriber.name == WHISPER_ENGINE == config.DEFAULT_TRANSCRIBER


def test_one_separation_model_and_one_transcription_model_per_precision() -> None:
    assert [source.model.precision for source in CATALOG] == [None, *Precision]
    assert [source.model.name for source in CATALOG] == [
        "Demucs htdemucs",
        "Whisper small",
        "Whisper medium",
        "Whisper large-v3",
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
    assert [source.model.size_mb for source in CATALOG] == [84, 486, 1531, 3091]
