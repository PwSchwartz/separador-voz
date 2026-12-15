"""O catálogo precisa acompanhar o que os pacotes demucs e faster-whisper carregam."""

from importlib import resources

import pytest
import yaml
from faster_whisper.utils import _MODELS

from separador import config
from separador.engines.model_catalog import CATALOG, DEMUCS_ENGINE, WHISPER_ENGINE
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

    assert f"{DEFAULT_NAMESPACE}/{hf_repo_name(config.DEMUCS_MODEL)}" == config.DEMUCS_REPO
    bag = resources.files("demucs").joinpath("remote", f"{config.DEMUCS_MODEL}.yaml")
    signatures = yaml.safe_load(bag.read_text(encoding="utf-8"))["models"]
    expected = {f"{config.DEMUCS_MODEL}.yaml", *(f"{name}.safetensors" for name in signatures)}
    assert set(config.DEMUCS_FILES) == expected


@pytest.mark.parametrize("precision", list(Precision))
def test_whisper_repositories_match_the_package(precision: Precision) -> None:
    source = next(source for source in CATALOG if source.model.precision is precision)
    assert source.repo_id == _MODELS[config.WHISPER_MODELS[precision]]


def test_whisper_uses_only_the_files_of_the_model() -> None:
    source = CATALOG[1]
    assert all(source.uses(name) for name in source.required)
    assert source.uses("vocabulary.json")
    assert source.uses("vocabulary.txt")
    assert not source.uses("README.md")
    assert not source.uses(".gitattributes")
