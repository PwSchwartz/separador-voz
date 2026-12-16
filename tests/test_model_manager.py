"""Testes da escolha dos modelos, da etapa de download e do ModelManager."""

import pytest

from separador import config
from separador.cancellation import CancelToken
from separador.errors import ModelDownloadError, ProcessingCancelled
from separador.formatting import BYTES_PER_MB
from separador.model_manager import (
    ModelManager,
    missing_models,
    model_usage,
    required_engines,
    status_text,
)
from separador.models import (
    AiModel,
    DownloadProgress,
    ModelStatus,
    Precision,
    TranslationQuality,
)
from separador.steps.download_models import download_message, run_download_models
from tests.fakes import (
    DEMUCS,
    HY_MT_LARGE,
    HY_MT_SMALL,
    LARGE,
    MEDIUM,
    SMALL,
    FakeModelStore,
)


@pytest.mark.parametrize(
    ("installed", "subtitles", "precision", "expected"),
    [
        ((), True, Precision.FAST, (DEMUCS, SMALL)),
        ((), True, Precision.MAX, (DEMUCS, LARGE)),
        ((), False, Precision.MAX, (DEMUCS,)),
        ((DEMUCS,), True, Precision.BALANCED, (MEDIUM,)),
        ((DEMUCS, SMALL), True, Precision.BALANCED, (MEDIUM,)),
        ((DEMUCS, MEDIUM), True, Precision.BALANCED, ()),
        ((MEDIUM,), True, Precision.BALANCED, (DEMUCS,)),
    ],
)
def test_missing_models(
    installed: tuple[AiModel, ...],
    subtitles: bool,
    precision: Precision,
    expected: tuple[AiModel, ...],
) -> None:
    statuses = FakeModelStore(installed).status()
    engines = required_engines(subtitles=subtitles)
    assert missing_models(statuses, engines, precision) == expected


def test_models_of_other_engines_are_ignored() -> None:
    assert missing_models(FakeModelStore().status(), ("outro",), Precision.FAST) == ()


# --- Etapa ---------------------------------------------------------------------------------


def test_step_progress_covers_all_models_by_size() -> None:
    store = FakeModelStore()
    events: list[DownloadProgress] = []
    run_download_models(store, [DEMUCS, SMALL], events.append, CancelToken())
    fractions = [event.fraction for event in events]
    assert fractions == sorted(fractions)
    assert fractions[0] == 0.0
    assert fractions[-1] == 1.0
    end_of_demucs = [event.fraction for event in events if event.model is DEMUCS][-1]
    assert end_of_demucs == pytest.approx(84 / (84 + 484))
    assert store.connection_checks == 1


def test_step_without_models_does_not_touch_the_network() -> None:
    store = FakeModelStore()
    store.offline = True
    run_download_models(store, [], lambda event: None, CancelToken())
    assert store.connection_checks == 0


def test_step_already_cancelled() -> None:
    cancel = CancelToken()
    cancel.cancel()
    store = FakeModelStore()
    with pytest.raises(ProcessingCancelled):
        run_download_models(store, [DEMUCS], lambda event: None, cancel)
    assert store.connection_checks == 0


def test_download_message() -> None:
    progress = DownloadProgress(MEDIUM, 680 * BYTES_PER_MB, 1511 * BYTES_PER_MB, 0.5)
    assert download_message(progress) == (
        "Baixando o modelo Whisper medium: 45% (680 MB de 1,5 GB)"
    )


# --- ModelManager --------------------------------------------------------------------------


def test_overview() -> None:
    overview = ModelManager(FakeModelStore([DEMUCS, SMALL])).overview()
    assert [status.installed for status in overview.statuses] == [True, True, *[False] * 4]
    assert overview.disk_bytes == (84 + 484) * BYTES_PER_MB
    assert overview.folder == config.MODELS_DIR
    assert overview.missing_for(Precision.FAST) == ()
    assert overview.missing_for(Precision.MAX) == (LARGE,)
    assert overview.missing_for(Precision.FAST, TranslationQuality.STANDARD) == (HY_MT_SMALL,)
    assert overview.missing_for(None, TranslationQuality.NATURAL) == (HY_MT_LARGE,)
    assert overview.missing_for(None) == ()


def test_download_brings_everything_the_precision_needs() -> None:
    store = FakeModelStore()
    manager = ModelManager(store)
    assert manager.download(Precision.FAST, lambda event: None, CancelToken()) == (DEMUCS, SMALL)
    assert manager.download(Precision.FAST, lambda event: None, CancelToken()) == ()
    assert store.downloads == [DEMUCS, SMALL]


def test_download_of_a_translation_model_alone() -> None:
    store = FakeModelStore()
    quality = TranslationQuality.STANDARD
    downloaded = ModelManager(store).download(None, lambda event: None, CancelToken(), quality)
    assert downloaded == (HY_MT_SMALL,)
    assert store.downloads == [HY_MT_SMALL]


def test_offline_download() -> None:
    store = FakeModelStore()
    store.offline = True
    with pytest.raises(ModelDownloadError):
        ModelManager(store).download(Precision.FAST, lambda event: None, CancelToken())
    assert store.downloads == []


def test_delete_all() -> None:
    store = FakeModelStore([DEMUCS])
    ModelManager(store).delete_all()
    assert store.deletions == 1


def test_texts() -> None:
    assert status_text(ModelStatus(SMALL, True, 486_000_000)) == "Baixado (486 MB)"
    assert status_text(ModelStatus(SMALL, False, 0)) == "Não baixado (484 MB)"
    assert status_text(ModelStatus(LARGE, False, 120_000_000)) == "Incompleto (120 MB de 3,1 GB)"
    assert model_usage(DEMUCS) == "Separação da voz (todas as precisões)"
    assert model_usage(LARGE) == "Transcrição na precisão máxima"
    assert model_usage(HY_MT_SMALL) == "Tradução padrão das legendas"
    assert model_usage(HY_MT_LARGE) == "Tradução natural das legendas (exige GPU com ≥ 7 GB)"
