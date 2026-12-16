"""Motor do Hy-MT3 com um servidor falso (sem llama.cpp nem modelo)."""

import threading
from collections.abc import Callable

import pytest

from separador import config
from separador.cancellation import CancelToken
from separador.engines.base import Translator
from separador.engines.translators import hy_mt
from separador.engines.translators.hy_mt import HyMtTranslator, build_prompt, has_term
from separador.errors import ModelDownloadError, ProcessingCancelled, TranslationError
from separador.models import Device, GlossaryTerm, HardwareInfo, TranslationQuality

STANDARD, NATURAL = TranslationQuality.STANDARD, TranslationQuality.NATURAL
TERMS = (
    GlossaryTerm("save point", "checkpoint"),
    GlossaryTerm("boss", "chefão"),
    GlossaryTerm("Ember Warden", "Ember Warden"),  # mantido como está
)


class FakeServer:
    """Responde com o texto do pedido em maiúsculas."""

    def __init__(self, on_prompt: Callable[[str], None] = lambda prompt: None) -> None:
        self.prompts: list[str] = []
        self.closes = 0
        self._on_prompt = on_prompt

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        self._on_prompt(prompt)
        return prompt.rsplit("\n\n", 1)[-1].upper()

    def close(self) -> None:
        self.closes += 1


class Factory:
    """Abre servidores falsos; `failures` diz em que dispositivo a abertura falha."""

    def __init__(self, *servers: FakeServer, failures: dict[Device, Exception] | None = None):
        self.servers = list(servers)
        self.failures = failures or {}
        self.opened: list[tuple[TranslationQuality, Device]] = []

    def __call__(
        self, quality: TranslationQuality, device: Device, cancel: CancelToken
    ) -> FakeServer:
        self.opened.append((quality, device))
        if device in self.failures:
            raise self.failures[device]
        if len(self.servers) < len(self.opened):
            self.servers.append(FakeServer())
        return self.servers[len(self.opened) - 1]


def translate(
    engine: Translator,
    *texts: str,
    quality: TranslationQuality = STANDARD,
    device: Device = Device.CPU,
    progress: list[float] | None = None,
    cancel: CancelToken | None = None,
) -> list[str]:
    fractions = progress if progress is not None else []
    return engine.translate(
        texts, "en", "pt", quality, device, fractions.append, cancel or CancelToken()
    )


# --- Pedido ----------------------------------------------------------------------------


def test_prompt_follows_the_model_card() -> None:
    assert build_prompt("Hello.", "pt") == (
        "Translate the following text into Brazilian Portuguese. Note that you should only "
        "output the translated result without any additional explanation:\n\nHello."
    )


def test_prompt_with_glossary_has_only_the_terms_in_the_text() -> None:
    prompt = build_prompt("The Ember Warden is the last Boss.", "pt", TERMS)
    assert prompt == (
        "Reference the following translations:\n"
        "boss translates to chefão\n"
        "Ember Warden translates to Ember Warden\n\n"
        "Translate the following text into Brazilian Portuguese. Note that you must ONLY output "
        "the translated result without any additional explanation:\n\n"
        "The Ember Warden is the last Boss."
    )


def test_glossary_without_matches_uses_the_plain_prompt() -> None:
    assert build_prompt("Hello.", "pt", TERMS) == build_prompt("Hello.", "pt")


@pytest.mark.parametrize(
    ("text", "term", "expected"),
    [
        ("Open the chest!", "chest", True),
        ("CHEST", "chest", True),
        ("The orchestra plays", "chest", False),
        ("Two bosses", "boss", False),
        ("中ボスを倒せ", "ボス", True),
        ("Use C++ here", "C++", True),
    ],
)
def test_has_term(text: str, term: str, expected: bool) -> None:
    assert has_term(text, term) is expected


def test_every_offered_language_has_a_name_for_the_prompt() -> None:
    assert set(config.HY_MT_LANGUAGE_NAMES) == set(config.SPOKEN_LANGUAGES)


def test_unknown_target_language() -> None:
    with pytest.raises(TranslationError, match="xx"):
        HyMtTranslator(Factory()).translate(
            ["a"], "en", "xx", STANDARD, Device.CPU, lambda f: None, CancelToken()
        )


# --- Tradução --------------------------------------------------------------------------


def test_answers_keep_the_order_of_the_texts() -> None:
    progress: list[float] = []
    texts = [f"texto {number}" for number in range(20)]
    engine = HyMtTranslator(Factory())
    assert translate(engine, *texts, progress=progress) == [text.upper() for text in texts]
    assert progress[0] == 0.0
    assert progress == sorted(progress)
    assert progress[-1] == 1.0
    assert engine.last_device is Device.CPU
    assert engine.last_fallback_reason is None


def test_server_is_reused_until_the_model_or_device_changes() -> None:
    factory = Factory()
    engine = HyMtTranslator(factory)
    translate(engine, "a")
    translate(engine, "b")
    assert factory.opened == [(STANDARD, Device.CPU)]
    translate(engine, "c", quality=NATURAL)
    assert factory.opened[1:] == [(NATURAL, Device.CPU)]
    assert [server.closes for server in factory.servers] == [1, 0]


def test_release_closes_the_server_and_can_be_repeated() -> None:
    factory = Factory()
    engine = HyMtTranslator(factory)
    engine.release()
    translate(engine, "a")
    engine.release()
    engine.release()
    assert factory.servers[0].closes == 1
    translate(engine, "a")  # carrega de novo
    assert len(factory.opened) == 2


def test_gpu_failure_to_load_falls_back_to_the_cpu_with_the_same_model() -> None:
    error = TranslationError("Não carregou.", "vk::Device::allocateMemory: ErrorOutOfDeviceMemory")
    factory = Factory(FakeServer(), FakeServer(), failures={Device.CUDA: error})
    engine = HyMtTranslator(factory)
    assert translate(engine, "a", quality=NATURAL, device=Device.CUDA) == ["A"]
    assert factory.opened == [(NATURAL, Device.CUDA), (NATURAL, Device.CPU)]
    assert engine.last_device is Device.CPU
    assert engine.last_fallback_reason is not None
    assert "faltou memória na GPU" in engine.last_fallback_reason


def test_gpu_failure_in_the_middle_redoes_everything_on_the_cpu() -> None:
    def fail(prompt: str) -> None:
        if prompt.endswith("b"):
            raise TranslationError("Parou de responder.")

    broken, healthy = FakeServer(fail), FakeServer()
    engine = HyMtTranslator(Factory(broken, healthy))
    assert translate(engine, "a", "b", "c", device=Device.CUDA) == ["A", "B", "C"]
    assert broken.closes == 1
    assert len(healthy.prompts) == 3
    assert engine.last_device is Device.CPU


def test_cpu_failure_is_an_error() -> None:
    factory = Factory(failures={device: RuntimeError("bug") for device in Device})
    with pytest.raises(TranslationError, match="Não foi possível traduzir"):
        translate(HyMtTranslator(factory), "a", device=Device.CUDA)
    assert [device for _, device in factory.opened] == [Device.CUDA, Device.CPU]


def test_missing_model_does_not_try_the_cpu() -> None:
    factory = Factory(failures={Device.CUDA: ModelDownloadError("Falta o modelo.")})
    with pytest.raises(ModelDownloadError):
        translate(HyMtTranslator(factory), "a", device=Device.CUDA)
    assert len(factory.opened) == 1


def test_cancel_closes_the_server_without_falling_back() -> None:
    cancel = CancelToken()
    released = threading.Event()

    def wait_for_close(prompt: str) -> None:
        cancel.cancel()
        released.wait(5)

    server = FakeServer(wait_for_close)
    factory = Factory(server)
    with pytest.raises(ProcessingCancelled):
        translate(HyMtTranslator(factory), *"abcdefgh", device=Device.CUDA, cancel=cancel)
    released.set()
    assert server.closes == 1
    assert len(factory.opened) == 1
    assert len(server.prompts) <= config.HY_MT_PARALLEL_REQUESTS


def test_cancel_before_starting() -> None:
    cancel = CancelToken()
    cancel.cancel()
    factory = Factory()
    with pytest.raises(ProcessingCancelled):
        translate(HyMtTranslator(factory), "a", cancel=cancel)
    assert factory.opened == []


def test_auto_without_nvidia_goes_straight_to_the_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hy_mt, "detect_hardware", lambda: HardwareInfo((), 4))
    engine = HyMtTranslator(Factory())
    translate(engine, "a", device=Device.AUTO)
    assert engine.last_device is Device.CPU
    assert engine.last_fallback_reason is None
