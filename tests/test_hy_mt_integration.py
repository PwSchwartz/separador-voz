"""Integração com o Hy-MT3 1.8B real, pelo llama.cpp, na CPU e na GPU.

O modelo é baixado para MODELS_DIR na primeira execução. O llama.cpp vem de
packaging/llama_cpp.py; sem ele, estes testes falham em vez de serem pulados.
"""

from collections.abc import Iterator

import pytest

from separador.cancellation import CancelToken
from separador.engines.model_catalog import HY_MT_SOURCES
from separador.engines.translators.hy_mt import HyMtTranslator, ServerLike, start_server
from separador.errors import TranslationError
from separador.hardware import clear_hardware_cache, detect_hardware
from separador.models import (
    Cue,
    Device,
    GlossaryTerm,
    SubtitleRules,
    TranslatedSubtitles,
    TranslationQuality,
)
from separador.steps.translate import run_translation
from separador.subtitles.builder import rules_for_language, text_width
from separador.subtitles.language import guess_language
from tests.hub_cache import ensure_downloaded

pytestmark = pytest.mark.models

QUALITY = TranslationQuality.STANDARD
RULES = SubtitleRules()
# A segunda frase ocupa três blocos, e o bloco 5 tem o fim de uma frase e outra inteira.
SUBTITLE = [
    Cue(1, 1.0, 3.2, ("Welcome back to the channel.",)),
    Cue(2, 3.4, 6.0, ("Today we are going to finish", "the last level of the game,")),
    Cue(
        3,
        6.1,
        8.5,
        (
            "and I promise that nobody",
            "will fall off the bridge",
        ),
    ),
    Cue(4, 8.6, 9.8, ("this time.",)),
    Cue(5, 12.0, 15.0, ("Watch out for the enemies", "on the left! They are fast.")),
]
DEVICES = [Device.CPU, pytest.param(Device.CUDA, marks=pytest.mark.gpu)]


@pytest.fixture(scope="module", autouse=True)
def hy_mt_small() -> None:
    ensure_downloaded(HY_MT_SOURCES[QUALITY])


class Engine:
    """Motor real que lembra os programas abertos, para conferir que foram encerrados."""

    def __init__(self) -> None:
        self.servers: list[ServerLike] = []
        self.translator = HyMtTranslator(self._start)

    def _start(
        self, quality: TranslationQuality, device: Device, cancel: CancelToken
    ) -> ServerLike:
        self.servers.append(start_server(quality, device, cancel))
        return self.servers[-1]

    def translate(
        self, target: str, device: Device, glossary: tuple[GlossaryTerm, ...] = ()
    ) -> TranslatedSubtitles:
        return run_translation(
            self.translator,
            SUBTITLE,
            "en",
            target,
            QUALITY,
            device,
            RULES,
            lambda fraction: None,
            CancelToken(),
            glossary,
        )


def free_vram_gb() -> float:
    """Memória livre da GPU agora (detect_hardware guarda o resultado)."""
    clear_hardware_cache()
    return detect_hardware().gpus[0].free_vram_gb


@pytest.fixture
def engine() -> Iterator[Engine]:
    engine = Engine()
    yield engine
    engine.translator.release()


def assert_good_translation(result: TranslatedSubtitles, target: str) -> None:
    cues = result.cues
    assert result.untranslated == 0
    assert guess_language(" ".join(cue.text for cue in cues)) == target
    rules = rules_for_language(RULES, target)
    for cue in cues:
        assert len(cue.lines) <= rules.max_lines
        assert all(text_width(line, rules) <= rules.max_chars_per_line for line in cue.lines)
    # Os blocos originais mantêm os tempos; os divididos repartem o tempo do original.
    for original in SUBTITLE:
        pieces = [c for c in cues if original.start <= c.start and c.end <= original.end]
        assert pieces[0].start == original.start
        assert pieces[-1].end == original.end
        assert all(a.end <= b.start for a, b in zip(pieces, pieces[1:], strict=False))
    assert [cue.index for cue in cues] == list(range(1, len(cues) + 1))


@pytest.mark.parametrize("device", DEVICES)
def test_translates_the_subtitle(engine: Engine, device: Device) -> None:
    for target in ("pt", "ja", "ko"):
        assert_good_translation(engine.translate(target, device), target)
    assert engine.translator.last_device is device
    assert engine.translator.last_fallback_reason is None
    assert len(engine.servers) == 1  # o modelo foi carregado uma vez só


def test_glossary(engine: Engine) -> None:
    terms = (
        GlossaryTerm("channel", "cantinho"),
        GlossaryTerm("bridge", "passarela"),
        GlossaryTerm("enemies", "invasores"),
    )
    result = engine.translate("pt", Device.CPU, terms)
    text = " ".join(" ".join(cue.lines) for cue in result.cues).lower()
    assert [term.target for term in terms if term.target not in text] == []


def test_release_closes_the_program(engine: Engine) -> None:
    engine.translate("pt", Device.CPU)
    [server] = engine.servers
    engine.translator.release()
    with pytest.raises(TranslationError):
        server.complete("Translate: Hi.")


@pytest.mark.gpu
def test_release_returns_the_gpu_memory(engine: Engine) -> None:
    engine.translate("pt", Device.CUDA)
    loaded = free_vram_gb()
    engine.translator.release()
    assert free_vram_gb() > loaded + 1
