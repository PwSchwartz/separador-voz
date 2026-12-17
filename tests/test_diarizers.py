"""Motor das falas por pessoa, com modelos falsos (sem IA nem downloads)."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from separador import config
from separador.cancellation import CancelToken
from separador.engines.diarizers.campplus import CampPlusModel
from separador.engines.diarizers.engine import (
    FAILED_MESSAGE,
    NemotronDiarizer,
    load_activity_model,
    load_voice_model,
    turn_audio,
)
from separador.engines.diarizers.features import (
    FloatArray,
    campplus_features,
    frame_count,
    nemotron_features,
)
from separador.engines.diarizers.grouping import (
    Turn,
    average_linkage,
    group_turns,
    numbered_by_order,
    split_turns,
    word_labels,
)
from separador.engines.diarizers.nemotron import NemotronModel
from separador.engines.diarizers.speaker_cache import SpeakerCache, best_steps
from separador.errors import DiarizationError, ModelDownloadError, ProcessingCancelled
from separador.models import FractionCallback, Segment, Transcript, Word
from separador.steps.diarize import run_diarization
from tests.fakes import FakeDiarizer
from tests.hub_cache import use_temporary_models_dir

RATE = config.DIARIZATION_SAMPLE_RATE
PEOPLE = config.NEMOTRON_SPEAKERS
VOICE = Path("voz.wav")


def tone(hertz: float, seconds: float) -> FloatArray:
    result: FloatArray = np.sin(2 * np.pi * hertz * np.arange(int(seconds * RATE)) / RATE).astype(
        np.float32
    )
    return result


def transcript_of(*sentences: str, seconds: float = 0.5) -> Transcript:
    """Um segmento por frase; cada palavra dura `seconds`, sem pausas."""
    segments: list[Segment] = []
    time = 0.0
    for sentence in sentences:
        words = []
        for token in sentence.split():
            words.append(Word(token, time, time + seconds, 0.9))
            time += seconds
        segments.append(Segment(sentence, words[0].start, words[-1].end, tuple(words)))
    return Transcript("pt", tuple(segments))


# --- Espectrogramas -------------------------------------------------------------------------


def test_nemotron_features_do_not_depend_on_how_they_are_split() -> None:
    audio = tone(440, 1.0) * 0.1
    total = frame_count(len(audio))
    whole = nemotron_features(audio, 0, total)
    assert whole.shape == (100, 128)
    parts = [nemotron_features(audio, start, min(start + 30, total)) for start in (0, 30, 60, 90)]
    np.testing.assert_allclose(np.vstack(parts), whole, atol=1e-4)


def test_louder_bands_follow_the_pitch() -> None:
    low, high = (nemotron_features(tone(hertz, 0.5), 0, 50) for hertz in (300, 3000))
    assert low[25].argmax() < high[25].argmax()
    low, high = (campplus_features(tone(hertz, 0.5)) for hertz in (300, 3000))
    assert low.shape == (50, 80)
    np.testing.assert_allclose(low.mean(axis=0), 0, atol=1e-4)


def test_silence_has_finite_features() -> None:
    silence = np.zeros(RATE, np.float32)
    assert np.isfinite(nemotron_features(silence, 0, 100)).all()
    assert np.isfinite(campplus_features(silence)).all()


# --- Memória do Nemotron ----------------------------------------------------------------------


def steps_of(*speakers: int | None) -> FloatArray:
    """Um passo por item, em que só essa pessoa (ou ninguém) fala."""
    probabilities = np.full((len(speakers), PEOPLE), 0.01, np.float32)
    for step, speaker in enumerate(speakers):
        if speaker is not None:
            probabilities[step, speaker] = 0.99
    return probabilities


def embeddings_of(values: Sequence[int]) -> FloatArray:
    return np.repeat(np.array(values, np.float32)[:, None], config.NEMOTRON_EMBEDDING_SIZE, axis=1)


def test_cache_keeps_everything_until_it_is_full() -> None:
    cache = SpeakerCache()
    silence = embeddings_of([-1])[0]
    count = config.NEMOTRON_RECENT_STEPS + 10
    cache.update(embeddings_of(range(count)), steps_of(*[0] * count), silence)
    assert cache.embeddings[:, 0].tolist() == list(range(count))


def test_full_cache_keeps_samples_of_every_voice() -> None:
    cache = SpeakerCache()
    silence = embeddings_of([-1])[0]
    size = config.NEMOTRON_CHUNK_STEPS
    for chunk in range(6):
        # A pessoa 1 só fala no começo; depois, só a 0.
        speakers = [1 if chunk == 0 and step < 60 else 0 for step in range(size)]
        known = len(cache.embeddings)
        probabilities = np.vstack([steps_of(*[0] * known), steps_of(*speakers)])
        first = chunk * size
        cache.update(embeddings_of(range(first, first + size)), probabilities, silence)
    kept = cache.embeddings[:, 0]
    assert len(kept) == config.NEMOTRON_CACHE_STEPS + config.NEMOTRON_RECENT_STEPS
    recent = kept[-config.NEMOTRON_RECENT_STEPS :]
    assert recent.tolist() == list(range(6 * size - config.NEMOTRON_RECENT_STEPS, 6 * size))
    assert ((kept >= 0) & (kept < 60)).sum() >= 10  # a voz 1 continua lembrada
    assert (kept == -1).any()  # e há silêncio separando as amostras


def test_best_steps_prefer_one_clear_voice_at_a_time() -> None:
    count = 400
    probabilities = steps_of(*[step % 2 for step in range(count)])
    probabilities[:100] = 0.9  # todos falando juntos: não serve de amostra de ninguém
    chosen = best_steps(probabilities)
    assert len(chosen) == config.NEMOTRON_CACHE_STEPS
    real = chosen[chosen < count]
    assert (real >= 100).all()
    assert {step % 2 for step in real.tolist()} == {0, 1}


# --- Modelos, com sessões falsas --------------------------------------------------------------


class FakeNemotronSession:
    """Responde que a pessoa 2 fala sempre; guarda o tamanho da memória em cada chamada."""

    def __init__(self) -> None:
        self.cached: list[int] = []

    def run(
        self, output_names: Sequence[str], input_feed: Mapping[str, npt.NDArray[Any]]
    ) -> Sequence[npt.NDArray[Any]]:
        known = input_feed["cached_embeds"].shape[1]
        steps = input_feed["attention_mask"].shape[1]
        frames = input_feed["input_features"].shape[1]
        assert steps == known + -(-frames // config.NEMOTRON_FRAMES_PER_STEP)
        self.cached.append(known)
        logits = np.full((1, steps * config.NEMOTRON_FRAMES_PER_STEP, PEOPLE), -9.0, np.float32)
        logits[:, :, 2] = 9.0
        size = config.NEMOTRON_EMBEDDING_SIZE
        return (
            logits,
            np.zeros((1, steps, size), np.float32),
            np.zeros(size, np.float32),
        )


def test_nemotron_covers_every_frame_and_reports_progress() -> None:
    session = FakeNemotronSession()
    progress: list[float] = []
    audio = np.zeros(int(70.055 * RATE), np.float32)
    found = NemotronModel(session).probabilities(audio, progress.append, CancelToken())
    assert found.shape == (7005, PEOPLE)
    assert (found.argmax(axis=1) == 2).all()
    assert len(session.cached) == 3  # trechos de 27 s
    assert session.cached[0] == 0
    assert session.cached[-1] > 0
    assert progress == sorted(progress)
    assert progress[-1] == 1.0


def test_nemotron_stops_between_chunks() -> None:
    cancel = CancelToken()
    session = FakeNemotronSession()
    with pytest.raises(ProcessingCancelled):
        NemotronModel(session).probabilities(
            np.zeros(70 * RATE, np.float32), lambda fraction: cancel.cancel(), cancel
        )
    assert len(session.cached) == 1


class FakeVoiceSession:
    """Devolve sempre o mesmo vetor; guarda quantos quadros recebeu."""

    def __init__(self) -> None:
        self.frames: list[int] = []

    def run(
        self, output_names: Sequence[str], input_feed: Mapping[str, npt.NDArray[Any]]
    ) -> Sequence[npt.NDArray[Any]]:
        self.frames.append(input_feed["x"].shape[1])
        return (np.array([[3.0, 4.0]], np.float32),)


def test_voiceprint_has_unit_size_and_short_speech_is_repeated() -> None:
    session = FakeVoiceSession()
    model = CampPlusModel(session)
    np.testing.assert_allclose(model.voiceprint(tone(200, 2.0)), [0.6, 0.8])
    model.voiceprint(tone(200, 0.12))
    model.voiceprint(np.zeros(1, np.float32))
    assert session.frames[0] == 200
    assert min(session.frames[1:]) >= 50


# --- Trechos e grupos -------------------------------------------------------------------------


def test_word_labels_use_the_whole_word() -> None:
    probabilities = np.zeros((100, PEOPLE), np.float32)
    probabilities[:50, 1] = 0.9
    probabilities[50:, 4] = 0.9
    words = [
        Word("a", 0.0, 0.4, 1),
        Word("b", 0.45, 0.9, 1),
        Word("c", 0.9, 0.9, 1),  # duração zero
        Word("d", 5.0, 5.5, 1),  # depois do fim do áudio
    ]
    assert word_labels(words, probabilities) == [1, 4, 4, 0]


def test_turns_are_cut_where_the_speaker_may_change() -> None:
    words = (
        Word("Oi.", 0.0, 0.5, 1),
        Word("Tudo", 0.5, 1.0, 1),
        Word("bem", 1.0 + config.DIARIZATION_PAUSE_SECONDS, 1.8, 1),
        Word("com", 1.8, 2.0, 1),
        Word("você", 2.0, 2.5, 1),
    )
    other = (Word("aí", 2.5, 3.0, 1),)
    transcript = Transcript("pt", (Segment("", 0, 2.5, words), Segment("", 2.5, 3, other)))
    turns = split_turns(transcript, [0, 0, 0, 0, 3, 3])
    assert [turn.words for turn in turns] == [(0,), (1,), (2, 3), (4,), (5,)]
    assert [turn.label for turn in turns] == [0, 0, 0, 3, 3]
    assert (turns[2].start, turns[2].end) == (1.3, 2.0)


def turn(index: int, duration: float, label: int = 0) -> Turn:
    return Turn((index,), 10.0 * index, 10.0 * index + duration, label)


def voices_at(*degrees: float) -> FloatArray:
    angles = np.radians(degrees)
    return np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)


def test_similar_voices_are_the_same_person() -> None:
    turns = [turn(0, 2), turn(1, 2), turn(2, 2), turn(3, 2)]
    groups = group_turns(turns, voices_at(0, 90, 10, 80))
    assert groups[0] == groups[2] != groups[1] == groups[3]


def test_nemotron_opinion_separates_borderline_voices() -> None:
    """A distância entre as vozes (1 - cos 50° = 0,36) é pequena; a 67° (0,61), duvidosa."""
    turns = [turn(0, 2, 0), turn(1, 2, 1)]
    assert len(set(group_turns(turns, voices_at(0, 50)))) == 1
    assert len(set(group_turns(turns, voices_at(0, 67)))) == 2
    same_label = [turn(0, 2, 0), turn(1, 2, 0)]
    assert len(set(group_turns(same_label, voices_at(0, 67)))) == 1


def test_short_turns_go_to_the_closest_person() -> None:
    turns = [turn(0, 3), turn(1, 3), turn(2, 0.3), turn(3, 0.3)]
    groups = group_turns(turns, voices_at(0, 90, 70, 20))
    assert groups[2] == groups[1]
    assert groups[3] == groups[0]


def test_person_with_almost_no_speech_is_not_created() -> None:
    turns = [turn(0, 3), turn(1, 3), turn(2, config.DIARIZATION_MIN_SPEAKER_SECONDS - 0.2)]
    groups = group_turns(turns, voices_at(0, 180, 100))
    assert groups[2] == groups[1]


def test_too_little_speech_keeps_the_nemotron_opinion() -> None:
    turns = [turn(0, 0.4, 3), turn(1, 2, 5), turn(2, 0.4, 3)]
    assert group_turns(turns, voices_at(0, 1, 2)) == [3, 5, 3]


def closest_pair_grouping(distances: npt.NDArray[np.float64], limit: float) -> list[set[int]]:
    """A definição do agrupamento, sem atalhos: junta sempre o par de menor distância média."""
    groups = [{index} for index in range(len(distances))]
    while len(groups) > 1:
        pairs = [
            (float(distances[np.ix_(sorted(a), sorted(b))].mean()), i, j)
            for i, a in enumerate(groups)
            for j, b in enumerate(groups[:i])
        ]
        distance, i, j = min(pairs)
        if distance > limit:
            break
        groups[j] |= groups.pop(i)
    return groups


@pytest.mark.parametrize("seed", range(25))
def test_average_linkage_is_the_same_as_the_definition(seed: int) -> None:
    generator = np.random.default_rng(seed)
    count = int(generator.integers(1, 30))
    points = generator.normal(size=(count, 4))
    distances = np.linalg.norm(points[:, None] - points[None], axis=2)
    limit = float(generator.uniform(0.5, 4))
    groups = average_linkage(distances, limit)
    found = [set(np.flatnonzero(groups == group).tolist()) for group in np.unique(groups)]
    assert sorted(map(sorted, found)) == sorted(
        map(sorted, closest_pair_grouping(distances, limit))
    )


def test_average_linkage_with_identical_voices_ends() -> None:
    assert len(np.unique(average_linkage(np.zeros((50, 50)), 0.5))) == 1


def test_people_are_numbered_by_order_of_appearance() -> None:
    assert numbered_by_order([7, 7, 2, 7, 5]) == (1, 1, 2, 1, 3)
    assert numbered_by_order([]) == ()


# --- Motor --------------------------------------------------------------------------------------


class FakeActivity:
    """A pessoa 0 fala até `change` segundos, e a 1, depois."""

    def __init__(self, change: float) -> None:
        self.change = change

    def probabilities(
        self, audio: FloatArray, on_progress: FractionCallback, cancel: CancelToken
    ) -> FloatArray:
        cancel.raise_if_cancelled()
        on_progress(0.5)
        on_progress(1.0)
        found = np.zeros((frame_count(len(audio)), PEOPLE), np.float32)
        found[: int(self.change * 100), 0] = 0.9
        found[int(self.change * 100) :, 1] = 0.9
        return found


class FakeVoice:
    """Reconhece a voz pelo sinal do som."""

    def voiceprint(self, audio: FloatArray) -> FloatArray:
        return np.array([1, 0] if audio.mean() > 0 else [0, 1], np.float32)


def two_voices(path: Path) -> FloatArray:
    """Dois segundos de uma voz, dois de outra e mais dois da primeira."""
    second = np.ones(2 * RATE, np.float32)
    result: FloatArray = np.concatenate([second, -second, second])
    return result


def fake_engine(change: float = 2.0) -> NemotronDiarizer:
    return NemotronDiarizer(lambda: FakeActivity(change), FakeVoice, two_voices)


def test_engine_recognizes_the_voice_that_comes_back() -> None:
    transcript = transcript_of("um dois três quatro.", "cinco seis sete oito.", "nove dez fim fim.")
    progress: list[float] = []
    speakers = fake_engine().identify(VOICE, transcript, progress.append, CancelToken())
    # O Nemotron falso acha que a terceira fala é da segunda pessoa; a voz diz que não.
    assert speakers == (1,) * 4 + (2,) * 4 + (1,) * 4
    assert progress == sorted(progress)
    assert progress[-1] == pytest.approx(1.0)


def test_engine_without_words_opens_nothing() -> None:
    def must_not_load() -> FakeActivity:
        raise AssertionError("modelo carregado sem necessidade")

    engine = NemotronDiarizer(must_not_load, FakeVoice, two_voices)
    empty = Transcript("pt", ())
    assert engine.identify(VOICE, empty, lambda fraction: None, CancelToken()) == ()


def test_engine_cancelled_during_the_voices() -> None:
    cancel = CancelToken()

    def on_progress(fraction: float) -> None:
        if fraction > 0.75:
            cancel.cancel()

    with pytest.raises(ProcessingCancelled):
        fake_engine().identify(
            VOICE, transcript_of("um dois três.", "quatro cinco.", "seis."), on_progress, cancel
        )


def test_engine_failure_has_a_message_in_portuguese() -> None:
    def broken(path: Path) -> FloatArray:
        raise RuntimeError("bad allocation")

    engine = NemotronDiarizer(lambda: FakeActivity(1), FakeVoice, broken)
    with pytest.raises(DiarizationError) as info:
        engine.identify(VOICE, transcript_of("oi"), lambda fraction: None, CancelToken())
    assert info.value.user_message == FAILED_MESSAGE
    assert "bad allocation" in (info.value.detail or "")


def test_models_are_kept_until_released() -> None:
    loads: list[str] = []

    def load() -> FakeActivity:
        loads.append("nemotron")
        return FakeActivity(2.0)

    engine = NemotronDiarizer(load, FakeVoice, two_voices)
    for _ in range(2):
        engine.identify(VOICE, transcript_of("oi"), lambda fraction: None, CancelToken())
    assert len(loads) == 1
    engine.release()
    engine.identify(VOICE, transcript_of("oi"), lambda fraction: None, CancelToken())
    assert len(loads) == 2


def test_missing_models_ask_for_the_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Os motores abrem a pasta da revisão fixada e nunca baixam."""
    use_temporary_models_dir(monkeypatch, tmp_path)
    for load in (load_activity_model, load_voice_model):
        with pytest.raises(ModelDownloadError):
            load()


def test_turn_audio_stays_inside_the_recording() -> None:
    audio = np.arange(RATE, dtype=np.float32)
    assert turn_audio(audio, Turn((0,), 0.0, 0.5, 0))[0] == 0
    assert turn_audio(audio, Turn((0,), 0.5, 0.9, 0))[0] == pytest.approx(0.45 * RATE, abs=1)
    assert len(turn_audio(audio, Turn((0,), 5.0, 6.0, 0))) == 1


# --- Etapa --------------------------------------------------------------------------------------


def test_step_marks_the_words() -> None:
    engine = FakeDiarizer(1, 1, 2)
    transcript = transcript_of("Vamos lá.", "Já vou!")
    result = run_diarization(engine, VOICE, transcript, lambda fraction: None, CancelToken())
    assert [word.speaker for word in result.words] == [1, 1, 2, 2]
    assert engine.requests == [(VOICE, transcript)]
