"""Trabalho salvo (trabalho.json) e trechos da voz de cada pessoa."""

import json
import logging
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from separador import config, saved_jobs
from separador.errors import SavedJobError
from separador.models import (
    Device,
    Glossary,
    GlossaryEntry,
    SavedJob,
    SpeakerChoices,
    SubtitleRules,
    TranslationQuality,
)
from separador.saved_jobs import (
    load_job,
    output_folder_of,
    save_job,
    saved_job_dir,
    saved_job_path,
    speaker_clip_path,
)
from separador.speaker_clips import clip_spans, write_speaker_clips
from separador.steps.save_job import run_save_job
from tests.speaker_samples import anonymous, spoken

RATE = 16000
TRANSCRIPT = spoken(
    (1, "Look, Celia, we have to follow our passions."),
    (2, "You're a jerk, Tom."),
    (1, "Captain,"),
    language="en",
    start=0.1234567891,
)
JOB = SavedJob(
    video_name="tears_of_steel.mov",
    transcript=TRANSCRIPT,
    rules=SubtitleRules(max_chars_per_line=37, max_lines=3),
    target_language="pt",
    translation_quality=TranslationQuality.NATURAL,
    device=Device.CUDA,
    glossary=Glossary("Tears of Steel", (GlossaryEntry("Celia", ("Selia",)),)),
    choices=SpeakerChoices(merged={2: 1}, names={1: "Thom"}, show_names=True),
)


def write_raw(folder: Path, data: object) -> None:
    saved_job_dir(folder).mkdir(parents=True, exist_ok=True)
    text = data if isinstance(data, str) else json.dumps(data)
    saved_job_path(folder).write_text(text, encoding="utf-8")


def saved_dict(folder: Path) -> dict[str, object]:
    save_job(folder, JOB)
    data: dict[str, object] = json.loads(saved_job_path(folder).read_text(encoding="utf-8"))
    return data


# --- Ida e volta ---------------------------------------------------------------------------


def test_round_trip_keeps_everything(tmp_path: Path) -> None:
    path = save_job(tmp_path, JOB)
    assert path == tmp_path / ".separador" / "trabalho.json"
    assert load_job(tmp_path) == JOB
    assert [item.name for item in saved_job_dir(tmp_path).iterdir()] == ["trabalho.json"]


def test_job_without_translation_glossary_or_speakers(tmp_path: Path) -> None:
    plain = SavedJob("video.mp4", anonymous(spoken((1, "Oi."), language="pt")))
    save_job(tmp_path, plain)
    assert load_job(tmp_path) == plain
    assert load_job(tmp_path).speakers == ()


def test_saving_again_replaces_the_job(tmp_path: Path) -> None:
    save_job(tmp_path, JOB)
    save_job(tmp_path, SavedJob("outro.mp4", TRANSCRIPT))
    assert load_job(tmp_path).video_name == "outro.mp4"
    assert len(list(saved_job_dir(tmp_path).iterdir())) == 1  # nenhum temporário sobrou


def test_folder_can_be_given_in_three_ways(tmp_path: Path) -> None:
    save_job(tmp_path, JOB)
    for path in (tmp_path, saved_job_dir(tmp_path), saved_job_path(tmp_path)):
        assert output_folder_of(path) == tmp_path


def test_unwritable_folder_is_an_error(tmp_path: Path) -> None:
    blocker = tmp_path / "arquivo"
    blocker.write_text("não é uma pasta")
    with pytest.raises(SavedJobError, match="Não foi possível guardar o trabalho"):
        save_job(blocker, JOB)


# --- Leitura tolerante -----------------------------------------------------------------------


def test_missing_job_explains_what_to_do(tmp_path: Path) -> None:
    with pytest.raises(SavedJobError, match="Não há um trabalho salvo .*processe o vídeo de novo"):
        load_job(tmp_path)


@pytest.mark.parametrize(
    "content",
    ["{ não é json", "[1, 2]", "\xff\xfe", json.dumps({"versao": 1, "idioma": "en"})],
    ids=["json", "lista", "binario", "sem-segmentos"],
)
def test_damaged_job_is_an_error(tmp_path: Path, content: str) -> None:
    write_raw(tmp_path, content)
    with pytest.raises(SavedJobError, match="danificado"):
        load_job(tmp_path)


def test_damaged_word_is_an_error(tmp_path: Path) -> None:
    data = saved_dict(tmp_path)
    data["segmentos"][0]["palavras"][0][4] = "um"  # type: ignore[index]
    write_raw(tmp_path, data)
    with pytest.raises(SavedJobError, match="danificado"):
        load_job(tmp_path)


@pytest.mark.parametrize("version", [0, None, "1", True])
def test_job_from_an_old_version(tmp_path: Path, version: object) -> None:
    write_raw(tmp_path, {**saved_dict(tmp_path), "versao": version})
    with pytest.raises(SavedJobError, match="versão antiga"):
        load_job(tmp_path)


def test_job_from_a_newer_version(tmp_path: Path) -> None:
    write_raw(tmp_path, {**saved_dict(tmp_path), "versao": config.SAVED_JOB_FORMAT_VERSION + 1})
    with pytest.raises(SavedJobError, match="versão mais nova"):
        load_job(tmp_path)


def test_older_format_is_converted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Quando o formato mudar, a conversão de cada versão leva à seguinte."""
    old = {**saved_dict(tmp_path), "video": None}
    monkeypatch.setattr(config, "SAVED_JOB_FORMAT_VERSION", 2)
    monkeypatch.setitem(saved_jobs.MIGRATIONS, 1, lambda data: {**data, "video": "convertido"})
    write_raw(tmp_path, old)
    assert load_job(tmp_path).video_name == "convertido"


@pytest.mark.parametrize(
    ("key", "value", "expected"),
    [
        ("regras", {"max_lines": -1}, ("rules", SubtitleRules())),
        ("regras", {"max_lines": "2"}, ("rules", SubtitleRules())),
        ("dispositivo", "tpu", ("device", Device.AUTO)),
        ("traducao", {"idioma": "xx"}, ("target_language", None)),
        ("traducao", {"idioma": "pt", "qualidade": "?"}, ("translation_quality", "standard")),
        ("glossario", "nada", ("glossary", None)),
        ("falantes", {"juntadas": {"1": 2}}, ("choices", SpeakerChoices())),
        ("falantes", {"excluidas": ["dois"]}, ("choices", SpeakerChoices())),
        ("falantes", {"mostrar_nomes": "sim"}, ("choices", SpeakerChoices())),
        ("video", 3, ("video_name", "")),
    ],
)
def test_invalid_options_go_back_to_the_default(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    key: str,
    value: object,
    expected: tuple[str, object],
) -> None:
    write_raw(tmp_path, {**saved_dict(tmp_path), key: value})
    with caplog.at_level(logging.WARNING):
        job = load_job(tmp_path)
    assert getattr(job, expected[0]) == expected[1]
    assert job.transcript == TRANSCRIPT
    assert "Trabalho salvo" in caplog.text


def test_missing_options_use_the_defaults(tmp_path: Path) -> None:
    data = saved_dict(tmp_path)
    for key in ("regras", "traducao", "dispositivo", "glossario", "falantes", "aplicativo"):
        del data[key]
    write_raw(tmp_path, data)
    job = load_job(tmp_path)
    assert (job.rules, job.target_language, job.device) == (SubtitleRules(), None, Device.AUTO)
    assert (job.glossary, job.choices) == (None, SpeakerChoices())


# --- Trechos da voz ------------------------------------------------------------------------


def voice_file(path: Path, seconds: float = 30.0) -> Path:
    """Estéreo, com o número de segundos em cada amostra (para saber de onde veio o trecho)."""
    time = np.arange(round(seconds * RATE), dtype=np.float32) / RATE
    channels = np.stack([time / 100, time / 100], axis=1)
    sf.write(str(path), channels, RATE)
    return path


def test_longest_utterances_are_chosen_in_order_of_time() -> None:
    transcript = spoken(
        (1, "um dois"),  # 0,8 s
        (2, "outra pessoa"),
        (1, "um dois três quatro cinco"),
        (1, "um"),  # curta demais
        (1, "um dois três quatro cinco seis sete oito nove dez onze doze"),
        (1, "um dois três"),
    )
    spans = clip_spans(transcript, 1)
    assert len(spans) == config.SPEAKER_CLIPS
    assert spans == sorted(spans)
    assert all(end - start <= config.SPEAKER_CLIP_MAX_SECONDS for start, end in spans)
    starts = [segment.start for segment in transcript.segments]
    margin = config.SPEAKER_CLIP_MARGIN_SECONDS
    assert [round(span[0] + margin, 3) for span in spans] == [
        round(starts[index], 3) for index in (2, 4, 5)
    ]


def test_clips_are_written_for_each_person(tmp_path: Path) -> None:
    voice = voice_file(tmp_path / "voz.wav")
    stale = speaker_clip_path(tmp_path, 9)
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"de um trabalho anterior")
    written = write_speaker_clips(voice, TRANSCRIPT, tmp_path)
    assert written == [speaker_clip_path(tmp_path, 1), speaker_clip_path(tmp_path, 2)]
    assert not stale.exists()
    samples, rate = sf.read(str(written[1]), dtype="float32")
    assert rate == RATE and samples.ndim == 1
    first = TRANSCRIPT.segments[1].start - config.SPEAKER_CLIP_MARGIN_SECONDS
    assert samples[0] * 100 == pytest.approx(first, abs=0.01)
    two = clip_spans(TRANSCRIPT, 1)
    gap = config.SPEAKER_CLIP_GAP_SECONDS
    expected = sum(end - start for start, end in two) + gap * (len(two) - 1)
    assert len(sf.read(str(written[0]))[0]) / RATE == pytest.approx(expected, abs=0.01)


def test_no_clips_without_speakers(tmp_path: Path) -> None:
    transcript = anonymous(spoken((1, "Oi.")))
    assert write_speaker_clips(tmp_path / "nao-lida.wav", transcript, tmp_path) == []


def test_save_step_writes_the_job_and_the_clips(tmp_path: Path) -> None:
    voice = voice_file(tmp_path / "voz.wav")
    assert run_save_job(tmp_path, JOB, voice) == saved_job_path(tmp_path)
    assert sorted(item.name for item in saved_job_dir(tmp_path).iterdir()) == [
        "pessoa_1.wav",
        "pessoa_2.wav",
        "trabalho.json",
    ]
