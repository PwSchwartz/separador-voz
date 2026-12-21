"""Trechos curtos da voz de cada pessoa, para o usuário reconhecer quem é no painel.

São gravados ao fim do processamento, junto com o trabalho salvo, porque a voz.wav pode não
ter sido pedida. Cada pessoa tem um arquivo com até SPEAKER_CLIPS falas, das mais longas,
separadas por um silêncio curto.
"""

import contextlib
import logging
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import soundfile as sf

from separador import config
from separador.models import Transcript
from separador.saved_jobs import saved_job_dir, speaker_clip_path
from separador.subtitles.speaker_choices import utterances

logger = logging.getLogger(__name__)

Span = tuple[float, float]
Samples = npt.NDArray[np.float32]


def clip_spans(transcript: Transcript, speaker: int) -> list[Span]:
    """Os trechos (início, fim) a tocar: as falas mais longas, em ordem de tempo."""
    margin = config.SPEAKER_CLIP_MARGIN_SECONDS
    spans = [
        (begin, min(end + margin, begin + config.SPEAKER_CLIP_MAX_SECONDS))
        for found, start, end in utterances(transcript)
        if found == speaker and end - start >= config.SPEAKER_CLIP_MIN_SECONDS
        for begin in [max(0.0, start - margin)]
    ]
    longest = sorted(spans, key=lambda span: span[0] - span[1])[: config.SPEAKER_CLIPS]
    return sorted(longest)


def write_speaker_clips(voice: Path, transcript: Transcript, output_folder: Path) -> list[Path]:
    """Grava os trechos de cada pessoa na pasta do trabalho salvo; apaga os de antes."""
    for old in saved_job_dir(output_folder).glob(config.SPEAKER_CLIP_FILENAME.format("*")):
        with contextlib.suppress(OSError):
            old.unlink()
    speakers = sorted({word.speaker for word in transcript.words if word.speaker is not None})
    if not speakers:
        return []
    written: list[Path] = []
    with sf.SoundFile(str(voice)) as audio:
        for speaker in speakers:
            spans = clip_spans(transcript, speaker)
            if spans:
                path = speaker_clip_path(output_folder, speaker)
                _write(path, _joined(audio, spans), audio.samplerate)
                written.append(path)
    logger.info("Trechos de voz gravados para %d pessoa(s).", len(written))
    return written


def _joined(audio: sf.SoundFile, spans: Sequence[Span]) -> Samples:
    """Os trechos em mono, com um silêncio entre eles."""
    rate = audio.samplerate
    gap = np.zeros(round(config.SPEAKER_CLIP_GAP_SECONDS * rate), np.float32)
    pieces: list[Samples] = []
    for start, end in spans:
        audio.seek(min(round(start * rate), audio.frames))
        frames = audio.read(max(0, round((end - start) * rate)), dtype="float32", always_2d=True)
        pieces += [frames.mean(axis=1).astype(np.float32), gap]
    return np.concatenate(pieces[:-1])


def _write(path: Path, samples: Samples, rate: int) -> None:
    """Grava num temporário e só então substitui o arquivo."""
    temp = path.with_name(f".{path.name}.tmp")
    try:
        sf.write(str(temp), samples, rate, subtype="PCM_16", format="WAV")
        os.replace(temp, path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
