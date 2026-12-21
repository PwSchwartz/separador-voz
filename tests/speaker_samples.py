"""Transcrições montadas com quem diz cada palavra, para os testes do painel de falantes."""

from dataclasses import replace

from separador.models import Segment, Transcript, Word

WORD_SECONDS = 0.4
PAUSE_SECONDS = 1.5


def spoken(*lines: tuple[int, str], language: str = "en", start: float = 1.0) -> Transcript:
    """Uma fala (pessoa, texto) por segmento: WORD_SECONDS por palavra e uma pausa entre elas."""
    segments: list[Segment] = []
    time = start
    for speaker, text in lines:
        words: list[Word] = []
        for piece in text.split():
            words.append(Word(piece, time, time + WORD_SECONDS, 0.9, speaker))
            time += WORD_SECONDS
        segments.append(Segment(text, words[0].start, words[-1].end, tuple(words)))
        time += PAUSE_SECONDS
    return Transcript(language, tuple(segments))


def quick_exchange(*lines: tuple[int, str], language: str = "en") -> Transcript:
    """Falas curtas e seguidas, sem pausa: viram um bloco de diálogo."""
    words: list[Word] = []
    segments: list[Segment] = []
    time = 1.0
    for speaker, text in lines:
        first = len(words)
        for piece in text.split():
            words.append(Word(piece, time, time + 0.2, 0.9, speaker))
            time += 0.2
        part = tuple(words[first:])
        segments.append(Segment(text, part[0].start, part[-1].end, part))
    return Transcript(language, tuple(segments))


def anonymous(transcript: Transcript) -> Transcript:
    """A mesma transcrição sem saber quem fala (sem a separação por pessoa)."""
    segments = tuple(
        replace(segment, words=tuple(replace(word, speaker=None) for word in segment.words))
        for segment in transcript.segments
    )
    return replace(transcript, segments=segments)
