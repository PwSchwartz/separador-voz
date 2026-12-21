"""Mudanças nas escolhas do painel de falantes, sem Qt: juntar, separar, incluir e dar nome.

Cada pessoa é indicada pelo número da que fica no lugar dela (o "grupo"). Juntar leva todas
para a de menor número, que mantém o nome e a marca de incluída; se ela não tinha nome, fica
o da primeira que tiver.
"""

from collections.abc import Iterable
from dataclasses import replace

from separador import config
from separador.models import SpeakerChoices


def merged(choices: SpeakerChoices, groups: Iterable[int]) -> SpeakerChoices:
    """As pessoas destes grupos (e as já juntadas a eles) viram uma só."""
    chosen = {choices.group_of(group) for group in groups}
    if len(chosen) < 2:
        return choices
    kept = min(chosen)
    joined = dict(choices.merged)
    for member, group in choices.merged.items():
        if group in chosen:
            joined[member] = kept
    joined.update({group: kept for group in chosen if group != kept})
    names = {group: name for group, name in choices.names.items() if group not in chosen}
    found = [choices.names[group] for group in sorted(chosen) if group in choices.names]
    if found:
        names[kept] = found[0]
    excluded = {group for group in choices.excluded if group not in chosen or group == kept}
    return replace(choices, merged=joined, excluded=frozenset(excluded), names=names)


def split(choices: SpeakerChoices, group: int) -> SpeakerChoices:
    """Desfaz a junção: cada pessoa do grupo volta a ser ela mesma, incluída e sem nome."""
    kept = choices.group_of(group)
    joined = {member: target for member, target in choices.merged.items() if target != kept}
    return replace(choices, merged=joined)


def with_included(choices: SpeakerChoices, group: int, included: bool) -> SpeakerChoices:
    """A pessoa (com as juntadas a ela) entra ou sai da legenda."""
    kept = choices.group_of(group)
    excluded = set(choices.excluded) - {kept}
    if not included:
        excluded.add(kept)
    return replace(choices, excluded=frozenset(excluded))


def with_name(choices: SpeakerChoices, group: int, name: str) -> SpeakerChoices:
    """Dá um nome à pessoa; vazio apaga o nome."""
    kept = choices.group_of(group)
    names = {key: value for key, value in choices.names.items() if key != kept}
    clean = " ".join(name.split())[: config.SPEAKER_NAME_MAX_CHARS].strip()
    if clean:
        names[kept] = clean
    return replace(choices, names=names)
