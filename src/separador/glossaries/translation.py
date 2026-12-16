"""Termos do glossário no formato do tradutor."""

from separador.models import Glossary, GlossaryTerm


def translator_terms(glossary: Glossary | None, variants: bool = False) -> tuple[GlossaryTerm, ...]:
    """Cada termo com a tradução definida, ou com ele mesmo, para ser mantido.

    `variants` inclui as variações, para uma legenda que não passou pela correção dos nomes.
    """
    if glossary is None:
        return ()
    terms: dict[str, GlossaryTerm] = {}
    for entry in glossary.entries:
        target = entry.translation or entry.term
        for source in (entry.term, *(entry.variants if variants else ())):
            terms.setdefault(source, GlossaryTerm(source, target))
    return tuple(terms.values())
