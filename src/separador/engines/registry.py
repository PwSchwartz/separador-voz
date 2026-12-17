"""Registro de motores: permite trocar a implementação sem mexer no pipeline."""

from collections.abc import Callable
from typing import Generic, TypeVar

from separador.engines.base import Diarizer, Separator, Transcriber, Translator
from separador.errors import SeparadorError

T = TypeVar("T")


class EngineRegistry(Generic[T]):
    """Associa nomes a fábricas de motores de um mesmo tipo."""

    def __init__(self, kind: str) -> None:
        self._kind = kind
        self._factories: dict[str, Callable[[], T]] = {}

    def register(self, name: str, factory: Callable[[], T]) -> None:
        """Registra uma fábrica; lança SeparadorError se o nome já existir."""
        if name in self._factories:
            raise SeparadorError(f"Já existe um motor de {self._kind} chamado '{name}'.")
        self._factories[name] = factory

    def create(self, name: str) -> T:
        """Cria o motor registrado com `name`; lança SeparadorError se não existir."""
        factory = self._factories.get(name)
        if factory is None:
            available = ", ".join(self.names()) or "nenhum"
            raise SeparadorError(
                f"Motor de {self._kind} '{name}' não encontrado. Disponíveis: {available}."
            )
        return factory()

    def names(self) -> tuple[str, ...]:
        """Nomes registrados, na ordem de registro."""
        return tuple(self._factories)


separators: EngineRegistry[Separator] = EngineRegistry("separação")
transcribers: EngineRegistry[Transcriber] = EngineRegistry("transcrição")
translators: EngineRegistry[Translator] = EngineRegistry("tradução")
diarizers: EngineRegistry[Diarizer] = EngineRegistry("falas por pessoa")
