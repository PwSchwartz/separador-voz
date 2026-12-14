"""Cancelamento cooperativo do processamento, seguro entre threads."""

import threading

from separador.errors import ProcessingCancelled


class CancelToken:
    """Sinal de cancelamento compartilhado entre a interface e as etapas.

    A interface chama `cancel()`; as etapas e os motores chamam
    `raise_if_cancelled()` periodicamente.
    """

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        """Pede o cancelamento (pode ser chamado de qualquer thread)."""
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        """Indica se o cancelamento já foi pedido."""
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        """Lança ProcessingCancelled se o cancelamento foi pedido."""
        if self.is_cancelled:
            raise ProcessingCancelled("Processamento cancelado pelo usuário.")
