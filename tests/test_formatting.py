"""Testes dos textos de tamanho."""

import pytest

from separador.formatting import BYTES_PER_MB, format_bytes


@pytest.mark.parametrize(
    ("megabytes", "text"),
    [
        (0, "0 MB"),
        (84, "84 MB"),
        (484, "484 MB"),
        (999, "999 MB"),
        (999.7, "1,0 GB"),
        (1000, "1,0 GB"),
        (1530, "1,5 GB"),
        (3090, "3,1 GB"),
    ],
)
def test_format_bytes(megabytes: float, text: str) -> None:
    assert format_bytes(round(megabytes * BYTES_PER_MB)) == text
