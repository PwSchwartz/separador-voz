"""Textos de tamanho e de tempo, iguais no pipeline, na CLI e na interface gráfica."""

BYTES_PER_MB = 1_000_000
MB_PER_GB = 1000


def format_bytes(size: int) -> str:
    """Tamanho em português: "84 MB", "1,5 GB" (1 GB = 1000 MB)."""
    megabytes = round(size / BYTES_PER_MB)
    if megabytes < MB_PER_GB:
        return f"{megabytes} MB"
    return f"{size / BYTES_PER_MB / MB_PER_GB:.1f} GB".replace(".", ",")


def format_corrections(count: int) -> str:
    """Quantos nomes o glossário corrigiu: "3 nomes corrigidos pelo glossário"."""
    if count == 0:
        return "nenhum nome corrigido pelo glossário"
    return f"{count} {'nome corrigido' if count == 1 else 'nomes corrigidos'} pelo glossário"


def format_duration(seconds: float) -> str:
    """Tempo legível: "7,3 s" ou "2 min 05 s"."""
    if seconds < 60:
        return f"{seconds:.1f} s".replace(".", ",")
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest:02d} s"
