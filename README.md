# Separador de Voz e Legendas

Programa para Windows que recebe uma gravação de gameplay e gera:

- `voz.wav` — só a fala dos personagens (separada com Demucs);
- `fundo.wav` — música e efeitos, sem a fala;
- `legenda.srt` — transcrição (Whisper/faster-whisper) com regras de legibilidade.

Os arquivos são pensados para edição no Sony Vegas.

Roteiro: v1 linha de comando · v2 interface gráfica e instalador · v3 tradução, diarização e
revisão por LLM.

## Instalação

Requer [uv](https://docs.astral.sh/uv/). O Python 3.11 é baixado automaticamente.

```
uv sync
```

## Testes e verificações

```
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src
```
