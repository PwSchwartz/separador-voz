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

## Licença

Distribuído sob a [GNU General Public License versão 3 ou posterior](LICENSE)
(GPL-3.0-or-later). O app empacotado inclui o PyAV, usado pelo faster-whisper, cujas
bibliotecas trazem o libx264 e o libx265 (GPL); por isso o conjunto segue a GPL. As
licenças dos componentes de terceiros e o motivo em detalhe estão em
[packaging/LICENCAS-TERCEIROS.txt](packaging/LICENCAS-TERCEIROS.txt).

## Testes e verificações

```
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src
```
