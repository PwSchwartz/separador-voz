# Separador de Voz e Legendas — regras do projeto

## Arquitetura (respeitar sempre)
- Camadas: interface (cli.py, gui/) → pipeline.py → steps/ → engines/. Nenhuma camada de baixo importa uma de cima. O núcleo nunca depende da interface.
- Motores de IA ficam em engines/ e implementam interfaces (typing.Protocol) definidas em engines/base.py. Novo modelo ou nova função de IA = novo motor ou nova etapa, sem alterar as outras.
- As etapas trocam dados por dataclasses tipadas de models.py; nunca dicionários soltos.
- Configurações e constantes (incluindo APP_NAME) só em config.py.
- Erros do projeto herdam de SeparadorError (errors.py), com mensagens em português para o usuário.
- Use logging (módulo logging), nunca print, fora da CLI.
- Preferências do usuário (preferences.py, gravadas em preferencias.json) são só da interface gráfica. A CLI NÃO as lê nem grava: depende apenas das opções da linha de comando, para ter comportamento previsível em scripts.

## Padrões de código
- Python 3.11, type hints em tudo, mypy strict sem erros.
- ruff para lint e formatação; linhas de até 100 caracteres.
- Nomes de código em inglês; textos para o usuário, docstrings e comentários em português.
- Funções pequenas e com uma responsabilidade.
- Toda regra de negócio (especialmente as regras de legenda) tem teste em tests/.
- Dependências são adicionadas com `uv add` apenas no passo em que forem usadas.

## Comandos
- Instalar: uv sync
- Testes: uv run pytest
- Cobertura: uv run pytest --cov=separador
- Lint: uv run ruff check .  |  Formatação: uv run ruff format .
- Verificar formatação (sem alterar): uv run ruff format --check .
- Tipos: uv run mypy src tests
- Adicionar dependência: uv add <pacote>  |  De desenvolvimento: uv add --dev <pacote>

## Fluxo de trabalho
- O projeto segue um roteiro numerado (0.1, 0.2, 1.1...). Faça apenas o que o passo pede.
- Ao terminar um passo, todos os comandos acima devem passar, e o commit usa o formato "<passo>: <descrição>".
- Em caso de dúvida de arquitetura, pergunte antes de implementar.
- Antes do commit, confira que nenhum teste de integração foi pulado. Se o FFmpeg ou o uv não forem encontrados no terminal, pare e avise em vez de seguir.
