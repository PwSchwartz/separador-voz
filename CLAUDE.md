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

## Estado do projeto
Atualize esta seção ao publicar uma versão ou tomar uma decisão que valha para os próximos passos.

**Versão atual:** 3.4.0 (passo 3.4: aviso de versão nova). **Próximo passo:** a definir.

### Publicar uma versão
1. Mudar a versão em `config.py` (`APP_VERSION`) e no `pyproject.toml`; rodar `uv lock`.
2. Rodar `packaging\build.ps1` completo (cerca de 16 min): gera o app e o instalador e testa os dois.
3. Commit, tag anotada `vX.Y.Z` e push da `main` e da tag. O `release.yml` confere a tag, refaz o build e publica a Release no GitHub (cerca de 25 min).
4. Conferir a Release: o `.exe`, todos os `.bin` e o `SHA256SUMS.txt`. O instalador é dividido porque o GitHub limita cada arquivo a 2 GB; as partes precisam ficar na mesma pasta.

### Decisões tomadas
- **Licença:** GPL-3.0-or-later, porque o PyAV traz o x264 e o x265 (GPL). Dependência nova entra em `packaging/LICENCAS-TERCEIROS.txt`.
- **Commits:** repositório público; usar só o e-mail noreply do GitHub (já no `user.email` local).
- **Tradução:** só o Hy-MT3 (Apache-2.0), via llama.cpp, sempre direta, sem passar pelo inglês. 1.8B Q4 é o padrão; 7B Q4 é a "tradução natural" opcional, só com GPU de 7 GB ou mais (`TRANSLATION_MIN_VRAM_GB`; mediu-se 6,3 GB em uso).
  - O llama.cpp é o `llama-server` oficial (Vulkan, também roda na CPU), fixado em `packaging/llama_cpp.py`. Roda escondido, só em 127.0.0.1 e com chave aleatória; liberar ou cancelar é encerrar o processo. No código-fonte, baixar com `uv run python packaging/llama_cpp.py`. Ao trocar a versão, refazer `packaging/licencas/llama.cpp-LICENSES.txt`.
  - Os tempos dos blocos originais não mudam: a tradução se redistribui neles, e um bloco que não cabe é dividido dentro do próprio tempo.
  - Se só a tradução falhar, os outros arquivos são gravados e a falha vira um aviso.
  - Sem NLLB: a licença CC-BY-NC não combina com um app GPL que outros podem redistribuir.
  - Sem OPUS-MT: qualidade menor, e seria preciso converter e hospedar um modelo por par de idiomas.
- **Glossário:** um JSON por jogo em `app_data_dir()/glossarios/` (`glossaries/store.py`). Quem lê o disco é a interface; o `JobConfig` leva o `Glossary` pronto.
  - Com nomes no pedido, o Whisper acerta a grafia deles, mas às vezes pula várias frases. Por isso o motor transcreve duas vezes e da segunda só aproveita os nomes (`engines/transcribers/name_merge.py`); um nome nunca é acrescentado, só substitui. Não trocar por uma passada só.
  - `hotwords` dentro de uma frase acertam mais que uma lista solta; o `initial_prompt` só vale para os primeiros 30 s. Máximo de 40 termos.
  - A correção por semelhança (`glossaries/correction.py`) prefere deixar um erro a trocar uma palavra certa. Não vale em alemão (todo substantivo tem maiúscula), japonês, chinês e coreano; ali só contam as variações cadastradas.
- **Falas por pessoa:** Nemotron-3-Diarization (OpenMDW-1.1) diz quando a pessoa muda e CAM++ (Apache-2.0) compara as vozes; os dois em ONNX, só na CPU (`engines/diarizers/`, sem dependência nova além do onnxruntime). Opção desligada por padrão até ser testada em gameplay real.
  - A etapa vem depois da transcrição e da correção dos nomes, porque agrupa as palavras do Whisper; ouve o `voz.wav`. Se falhar, a legenda sai sem a separação, com um aviso.
  - Bloco novo quando muda a pessoa. Bloco com travessão só com duas frases completas, uma por linha, e se uma delas ficaria curta ou rápida demais sozinha (`dialogue_cue`, em `subtitles/builder.py`).
  - Trocas de até 2 palavras dentro de uma frase são desfeitas (`subtitles/speakers.py`), mas só se a frase tem pontuação final: sem essa condição, os comandos curtos pioraram de 83% para 66%.
  - Travessão conforme o idioma da legenda (guias da Netflix): "- " em geral, "-" em inglês, alemão e chinês; em japonês, uma pessoa por bloco.
  - Quem fala fica em `Cue.speakers` e chega em `JobResult.cues` e `translated_cues`, só na memória; o `.srt` não muda.
- **Trabalho salvo e painel de falantes:** todo processamento com legenda grava `<pasta de saída>/.separador/trabalho.json` (`saved_jobs.py`, gravação atômica, `versao` do formato; para mudar o formato, acrescentar uma conversão em `MIGRATIONS`). Só a transcrição é indispensável na leitura; opções inválidas voltam ao padrão.
  - Com a separação por pessoa, grava também `pessoa_N.wav`: até 3 falas curtas de cada uma (`speaker_clips.py`), porque a `voz.wav` pode não ter sido pedida. O som sai pelo `winsound` (o PySide6-Essentials não tem QtMultimedia); fora do Windows, ouvir fica desativado.
  - Refazer (`subtitle_rebuild.py`, nível do pipeline) monta de novo com a transcrição guardada, traduz de novo se havia tradução e grava as escolhas. Excluir tira as palavras antes da montagem, então a pessoa some também das linhas com travessão. Juntar leva todas para a de menor número.
  - Nome de quem fala como nos guias da Netflix: `[Thom] texto`, sem dois-pontos; em japonês `（トム）`; depois do travessão nos diálogos. Só quando muda a pessoa, e é posto depois da tradução (o tradutor não vê os nomes). Sem nome, o genérico do idioma (`[person 2]`, `[pessoa 2]`).
  - A CLI `refazer` usa só as escolhas da linha de comando, substituindo as guardadas, para ser previsível em scripts.
- **Correções na transcrição** (`engines/transcribers/`): depois da passada do Whisper, trechos curtos podem ser ouvidos de novo, só quando há sinal de um destes defeitos.
  - Palavra solta (`stray_words.py`): o detector de voz cola as falas, e uma palavra na emenda cai na fala anterior, às vezes minutos antes. Ela só muda de lugar com duas provas: quase não há voz onde está e é ouvida junto da frase. Não usar só a voz: assim, 17 de 47 palavras ditas mesmo isoladas mudariam de lugar (com as duas, 2).
  - Trecho sem pontuação (`punctuation.py`): cada janela de 30 s começa sem contexto e às vezes sai toda em minúsculas. O trecho é ouvido de novo com um texto já pontuado do vídeo como contexto, e dali só vêm a pontuação e as maiúsculas, nunca palavras ou tempos. Se não adiantar, pausas de 1 s viram fim de frase.
  - Não ligar `condition_on_previous_text` no áudio inteiro: o estilo ruim passa para as janelas seguintes (26 de 383 ruins, contra 32 de 378 sem ele) e algumas falas mudam ou somem.
- **Aviso de versão nova** (`updates.py`, sem dependência nova: `urllib`): só a API pública `releases/latest` do repositório, sem login, com timeout de 5 s e User-Agent com nome e versão. Só avisa, nunca baixa. Qualquer falha vira "não foi possível verificar", só no log.
  - A GUI verifica ao abrir, no máximo a cada 24 h, se a opção estiver ligada (preferências versão 2: `check_updates`, `last_update_check`, `ignored_version`). O autoteste do build não verifica, para o build não depender da internet. A CLI só verifica com `separador atualizacoes`.
  - A faixa nunca abre diálogo sozinha. Verificar pelo menu mostra a versão nova mesmo se tiver sido ignorada. "Restaurar configurações padrão" mantém a data da verificação e a versão ignorada.
- **Modelos fixados:** revisão (commit completo), tamanho e SHA-256 de cada arquivo ficam em `config.py` (`DEMUCS_PIN`, `WHISPER_PINS`, `HY_MT_PINS`, `NEMOTRON_PIN`, `CAMPPLUS_PIN`), porque o modelo ou a licença podem mudar. Só a loja (`engines/model_store.py`) baixa, e confere; os motores abrem a pasta da revisão fixada e nunca baixam. Trocar a revisão de um modelo exige conferir a licença.
- **Japonês e chinês:** sem espaços entre palavras, máximo de 13 e 16 caracteres por linha, quebra entre expressões (BudouX) e nenhuma linha começando com pontuação de fechamento. O coreano mantém os espaços e as regras gerais, com máximo de 16 caracteres por linha. Ver `subtitles/unspaced.py`.

### Materiais de teste (fora do repositório)
- `C:\dev\teste-real\avaliacao_traducao.md`: relatório da avaliação da tradução, base do passo 3.1.
- `C:\dev\teste-real\avaliacao_diarizacao.md`: relatório da avaliação das falas por pessoa, base do passo 3.2; o gabarito e o protótipo estão em `diarizacao\`.
- `C:\dev\teste-real\legenda_oficial_en.srt` e `legenda_oficial_ptbr.srt`: legendas oficiais do Tears of Steel; a nossa está em `tears_of_steel_720p\legenda.srt`.
- `tools/`: scripts que repetem as medições (não entram no app).

### Cuidados aprendidos
- **Threads da GUI (2.1):** o `finished` de uma QThread chega antes de ela terminar, e apagá-la nessa hora derruba o programa. Criar sem pai e liberar sempre com `release_thread` (`gui/controller.py`).
- **Hardware em cache:** `detect_hardware` guarda o resultado; para medir a VRAM de novo, chamar `clear_hardware_cache` antes.
- **PATH no build:** o PyInstaller pode pegar DLLs de outros programas, como o OpenSSL do Git, e quebrar o app. O `separador.spec` recusa binários de fora do ambiente; não afrouxar essa checagem.
- **Testes e builds nunca abrem janelas nem esperam clique.** O Inno Setup abre diálogos mesmo em `/VERYSILENT`: usar o `Invoke-Smoke` do `build.ps1`, que encerra o processo se surgir uma janela. Todo método novo de `Dialogs` precisa de uma versão no `FakeDialogs` (`tests/gui_fakes.py`): sem ela, o teste abre o diálogo de verdade e trava.
- **Dados do usuário:** testes não podem tocar nas preferências nem nos modelos em `%LOCALAPPDATA%\Separador de Voz e Legendas`.
