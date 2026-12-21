# Separador de Voz e Legendas

[![CI](https://github.com/PwSchwartz/separador-voz/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/PwSchwartz/separador-voz/actions/workflows/ci.yml)

Programa para Windows que recebe uma gravação de gameplay e gera:

- `voz.wav` — só a fala dos personagens (separada com Demucs);
- `fundo.wav` — música e efeitos, sem a fala;
- `legenda.srt` — transcrição (Whisper/faster-whisper) com regras de legibilidade;
- `legenda.pt.srt`, `legenda.en.srt`... — a legenda traduzida (Hy-MT3), se você escolher um
  idioma.

Os arquivos são pensados para edição no Sony Vegas. Tudo roda no seu computador: nenhum
vídeo ou áudio é enviado para a internet.

![Janela do programa com um vídeo escolhido, pronta para processar](docs/captura.png)

## Requisitos

- Windows 10 ou 11, de 64 bits.
- Cerca de 4,5 GB livres para o programa, mais os modelos de IA: de 0,5 a 3 GB, conforme a
  precisão escolhida, mais 1,3 GB para traduzir (5,1 GB na tradução natural) e 0,4 GB para
  separar as falas por pessoa.
- Internet no primeiro uso, para baixar os modelos. Depois disso, o programa funciona sem ela.
  Para deixar tudo pronto antes, use **Configurações → Modelos…** na janela do programa.
- GPU NVIDIA opcional, com driver 580 ou mais novo. Sem ela, o programa usa a CPU, o que é
  bem mais lento. A tradução natural só está disponível com GPU de 8 GB ou mais.

## Instalação

1. Abra a página de [Releases](https://github.com/PwSchwartz/separador-voz/releases) e, na
   versão mais nova, baixe **todos** os arquivos do instalador: o `.exe` e os `.bin`.
2. Deixe todos na **mesma pasta**, sem mudar os nomes. O instalador vem em partes por causa
   do limite de tamanho do GitHub e não funciona se faltar alguma.
3. Abra o `.exe`. O instalador não tem assinatura digital, então o Windows pode mostrar
   "O Windows protegeu o computador" (SmartScreen). Clique em **Mais informações** e em
   **Executar assim mesmo**. Para conferir antes se o download está íntegro, compare o
   SHA-256 publicado na Release com o resultado de `Get-FileHash <arquivo>` no PowerShell.

A instalação é só para o seu usuário e não pede administrador. Para atualizar, instale a
versão nova por cima. Depois de instalar, os arquivos baixados podem ser apagados.

## Atualizações e privacidade

O programa avisa quando sai uma versão nova, mas não baixa nem instala nada sozinho. Ao abrir,
no máximo uma vez por dia, ele consulta a página de versões do repositório no GitHub. O pedido
leva só o nome e a versão do programa; nenhum outro dado é enviado. Se houver versão nova,
aparece uma faixa discreta no topo da janela, com **Ver novidades**, **Baixar** (abre a página
da versão no navegador) e **Ignorar esta versão**. Ela nunca interrompe um processamento.

Em **Configurações** há **Verificar atualizações agora** e a opção **Verificar atualizações
automaticamente**, que desliga a consulta. Sem internet, nada acontece: a falha só fica no log.
Na linha de comando, `separador atualizacoes` faz a mesma consulta; os outros comandos nunca
consultam nada.

## Glossário de nomes e termos

Nomes de personagens e lugares são o que o reconhecimento de fala mais erra, e a tradução às
vezes traduz um nome que deveria ficar igual. No cartão **Legenda**, em **Editar
glossários…**, crie um glossário para cada jogo. Cada termo tem:

- o **termo correto**, como aparece no jogo;
- as **variações erradas** que você já viu na legenda (opcional), separadas por vírgula;
- a **tradução** (opcional): sem ela, o termo fica igual na legenda traduzida.

Com um glossário escolhido, os nomes ajudam o reconhecimento da fala; depois dela, as
variações cadastradas e os nomes quase iguais ("Gerald" → "Geralt") são corrigidos; e a
tradução respeita os termos. O resumo do trabalho conta quantos nomes foram corrigidos, e o
log mostra cada um. Algumas dicas:

- A fala é transcrita duas vezes, sem e com os nomes, e da segunda só se aproveitam eles: o
  resto da legenda não muda, mas a transcrição demora cerca do dobro.
- O reconhecimento da fala usa só os 40 primeiros termos: deixe no começo os mais falados. As
  correções e a tradução usam todos.
- A correção por semelhança é cautelosa: vale para nomes com inicial maiúscula e pelo menos 5
  letras, e não existe em alemão, japonês, chinês e coreano. Se um erro escapar, cadastre a
  variação.
- Para montar a lista no Excel ou trocar com amigos, use **Importar CSV…** e **Exportar
  CSV…**. As colunas são `termo`, `variacoes` e `traducao`.

## Falas separadas por pessoa

Num diálogo rápido, a legenda pode juntar no mesmo bloco o que duas pessoas disseram. Com
**Separar falas por pessoa**, no cartão **Legenda**, o programa reconhece as vozes e:

- começa outro bloco quando muda quem fala;
- junta duas falas no mesmo bloco só quando uma delas, sozinha, ficaria curta ou rápida demais
  para ler: cada pessoa fica numa linha, com travessão;
- traduz cada fala separadamente e escreve o travessão como é o costume do idioma da legenda
  (em japonês, cada pessoa fica sempre no seu bloco).

A opção vem desligada porque baixa mais 427 MB na primeira vez e porque ainda não foi testada em
gameplay real: música, efeitos na voz e gritos podem confundir o reconhecimento. Ela roda na CPU
e, num processador recente, acrescenta cerca de 20 segundos para cada 10 minutos de vídeo. Se a
separação falhar, a legenda é gravada do jeito de sempre, com um aviso.

### Painel de falantes

Depois do processamento, o cartão **Falantes** lista cada pessoa com o tempo de fala, o número
de falas e um botão **Ouvir**, que toca dois ou três trechos curtos da voz dela. Nele dá para:

- desmarcar **Na legenda** para tirar a pessoa da legenda (inclusive das linhas com travessão);
- dar um nome, com clique duplo na coluna **Nome**;
- selecionar duas pessoas ou mais e **Juntar**, quando uma mesma voz foi dividida em duas
  (**Separar** desfaz);
- marcar **Mostrar o nome de quem fala**, que escreve o nome no começo da fala sempre que muda
  a pessoa, como em `[Thom] Olá.`, útil para quem não ouve o vídeo.

**Refazer legendas** grava a `legenda.srt` (e a traduzida) de novo, sem processar o áudio. As
escolhas ficam guardadas na pasta oculta `.separador`, dentro da pasta de saída do vídeo; para
voltar a um vídeo processado antes, use **Configurações → Abrir trabalho anterior…** e escolha a
pasta de saída dele.

## Linha de comando

O instalador oferece adicionar o comando `separador` ao PATH:

```
separador processar "minha gravação.mkv"
separador processar "minha gravação.mkv" --traduzir pt
separador processar "minha gravação.mkv" --traduzir pt --glossario "The Witcher 3"
separador processar "minha gravação.mkv" --separar-falantes
separador traduzir legenda.srt --para pt
separador falantes "minha gravação"
separador refazer "minha gravação" --excluir 2,5 --juntar 3+7 --nome 1=Thom --mostrar-nomes
separador glossarios
separador glossarios importar witcher.csv --nome "The Witcher 3"
separador glossarios exportar "The Witcher 3"
separador hardware
separador atualizacoes
separador modelos
separador modelos baixar --precisao maxima
separador modelos baixar --precisao maxima --falantes
separador --ajuda
```

`separador modelos` mostra os modelos de IA baixados e o espaço que ocupam; com `baixar`,
baixa os de uma precisão e, com `--falantes`, também os das falas por pessoa. Um download
interrompido continua de onde parou.

`separador traduzir` traduz uma legenda que já existe, como uma corrigida à mão, e grava
`legenda.pt.srt` ao lado dela. Na janela do programa, isso está em **Configurações →
Traduzir legenda existente…**. Os idiomas são português (`pt`), inglês (`en`), espanhol
(`es`), japonês (`ja`), francês (`fr`), alemão (`de`), italiano (`it`), coreano (`ko`),
chinês (`zh`) e russo (`ru`). `--traducao-natural` usa o modelo maior, mais lento e mais
natural.

`separador falantes` lista as pessoas de um vídeo já processado (a pasta é a de saída dele), e
`separador refazer` refaz as legendas sem processar o áudio: `--excluir` tira pessoas,
`--juntar` (que pode se repetir) junta vozes que são de uma pessoa só, `--nome` dá nomes e
`--mostrar-nomes` escreve o nome de quem fala. Valem só as escolhas da linha de comando: as
feitas antes, na janela ou aqui, são substituídas.

`--glossario`, em `processar` e em `traduzir`, aceita o nome de um glossário ou um arquivo
`.csv`. `separador glossarios` lista os que existem; `importar` e `exportar` só substituem algo
que já exista com `--substituir`.

## Desenvolvimento

Requer [uv](https://docs.astral.sh/uv/) (o Python 3.11 é baixado automaticamente) e, para os
testes, uma build completa do FFmpeg no PATH (`winget install Gyan.FFmpeg`).

```
uv sync
uv run python packaging/llama_cpp.py
uv run separador-gui
```

O segundo comando baixa o [llama.cpp](https://github.com/ggml-org/llama.cpp), que executa a
tradução.

Testes e verificações:

```
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
```

Sem GPU NVIDIA, use `uv run pytest -m "not gpu"`, como faz a integração contínua.

Para gerar o programa e o instalador (precisa do
[Inno Setup 6](https://jrsoftware.org/isinfo.php)):

```
powershell -ExecutionPolicy Bypass -File packaging\build.ps1
```

`-SemInstalador` gera só a pasta do programa, e `-SemGPU` testa em máquinas sem GPU NVIDIA.

Para publicar uma versão, mude o `APP_VERSION` em `src/separador/config.py` e a versão do
`pyproject.toml`, rode `uv lock`, faça o commit e envie a tag `v<versão>`: o GitHub Actions
gera o instalador, testa e cria a Release.

Roteiro: v1 linha de comando · v2 interface gráfica e instalador · v3 tradução, diarização e
revisão por LLM.

## Licença

Distribuído sob a [GNU General Public License versão 3 ou posterior](LICENSE)
(GPL-3.0-or-later). O app empacotado inclui o PyAV, usado pelo faster-whisper, cujas
bibliotecas trazem o libx264 e o libx265 (GPL); por isso o conjunto segue a GPL. As
licenças dos componentes de terceiros e o motivo em detalhe estão em
[packaging/LICENCAS-TERCEIROS.txt](packaging/LICENCAS-TERCEIROS.txt).
