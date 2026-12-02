# Minuta SIVP — 02/12/2026

Esta é a versão revisada, em inglês, para discussão com os autores. O PDF e o
LaTeX antigos permanecem preservados. A redação descreve um estudo empírico das
limitações da supervisão sintética e da compressão assimétrica, incluindo o
resultado externo desfavorável ao candidato principal. Não apresenta o SyncTrace
como detector competitivo ou generalização independente confirmada.

## Arquivos

- `main.tex`: texto completo, nove referências numéricas e declarações informadas.
- `authors.tex`: os três autores e afiliação UNIPAMPA informados pelo usuário.
- `manuscript_draft.pdf`: PDF compilado para revisão; nove páginas no total.
- `generated/`: três tabelas LaTeX e duas figuras, em PDF e EPS.
- `make_assets.py`: geração das tabelas e figuras a partir dos JSONs públicos.
- `evidence_manifest.json`: hashes das evidências e dos arquivos gerados.
- `sn-jnl.cls`: classe editorial oficial, sem modificações; seus termos próprios
  estão preservados no arquivo. Não é licenciada pela MIT do projeto.
- `REVISAO_FINAL.md`: verificações realizadas e trabalho que continua aberto.

O ZIP local `paper/sivp/synctrace_sivp_draft_20261202.zip` permite abrir a minuta
no Overleaf. Ele usa uma única pasta e ajusta somente caminhos de tabelas e
figuras para essa organização. Não contém datasets, checkpoints nem resultados
individuais dos vídeos. O pacote é para revisão e **não foi submetido**.

## Geração e compilação

A partir da raiz:

```bash
venv/bin/python paper/sivp/revised/make_assets.py
PAPER_TEX_BIN="$(pwd)/experiments/workspaces/paper_build/texlive/.TinyTeX/bin/x86_64-linux"
cd paper/sivp/revised
"$PAPER_TEX_BIN/pdflatex" -interaction=nonstopmode -halt-on-error main.tex
"$PAPER_TEX_BIN/pdflatex" -interaction=nonstopmode -halt-on-error main.tex
```

Também é possível usar outro TeX Live com `graphicx`, `amsmath`, `amssymb`,
`booktabs`, `multirow`, `xurl` e os pacotes requeridos pela classe editorial.
O teste no servidor usa pdfLaTeX / TeX Live 2026; ver
[`../COMPILACAO.md`](../COMPILACAO.md). Os outputs `.aux`, `.log` e `.out` ficam
ignorados. A compilação local padrão gera `main.pdf`; o PDF de revisão preservado
tem nome distinto, para evitar substituição involuntária.

Template obtido pelo
[suporte oficial Springer](https://www.springernature.com/gp/authors/campaigns/latex-author-support),
pacote December 2024. SHA-256 do ZIP recebido:
`812e76dcaa9c28dc1bff1fb6065d51729b67d4ea140552a05088317414a3ecae`.
O original e a proveniência ficam em `experiments/workspaces/paper_build/`.
