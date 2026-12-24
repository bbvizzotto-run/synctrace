# Ambiente LaTeX local — 02/12/2026

O servidor agora tem **pdfLaTeX / TeX Live 2026** em instalação local, sem
alterar o ambiente Python ou exigir instalação global. O teste com a classe
oficial `sn-jnl`, opção `pdflatex,iicol,sn-mathphys-num`, equação e tabela passou
por duas compilações e gerou um PDF válido de uma página. Esse PDF é somente
um teste do ambiente, não uma versão do artigo.

Arquivos locais ignorados:

- Compilador: `experiments/workspaces/paper_build/texlive/.TinyTeX/bin/x86_64-linux/`.
- Template: `experiments/workspaces/paper_build/template/sn-article-template/`.
- Teste: `experiments/workspaces/paper_build/smoke/smoke.tex` e `smoke.pdf`.
- Logs: `experiments/logs/paper_pdflatex_smoke.log`.
- Proveniência: `experiments/workspaces/paper_build/provenance.json` e
  `tinytex_provenance.json`, com URLs e hashes dos arquivos recebidos.

TinyTeX veio da distribuição oficial
[`v2026.12`](https://github.com/rstudio/tinytex-releases/releases/tag/v2026.12),
arquivo `TinyTeX-1-linux-x86_64-v2026.12.tar.xz`, SHA-256
`9de970c52b87b7287eca8158e27d9d857e21e5a8ac1cc9fa35efa20e894a1ca4`,
conferido contra o digest da release. O template foi obtido pelo link de
[suporte LaTeX da Springer Nature](https://www.springernature.com/gp/authors/campaigns/latex-author-support).
Seus termos e avisos próprios permanecem intactos.

Para repetir o teste a partir da raiz do projeto:

```bash
PAPER_TEX_BIN="$(pwd)/experiments/workspaces/paper_build/texlive/.TinyTeX/bin/x86_64-linux"
cd experiments/workspaces/paper_build/smoke
"$PAPER_TEX_BIN/pdflatex" -interaction=nonstopmode -halt-on-error smoke.tex
"$PAPER_TEX_BIN/pdflatex" -interaction=nonstopmode -halt-on-error smoke.tex
pdfinfo smoke.pdf
```

Usar pdfLaTeX também para a versão revisada. O ensaio inicial com Tectonic,
que usa XeTeX, falhou no tratamento de `breakurl` da classe sem a opção
`pdflatex`; não alterar a classe editorial para contornar esse erro. O
compilador pdfLaTeX foi instalado e validado em seguida.

A compilação final ainda deverá conferir referências, caixas excedentes,
fontes incorporadas, legibilidade das figuras e o limite de dez páginas de
texto em duas colunas. A bibliografia pode ocupar páginas adicionais, conforme
as instruções da SIVP. Não substituir `paper/manuscript.pdf` pelo teste.
