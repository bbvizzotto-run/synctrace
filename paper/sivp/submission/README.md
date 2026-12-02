# Candidata para submissão à SIVP

Preparação de 02/12/2026. Esta pasta mantém uma candidata limpa, separada da
minuta anterior, e os materiais necessários para revisão final e envio. **Não
foi feita submissão ao periódico.** O destino permanece SIVP, por assinatura.

O parecer e os encaminhamentos estão em
[`../../../ENCAMINHAMENTOS_SUBMISSAO_SIVP_20261202.md`](../../../ENCAMINHAMENTOS_SUBMISSAO_SIVP_20261202.md).
As confirmações de autoria, afiliação, ausência de financiamento/conflitos e
originalidade/exclusividade foram fornecidas pelo usuário. Em 02/12/2026, o
usuário também informou a aprovação dos coautores. Os hashes da versão aprovada
estão em `approval_manifest.json`; os arquivos científicos foram preservados.

## Material preparado

- `main.tex` e `manuscript_submission_candidate.pdf`: artigo limpo, nove páginas,
  onze referências, resumo de 198 palavras e cinco palavras-chave.
- `supplement.tex` e `supplementary_material.pdf`: Electronic Supplementary
  Material S1, com registro dos experimentos e reprodução estatística.
- `analysis/`: 960 escores numéricos, quatro modelos, proveniência e script NumPy.
- `cover_letter.md`: carta ao editor, com aprovação dos autores e transparência sobre rascunhos
  públicos e os limites da contribuição.
- `submission_fields.md`: campos preparados para o portal, incluindo declarações.
- `build_validation.json`: verificação técnica e hashes dos artefatos.
- `readiness.json`: confirmações humanas e estado de prontidão.
- `approval_manifest.json`: registro da aprovação informada e hashes aprovados.

O pacote local `paper/sivp/synctrace_sivp_submission_approved_20261202.zip`
reúne os arquivos para envio, a carta e as instruções. Os PDFs e os ZIPs de
fontes/dados numéricos são os mesmos aprovados, sem recompilação. Uma nova
compilação produz outra versão binária; os hashes aprovados identificam esta
entrega específica.

As tabelas e figuras são compartilhadas com `../revised/generated/` e conferidas
por hash. A classe Springer é usada sem alteração, sob seus próprios termos.
A candidata não modifica dados, pesos, protocolos ou resultados congelados.

## Compilar e reconstruir pacotes

Na raiz do projeto:

```bash
venv/bin/python paper/sivp/submission/build.py
```

O script usa o pdfLaTeX instalado localmente. Para outra instalação, fornecer
`--pdflatex /caminho/para/pdflatex`. Também requer `pdftotext` e NumPy. Os pacotes
LaTeX comuns e `cm-super` estão disponíveis no ambiente local validado.

O procedimento compila artigo e suplemento duas vezes, confere os hashes das
evidências e das figuras, verifica limite conservador de páginas, extrai o ZIP
de fontes em pasta única, recompila-o e compara o texto dos dois PDFs. Também
extrai o pacote numérico e reproduz todos os resultados externos. Interrompe
em erro de compilação, aviso, caixa excedente, referência indefinida, alteração
de evidência ou diferença numérica acima da tolerância especificada.

Os ZIPs gerados ficam em `paper/sivp/` e são ignorados no Git:

- `synctrace_sivp_sources_20261202.zip`: fontes principais em pasta única.
- `synctrace_sivp_numerical_companion_20261202.zip`: análise externa sem mídia.

Saídas intermediárias ficam em `experiments/workspaces/paper_build/`, também
ignoradas. Para auditar os dados numéricos sem compilar LaTeX:

```bash
venv/bin/python paper/sivp/submission/analysis/reproduce_external.py
```

Não usar `export_external_scores.py` como requisito para revisão: ele é apenas
a exportação local do relatório completo já encerrado. O script de reprodução
usa o CSV fornecido e não exige acesso aos datasets.
