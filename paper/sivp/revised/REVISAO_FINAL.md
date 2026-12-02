# Revisão da minuta — 02/12/2026

## Verificado

- Inglês, classe oficial `sn-jnl`, pdfLaTeX e duas colunas.
- Nove páginas totais, com referências iniciadas na página oito; dentro do
  limite de dez páginas de texto, excluindo referências.
- Resumo de 198 palavras e cinco palavras-chave.
- Três tabelas e duas figuras geradas dos JSONs versionados, com hashes em
  `evidence_manifest.json`; nenhum gráfico antigo foi reutilizado.
- Nove referências, todas citadas; compilação sem citações indefinidas,
  caixas excedentes ou avisos. Fontes incorporadas e figuras também em EPS.
- DOIs de SyncNet, LipForensics, RealForensics, distilação e VidTIMIT conferidos
  em metadados Crossref. O capítulo do workshop ACCV 2016 foi publicado em 2017.
- Mamba conferido na [lista oficial COLM 2024](https://2024.colmweb.org/AcceptedPapers.html).
  LoCC consta como aceito ICME 2026 no [registro primário](https://arxiv.org/abs/2606.22772).
  [CAD](https://arxiv.org/abs/2505.15233) e [SAVe](https://arxiv.org/abs/2603.25140)
  são mencionados como preprints, sem inventar periódico ou evento.
- Teste v1, desenvolvimento posterior e externo exploratório estão separados.
- Semente principal 42 preservada e perda externa diante da referência exposta.
- Parâmetros, tempo neural e cadeia completa têm escopos distintos.
- Assistência generativa declarada; declarações financeiras não foram inventadas.

## Depende dos autores

1. As declarações foram fornecidas em 02/12: Bruno correspondente e responsável
   pela proposta/software; Mauro revisão analítica e matemática; Ricardo revisão
   geral; sem financiamento ou conflitos, com agradecimento à UNIPAMPA.
   Incluir ORCIDs se futuramente fornecidos e revisar os registros no sistema.
2. Revisar integralmente a interpretação e a contribuição: estudo empírico
   exploratório com resultados negativos e tradeoff de compressão, sem prova
   de mecanismo causal ou de detector competitivo.
3. Conferir se CAD, SAVe e LoCC têm registros publicados mais recentes e atualizar
   a bibliografia. As fontes primárias estão indicadas em `main.tex` e acima.
4. Revisar inglês e figuras em tamanho final, e preencher as declarações no
   sistema da revista. Todos os autores ainda precisam aprovar a versão final.

## Limites mantidos

Identidades do pré-treino e entre datasets não foram auditadas; AV-LipSync-TIMIT
não foi avaliado. Faltam máscaras externas reais, calibração e ensaio INT8 do
híbrido. A codificação visual JPEG/H.264 continua como confound. Os testes de
software não encerram essas questões; elas estão explicitadas no artigo.
Se o escopo permanecer exploratório, não acrescentar alegações que dependam
das verificações ausentes. Uma mudança metodológica motivada pelo externo
exigiria novo protocolo e avaliação.

As [instruções SIVP](https://link.springer.com/journal/11760/submission-guidelines)
e a [rota de assinatura sem APC](https://link.springer.com/journal/11760/how-to-publish-with-us)
foram conferidas em 01/12/2026. Esta minuta **não foi submetida**.
