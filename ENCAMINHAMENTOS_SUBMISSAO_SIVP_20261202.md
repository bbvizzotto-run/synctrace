# SyncTrace: encaminhamentos para submissão à SIVP

Apuração concluída em 02/12/2026. **O destino é Signal, Image and Video
Processing (SIVP), pela rota de assinatura sem APC.** A MTAP foi mencionada
apenas na verificação de sobreposição com outro trabalho; não houve mudança
de periódico.

## Parecer

Há uma **candidata tecnicamente preparada para submissão e revisão final dos
autores**, com PDF limpo, fontes, suplemento, dados numéricos de reprodução,
carta e campos do sistema. Isso encerra as pendências de preparação que estavam
ao alcance do repositório. A aprovação científica da versão exata pelos coautores
e o envio pelo portal ainda não foram realizados.

O enquadramento defensável é um artigo de pesquisa empírica sobre **transferência
da supervisão sintética e tradeoffs de compressão assimétrica**. Não há suporte
para recuperar a narrativa do PDF antigo de detector competitivo. O resultado
principal externo é AUROC 0,6397 contra 0,6684 da referência; a redução de 37,7%
refere-se aos parâmetros dos encoders/projeções, sem ganho relevante demonstrado
na cadeia completa medida. O texto conserva essas conclusões.

Minha avaliação editorial é que a principal vulnerabilidade continua sendo a
força e a distinção da contribuição empírica, não a formatação ou o APC. A SIVP
inclui pesquisa e desenvolvimentos práticos em processamento de sinais/imagens;
o manuscrito apresenta perguntas, comparações e limitações compatíveis com esse
tema. Isso não antecipa o julgamento do editor sobre originalidade e relevância.
[Escopo oficial](https://link.springer.com/journal/11760/aims-and-scope).

## O que foi efetivamente resolvido

| Encaminhamento | Situação e evidência |
| --- | --- |
| Escopo e contribuição | Três perguntas explícitas: arquitetura sob objetivo fixo; relação entre alinhamento sintético e ranking real; custo de substituir o ramo de áudio. |
| Candidata limpa | `paper/sivp/submission/main.tex`, sem aviso de rascunho ou instruções editoriais dentro do artigo. A minuta anterior foi preservada. |
| Formatação | Classe oficial `sn-jnl`, duas colunas, nove páginas totais; referências começam na página nove. Resumo com 198 palavras, cinco palavras-chave, onze referências, duas figuras e três tabelas. |
| Bibliografia próxima | CAD e SAVe permanecem identificados como preprints no texto: não foi confirmada uma publicação formal adicional nas fontes consultadas. LoCC é identificado como aceito no ICME 2026, conforme registro dos autores. Nenhum número deles foi usado como comparação experimental direta. |
| Citações dos datasets | Acrescentados os registros persistentes DeepfakeTIMIT (`10.34777/s09v-3340`) e VidTIMIT (`10.5281/zenodo.158963`), além dos artigos exigidos pelos custodiantes. |
| Disponibilidade e reprodução | S1 documenta estágios, configs e commits imutáveis. A implementação dos comparadores em outra branch foi identificada explicitamente; não se depende da `main` antiga. |
| Dados numéricos externos | Tabela completa com 960 registros e quatro modelos, sem nomes/caminhos originais ou mídia; identificadores opacos preservam trios e 16 pares fonte/doador. Não se afirma anonimização garantida. |
| Reprodução estatística | Script independente, somente NumPy, reconstrói 12 AUROCs e todos os intervalos/diferenças pareados em tolerância absoluta 1e-12. O pacote foi testado após extração. |
| Compilação e transporte | PDF principal e S1 compilados; fontes em pasta única recompiladas com texto idêntico ao PDF principal. Sem citações indefinidas, caixas excedentes ou avisos. |
| Autoria e declarações | Bruno correspondente; contribuições, ausência de financiamento/conflitos e agradecimento à UNIPAMPA incorporados. Afiliação completa confirmada pelo usuário. |
| Originalidade/exclusividade | Usuário confirmou trabalho inédito, fora de avaliação em outros periódicos e sem sobreposição com o outro estudo. |
| Carta e formulário | Carta proposta e campos de preenchimento preparados. Não foi afirmada aprovação de todos os autores sem confirmação. |

## Regra editorial de páginas e custo

As páginas oficiais não estão inteiramente harmonizadas: as instruções permitem
dez páginas de texto mais referências; a página de escopo menciona dez no total,
com a décima somente para referências. Foi adotado o critério conservador: a
candidata tem **nove páginas incluindo tudo**. Não é necessário consultar a
editoria apenas para resolver essa divergência nesta versão.
[Instruções](https://link.springer.com/journal/11760/submission-guidelines),
[escopo](https://link.springer.com/journal/11760/aims-and-scope).

A assinatura continua sem APC e não depende de vínculo com SKKU. O sistema
editorial oferece a escolha de publicação depois do aceite; a opção paga de
acesso aberto não é a rota pretendida.
[Condições oficiais](https://link.springer.com/journal/11760/how-to-publish-with-us).

Os rascunhos públicos no repositório devem ser tratados com transparência na
carta; a política geral Springer Nature não considera preprint como publicação
prévia impeditiva. Isso é distinto de submissão simultânea ou duplicação de
outro artigo, ambas já negadas pelo usuário.
[Política de preprints](https://support.springernature.com/en/support/solutions/articles/6000258807-preprints).

## Encaminhamento final, em ordem

1. **Revisão científica dos coautores sobre a candidata exata.** Mauro confere
   formulações, interpretação dos intervalos e ausência de inferência causal
   indevida; Ricardo revisa o argumento e a apresentação; Bruno confere método,
   código, autoria e correspondência. Registrar aprovação do PDF e de S1. As
   contribuições históricas já informadas não substituem aprovação desta versão.
2. **Conferir os campos preparados.** Copiar título, resumo, autores, afiliação,
   contribuições, financiamento e conflitos para o portal. ORCIDs são opcionais
   quando não fornecidos. Verificar o tipo de artigo disponível no menu.
3. **Enviar os arquivos certos.** PDF candidato + ZIP das fontes; S1 em PDF e
   ZIP numérico como suplementos; texto da carta no campo correspondente.
   Não enviar a minuta antiga, datasets ou checkpoints.
4. **Revisar a prova gerada pelo portal e só então finalizar.** Confirmar que
   figuras, equações, e-mails e suplementos correspondem à candidata aprovada.
   Acessar o portal pelo botão “Submit your manuscript” na
   [página oficial da SIVP](https://link.springer.com/journal/11760).

## O que não é pendência obrigatória deste escopo

Calibrar um veredito, exportar o híbrido para INT8, medir CPU/ARM, obter máscaras
reais ou executar AV-LipSync-TIMIT seriam necessários para alegações específicas
de operação, localização ou generalização que **não estão feitas** na candidata.
Não são tarefas a acrescentar automaticamente para terminar um artigo de ranking
e análise empírica.

Persistem a auditoria incompleta de identidades do pré-treino e a diferença
JPEG/H.264. Elas limitam as conclusões externas e estão expostas. Uma análise
de sensibilidade de codec poderia fortalecer o estudo, mas não deve ser descrita
como remoção completa do viés nem como novo teste confirmatório. Se os autores
quiserem alegar detector competitivo, independência de identidades ou causa
específica do desempenho, será necessário outro desenho e evidência apropriada.
Não ajustar método, sinal de score ou semente para melhorar o externo já visto.

## Arquivos para conferência

- [PDF candidato](paper/sivp/submission/manuscript_submission_candidate.pdf).
- [Fontes para envio](paper/sivp/synctrace_sivp_sources_20261202.zip).
- [Suplemento S1](paper/sivp/submission/supplementary_material.pdf).
- [Companheiro numérico](paper/sivp/synctrace_sivp_numerical_companion_20261202.zip).
- [Carta ao editor](paper/sivp/submission/cover_letter_proposed.md).
- [Campos do formulário](paper/sivp/submission/submission_fields.md).
- [Validação técnica e hashes](paper/sivp/submission/build_validation.json).

Status final desta preparação: **candidata validada; aprovação final dos autores
e envio pendentes; nenhuma submissão realizada**.
