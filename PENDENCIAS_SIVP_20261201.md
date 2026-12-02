# SyncTrace: resultados e pendências para SIVP — 01/12/2026

**Atualização de 02/12:** o diagnóstico externo pareado foi concluído, sem
exclusões. O candidato principal ficou abaixo da referência. Ver
[resultados externos e encaminhamento editorial](RESULTADOS_EXTERNOS_20261202.md).
O compilador pdfLaTeX também está disponível e o template foi validado.
As contagens e etapas abaixo conservam o histórico da campanha v1.

## Situação

A campanha congelada terminou em 01/12/2026 às 12:24 (America/Sao_Paulo).
Os nove treinos dos comparadores terminaram às 13:40. Há 24 avaliações reais,
oito agregações de três sementes e um ensaio de eficiência sequencial após os
treinos. A extensão passou nos 95 testes e no Ruff.

**O projeto ainda não está pronto para submissão como detector competitivo.**
O modelo completo apresentou AUROC médio inferior a 0,50; seu intervalo
exploratório inclui 0,50. Os controles também ficaram próximos do acaso.
Implementação executável e testes aprovados não demonstram eficácia científica.

## Evidência consolidada

| Variante | AUROC média ± DP | IC t 95% exploratório | Parâmetros (M) | Média das medianas de encode (ms) |
| --- | --- | --- | --- | --- |
| SyncTrace completo | 0.4503 ± 0.0268 | [0.3837; 0.5169] | 5.014 | 1.763 |
| Severidade fixa | 0.4891 ± 0.0219 | [0.4347; 0.5436] | 5.014 | 1.766 |
| Sem Mamba | 0.5034 ± 0.0120 | [0.4737; 0.5332] | 0.512 | 0.608 |
| Atenção densa | 0.4945 ± 0.0350 | [0.4076; 0.5813] | 5.014 | 1.764 |
| Sem SAE | 0.4850 ± 0.0198 | [0.4360; 0.5341] | 5.014 | 1.760 |
| AV-CNN | 0.5008 ± 0.0367 | [0.4095; 0.5920] | 0.279 | 0.255 |
| CNN–LSTM–Transformer | 0.4814 ± 0.0501 | [0.3569; 0.6059] | 0.646 | 0.526 |
| Transformer entre modalidades | 0.4888 ± 0.0162 | [0.4486; 0.5290] | 0.648 | 0.594 |

Sementes: 42, 52 e 62. Foram conferidos os mesmos hashes de manifestos entre
métodos para cada semente e os hashes dos 24 checkpoints na medição controlada.
Cada semente também muda a partição por identidade; os testes de diferentes
repetições podem compartilhar pessoas. Os intervalos t com três repetições
não devem ser tratados como prova de significância ou independência populacional.

O teste contém 75 reais por semente e, respectivamente, 352, 342 e 357 falsos
únicos. A alta prevalência de falsos explica por que AP alta isolada seria
enganosa: no modelo completo, AP média = 0,8045 e EER médio = 0,5336.

Os comparadores são controles de arquitetura com o mesmo objetivo e orçamento,
sem pré-treino externo; não reproduzem CAD, SAVe, LoCC ou outro SOTA publicado.
Parâmetros incluem encoder, projetor e cabeça de severidade e excluem decoder.
Latência mede apenas `encode`, batch 1, RTX 5070 Ti, duas threads, dez aquecimentos
e trinta repetições; não inclui leitura, extração, severidade ou atribuição.
FLOPs permanecem contagem parcial dos operadores suportados pelo profiler.
A medição controlada mantém os pesos arquivados na CPU, evitando contar uma
segunda cópia do checkpoint como memória do modelo na GPU.

Evidência pública compacta, sem nomes de vídeos ou dados brutos:
`experiments/results/sivp_v1_completed_evidence.json`. Os relatórios integrais
permanecem em `experiments/reports/` e, para os controles, em
`experiments/workspaces/reference_baselines/experiments/reports/`.
Os logs preservam a conclusão das campanhas; nenhum resultado foi substituído
por uma semente mais favorável.

## Diagnóstico inicial disponível

A calibração do modelo completo usa autênticos e pseudofalsificações de
validação, sem clipes falsos do teste. Seus AUROCs estão registrados em cada
relatório. O desempenho nessa tarefa sintética não deve ser apresentado como
validação de deepfakes reais; comparar as duas distribuições é o próximo passo
do diagnóstico. A localização do decoder e a do Grad-CAM também são tarefas
distintas, ambas avaliadas em máscaras sintéticas, sem GT externo real.

## Pendências encerradas

- ZIP FakeAVCeleb conferido integralmente: 22.046 arquivos, 21.544 MP4, CRCs e
  tamanhos idênticos à extração; SHA-256 em
  `experiments/results/fakeavceleb_archive_verified.json`.
- Quinze execuções do modelo e ablações, mais nove dos controles, concluídas.
- Código de avaliação externa implementado com manifesto explícito e auditoria
  de identidades; sua execução científica ainda depende do dataset.
- Fonte LaTeX importada com proveniência, original preservado e metadados dos
  três autores registrados em `paper/sivp/`.
- MIT escolhida pelo usuário e aplicada em `LICENSE`, copyright
  `2026 SyncTrace contributors`. Dados, dependências e template conservam seus
  próprios termos. Não foi autorizada redistribuição dos vídeos.

## Próximas ações em ordem

Há uma candidata híbrida executável congelada, descrita em
[RESULTADOS_HIBRIDO_20261201.md](RESULTADOS_HIBRIDO_20261201.md). Sua estabilidade
entre inicializações na mesma validação não encerra a avaliação externa, a
auditoria de identidades ou a validação de uma versão final do artigo.

O piloto local foi posteriormente implementado e avaliado: ver
[RESULTADOS_ALINHAMENTO_LOCAL_20261201.md](RESULTADOS_ALINHAMENTO_LOCAL_20261201.md).
Há ganho exploratório com distilação, sem confirmação independente; aumentar
o orçamento piorou a detecção real de validação. Os próximos experimentos devem
investigar especialmente a compressão do ramo visual e o espaço de leitura.

Atualização posterior: a primeira fase do diagnóstico foi concluída em
[DIAGNOSTICO_RECUPERACAO_20261201.md](DIAGNOSTICO_RECUPERACAO_20261201.md).
Ela fornece um controle positivo pré-treinado e não substitui a campanha v1
nem confirma uma versão revisada do SyncTrace.

1. Auditar em treino/validação a separação entre autênticos e pseudofalsificações,
   o colapso de embeddings, a compatibilidade das perturbações com falsificações
   reais e a dependência das receitas. O resultado atual não permite identificar
   qual desses fatores causou a falha. Não inverter scores, escolher sementes ou
   ajustar hiperparâmetros com os testes já observados.
2. Se houver nova metodologia, registrar uma campanha v2 e um plano de avaliação
   independente antes do treino. A campanha v1 deve permanecer como diagnóstico
   negativo. Um novo dataset/holdout independente é necessário para uma alegação
   confirmatória após mudanças motivadas por estes resultados.
3. Obter o benchmark externo correto e as informações de identidade/donadores,
   ou retirar explicitamente a generalização externa do escopo. O modo externo
   pronto não substitui os dados ausentes.
4. Acrescentar uma reprodução de referência publicada se o artigo pretender
   comparação com SOTA; os três controles atuais respondem somente à troca de
   arquitetura sob o objetivo do SyncTrace.
5. Reescrever o artigo conforme os resultados sustentados: estudo das limitações
   do protocolo atual ou método revisado com nova evidência. Remover as alegações
   indevidas listadas em `paper/sivp/REVISAO_MANUSCRITO.md` e conferir toda a
   bibliografia. Não há suporte para manter a conclusão do PDF importado.
6. Instalar/usar compilador LaTeX, compilar a versão revisada e revisar figuras,
   referências, ordem de autoria e declarações de contribuições, financiamento
   e conflitos com os autores. ORCIDs não foram fornecidos.
7. Rever e integrar os PRs; repetir exportação FP32/INT8 no checkpoint final
   efetivamente escolhido pelo protocolo. O resultado INT8 histórico não deve
   ser promovido a resultado final.

## Revisão de código

[PR #1](https://github.com/bbvizzotto-run/synctrace/pull/1): correções da integridade
experimental e documentação. [PR #2](https://github.com/bbvizzotto-run/synctrace/pull/2):
controles, avaliação externa e ensaio controlado, com base na branch do PR #1.
Os trabalhos foram isolados para preservar a execução congelada. Os PRs seguem
em rascunho; publicação de um PR não equivale à integração na branch principal.
