# Revisão do LaTeX recebido — 01/12/2026

Atualização de 02/12: a reescrita foi produzida em
[`revised/`](revised/README.md), com PDF compilado, resultados externos e
declarações fornecidas pelo usuário. Esta análise conserva as correções do
original; não é o status atual da nova minuta.

O original foi preservado em `paper/latex_original_20261201/`. Não executar
`make_figures.py` para regenerar figuras publicáveis: há valores históricos e
estimativas que não representam a campanha concluída.

## Correções necessárias

| Elemento do original | Tratamento na revisão |
| --- | --- |
| Alvo MTAP | Alterar para SIVP e conferir instruções vigentes antes de submeter. |
| Iniciais, grafia e e-mails incorretos | Usar `authors.tex`, com os três nomes completos informados e afiliação UNIPAMPA. |
| Detecção competitiva e generalização | Remover: AUROC do modelo completo = 0,4503 ± 0,0268; não há avaliação externa. |
| Aproximadamente 1,30 milhão de parâmetros | Substituir por contagem medida com escopo: 5,014 milhões no encoder, projetor e cabeça de severidade; decoder excluído. |
| Análise completa em 14–15 ms na CPU | Remover: o ensaio controlado atual mede somente `encode` na RTX 5070 Ti, com média das medianas de 1,763 ms. |
| Vantagem de uma ordem de grandeza e barras ARM estimadas | Remover; controles menores também não detectaram de forma útil, e não houve ensaio ARM. |
| Equivalência INT8 em precisão de máquina | Corrigir: no checkpoint histórico houve dois vereditos alterados em 427 clipes e queda de AUROC de 0,000227; não é resultado do modelo final. |
| Ground truth espectral e localização de bandas | Remover: os alvos disponíveis indicam modalidade/tempo, sem validação específica por banda. |
| Decoder e Grad-CAM como mesma medida | Separar avaliações e referências; os mapas da demo não são as saídas do decoder. |
| Severidade como intensidade real de falsificação | Descrever como parâmetro de perturbação sintética; não foi validada uma escala humana ou física em deepfakes reais. |
| Sinal da perda triplet | Usar `max(0, d(a,p) - d(a,n) + m(s))`; incluir os termos de separação radial e compactação efetivamente treinados. |
| Otimizador, perdas e configuração antigos | Derivar de `config/campaign_sivp_v1.yaml` e do código/checkpoint, incluindo 50 épocas FP32 e seleção por perda de validação. |
| 32 testes e CI como benchmark científico | Registrar 95 testes na extensão validada; distinguir CI de experimentos de desempenho. |
| “Primeiro”, “ausente em todos os detectores” e novidade absoluta | Retirar até revisão bibliográfica suficiente, especialmente diante de SAVe. |

O baixo desempenho dos controles com o mesmo objetivo é compatível com uma
limitação do objetivo, das pseudofalsificações ou do protocolo; não identifica
a causa. Tampouco demonstra superioridade estatística de uma ablação. As três
repetições variam sementes e partições por identidade, com possível sobreposição
entre conjuntos de teste de repetições distintas. Seus intervalos t são descritivos
e exploratórios, não uma garantia de generalização populacional.

## Referências verificadas em fontes primárias

- CAD é de Yuxuan Du e colaboradores, 2025, e trata de alinhamento e destilação
  entre modalidades. Corrigir autores e título do registro importado.
  [Registro original](https://arxiv.org/abs/2505.15233).
- LoCC é de Soumyya Kanti Datta, Shan Jia e Siwei Lyu, 2026, e usa consistência
  contrafactual entre quadros. Corrigir o título; o registro informa aceite no
  ICME 2026. [Registro original](https://arxiv.org/abs/2606.22772).
- SAVe é de Sahibzada Adil Shahzad e colaboradores, 2026. Não corresponde à
  referência Hassan 2023 do original. Usa treino em vídeos autênticos,
  pseudomanipulações regionais e alinhamento audiovisual; revisar as alegações
  de novidade do SyncTrace. [Registro original](https://arxiv.org/abs/2603.25140).
- A seção IV-A do SAVe usa explicitamente AV-LipSync-TIMIT e LipSyncTIMIT
  para o mesmo benchmark e cita Datta, Jia e Lyu (2025), o trabalho LIPINC-V2.
  A ligação entre os nomes está, portanto, apoiada no artigo, sem substituir
  a verificação da versão e dos arquivos recebidos.
  [SAVe, seção IV-A](https://arxiv.org/html/2603.25140v1),
  [LIPINC-V2](https://arxiv.org/abs/2504.01470) e
  [acesso pelos autores](https://github.com/skrantidatta/LIPINC-V2).
  As contagens descritas nas fontes exigem conferência no material real:
  3.232 entradas por versão e três versões corresponderiam a 9.696 entradas;
  9.090 corresponde a três vezes os 3.030 falsos. Não copiar o total sem
  identificar se inclui autênticos.
- Citar FakeAVCeleb conforme o [repositório oficial](https://github.com/DASH-Lab/FakeAVCeleb)
  e o artigo indicado pelos responsáveis, preservando os termos de acesso.

As referências restantes ainda precisam de conferência individual. Nenhum
resultado numérico desses artigos deve ser transplantado para uma comparação
direta sem compatibilidade de dados, partições, supervisão e pré-treino.

## Estado editorial

O artigo ainda requer reescrita, bibliografia integralmente conferida, declarações
dos autores sobre contribuições, financiamento e conflitos, figuras derivadas
dos relatórios reais e compilação. A licença MIT foi escolhida para o código;
isso não relicencia dados nem o template Springer. A redação final deve seguir
a conclusão científica sustentada pelos dados, sem conservar a narrativa de
detector competitivo do PDF original.
