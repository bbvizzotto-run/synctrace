# SyncTrace: piloto de alinhamento local executado

Atualização posterior: o controle híbrido foi implementado e verificado em
vídeo bruto, com sementes de otimização adicionais e medição completa em
[RESULTADOS_HIBRIDO_20261201.md](RESULTADOS_HIBRIDO_20261201.md). Os resultados
deste piloto permanecem históricos, sem substituição pelo novo controle.

## Resultado e decisão

O primeiro encoder local foi implementado, treinado e avaliado. A distilação
ajudou no piloto curto, mas o método leve ainda não reproduz a referência e
**não está pronto para submissão como detector validado**. Mais treino melhorou
a tarefa sintética e piorou a detecção real de validação. Não selecionar o
resultado mais favorável e apresentá-lo como uma nova campanha confirmatória.

As quatro avaliações abaixo usam os mesmos **75 reais e 332 falsos de
validação**, com fontes e doadores auditados. Nenhum vídeo do teste dessa
partição foi lido. Treino, normalização e perdas usam somente autênticos;
os rótulos das falsificações reais servem ao diagnóstico de desenvolvimento.

| Encoder / objetivo | Atualizações | AUROC real de validação | AUROC de deslocamentos sintéticos |
| --- | ---: | ---: | ---: |
| Local, sem distilação | 2.000 | 0,5352 | 0,4989 |
| Local, guiado pelo professor | 2.000 | 0,6543 | 0,7585 |
| Local, sem distilação | 8.000 | 0,5000 | 0,5276 |
| Local, guiado pelo professor | 8.000 | 0,5784 | 0,8034 |

Controles anteriores na mesma validação: SyncTrace v1 congelado = 0,4363;
SyncNet pré-treinado, distância original = 0,8166; SyncNet com distância entre
embeddings normalizados = 0,8008. Não comparar essas medidas de desenvolvimento
diretamente com o agregado de teste v1 de três sementes.

O orçamento de 8.000 passos foi registrado a partir das curvas de treino, nas
quais o aluno guiado só começava a aprender perto do fim de 2.000 passos.
Arquitetura, dados, inicialização e demais ajustes foram mantidos, e ambas as
versões usaram o checkpoint final. Não houve busca de limiar, inversão de score
ou seleção do melhor checkpoint de validação.

## O que foi implementado

- Ramos separados de áudio e vídeo, stems convolucionais leves, blocos de SSM
  de referência e embeddings normalizados de 128 dimensões.
- Janelas de cinco quadros a 25 fps e candidatos de áudio do mesmo vídeo em
  -480, -240, 0, +240 e +480 ms. Não há negativos de outras identidades.
- Recorte facial RGB 112×112, MFCC de 13 coeficientes e normalização ajustada
  apenas no treino. É um contrato diferente do detector v1.
- Classificação do deslocamento temporal e, na versão guiada, perda adicional
  sobre representações congeladas do SyncNet, com projetor comum às modalidades.
- Cache auditado, inferência sobre vídeo bruto, rejeição de falsos no treino,
  bloqueio de identidades do teste e snapshots verificáveis das fontes usadas.

Foram selecionados os 350 autênticos de treino da partição histórica. Um não
teve face detectável e foi registrado como exclusão, sem substituir seu conteúdo
por uma amostra artificial. Os dois alunos utilizaram os mesmos **349 vídeos**.
A validação preservou os 407 vídeos, sem exclusões. Esses são quatro treinos
exploratórios de uma única semente, não quatro repetições independentes.

## Auditoria posterior do score e das modalidades

A distilação usa um projetor de 128 para 1.024 dimensões, enquanto o score
principal foi previamente definido no espaço de 128. Após observar a perda de
transferência, foram comparadas duas leituras dos mesmos checkpoints, sem novo
ajuste. **Esses resultados são posteriores ao protocolo e não substituem a
tabela principal.**

| Leitura do aluno guiado | 2.000 passos | 8.000 passos |
| --- | ---: | ---: |
| Embedding de 128 dimensões — principal | 0,6543 | 0,5784 |
| Saída normalizada do projetor — posterior | 0,7110 | 0,6852 |
| Vídeo do aluno + áudio do professor — posterior | 0,7343 | 0,7211 |
| Vídeo do professor + áudio do aluno — posterior | 0,7928 | 0,7841 |

As combinações por modalidade usam embeddings do professor armazenados no
cache, não um pipeline híbrido já integrado e medido. A proximidade numérica
entre 0,7928 e a referência normalizada 0,8008 não demonstra equivalência
estatística. Esses controles indicam onde investigar a perda de transferência:
a leitura do espaço projetado e a compressão do ramo visual. Não isolam uma
causa única nem provam que o áudio foi transferido sem perda.

## Custo e execução independente

O aluno completo tem **767.264 parâmetros de inferência**; o projetor acrescenta
131.072 durante o treino. A leitura posterior no espaço projetado utiliza
898.336 parâmetros, portanto não deve ser atribuída ao modelo de 767.264.

A contagem do controle híbrido seria outra: 7.966.912 parâmetros no ramo visual
do professor mais 523.392 no áudio do aluno e projetor, totalizando 8.490.304.
Isso é inventário de componentes, sem medição de latência de um sistema híbrido.

O encoder local processou todas as janelas de um clipe de 3,2 s em cerca de
2,5–2,6 ms na RTX 5070 Ti. A medida exclui carga do modelo, leitura do vídeo,
detecção/recorte facial e MFCC; não é a latência de análise completa. Não comparar
diretamente com o `encode` global v1 de 16 quadros como se fosse a mesma operação.

A inferência em um vídeo autêntico de validação reproduziu exatamente o score
do cache, descartando o adaptador de treino e sem carregar o SyncNet. Ela produz
distâncias contínuas e janelas temporais, sem probabilidade ou veredito binário
calibrado. A demo e a exportação legadas permanecem separadas deste protótipo.

## Próxima etapa sustentada pelos controles

1. Congelar uma comparação entre o ramo visual pré-treinado e sua versão leve,
   mantendo áudio e leitura do espaço projetado constantes. A compressão visual
   requer investigação antes de uma nova campanha completa.
2. Usar o controle híbrido como referência de desenvolvimento e medir seu custo
   real se for integrado. Ele não pode receber o custo ou a autoria do aluno
   integralmente leve.
3. Repetir a comparação com outras inicializações e partições; conservar ambos
   os orçamentos e os resultados negativos. Não selecionar sementes favoráveis.
4. Auditar identidades de pré-treino e confirmar a candidata em dados independentes.
   A validação já observada não será apresentada como teste inédito.
5. Retomar severidade, localização, exportação e artigo após demonstrar detecção
   útil e uma contribuição distinguível da referência existente.

Há somente duas categorias de falsos neste manifesto: FakeVideo-FakeAudio e
FakeVideo-RealAudio. A categoria de áudio falso com vídeo real continua sem
cobertura nessa validação. As identidades do pré-treino do SyncNet ainda não
foram auditadas; não alegar independência total das pessoas ou generalização
externa com estes números.

## Evidências

Reprodução: [experiments/LOCAL_ALIGNMENT_PILOT.md](experiments/LOCAL_ALIGNMENT_PILOT.md).
Resultados compactos: `experiments/results/local_alignment_pilots_20261201.json`.
Relatórios integrais, cache, checkpoints e fontes experimentais arquivadas
permanecem em diretórios locais ignorados. A suíte passou com **109 testes**
e o Ruff passou. Nenhum dataset ou peso de terceiros foi publicado.
