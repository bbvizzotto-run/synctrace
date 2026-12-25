# Escore relativo de sincronia

Estado: protocolo fixado; **ainda sem resultado**.

## Pergunta

A leitura projetada passou nas falsificações reais, mas ainda separava parte dos falsos
com o áudio congelado. Comparar a distância no instante certo com a de atrasos claramente
errados do mesmo vídeo elimina a parte que vem só da aparência?

## Escore

`distância no atraso 0 − média das distâncias com |atraso| de 6 a 12 quadros`

São 240 a 480 ms. Todas as distâncias usam as mesmas janelas de vídeo. Um deslocamento
constante, igual em todos os atrasos, se cancela.

## Desenho

- Nenhum treino. São os 15 modelos salvos por `projected_readout_folds_v1`, com hash conferido.
- Os mesmos clipes e grupos. O teste reservado não é lido.
- O escore é calculado para três leituras: projetada (principal), latente e SyncNet.
- Com o áudio congelado, todos os atrasos ficariam iguais e o escore relativo daria 0,5 por
  construção. Por isso, o controle aqui é a **troca**: o áudio, ou o vídeo, vem de um clipe
  autêntico de outra pessoa do mesmo grupo. Se ainda separar, não é sincronia.
- O controle de áudio congelado é medido também no SyncNet, no escore absoluto, para
  saber se o viés visual já vinha dele.

## Critérios, fixados antes de rodar

| Verificação | Exigido |
|---|---|
| AUROC absoluta de cada modelo contra o relatório salvo | diferença ≤ 0,005 |
| Projetada relativa, falsificações reais | média ≥ 0,70 e limite inferior ≥ 0,65 |
| Áudio trocado e vídeo trocado, projetada relativa | 0,40 a 0,60 |

Se todos passarem, o escore vira **candidato** à confirmação única no teste reservado. As
leituras latente e SyncNet, e os resultados por tipo de falsificação, são relatados mas não decidem.

## Limites

É exploração nas mesmas identidades que motivaram a mudança. Um resultado positivo não
confirma nada sozinho.
