# Escore relativo de sincronia

Estado: executado em 25/12/2026 no Kaggle (notebook privado, versão 1). **Passou em todos os critérios**:
é candidato à confirmação, ainda não confirmado.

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

## Resultado (349 reais e 1.477 falsos, 15 modelos, sem treino novo)

| Verificação | Exigido | Obtido | |
|---|---|---|---|
| Reprodução dos escores salvos | diferença ≤ 0,005 | 0,00000 | passou |
| Projetada relativa, falsificações reais | ≥ 0,70; limite inferior ≥ 0,65 | 0,7866 [0,7654; 0,8052] | passou |
| Áudio trocado, projetada relativa | 0,40 a 0,60 | 0,4806 [0,4504; 0,5099] | passou |
| Vídeo trocado, projetada relativa | 0,40 a 0,60 | 0,5058 [0,4766; 0,5353] | passou |

| AUROC em falsificações reais | Absoluto | Relativo |
|---|---|---|
| Projetada | 0,7830 [0,7615; 0,8023] | 0,7866 [0,7654; 0,8052] |
| Latente | 0,6935 [0,6705; 0,7158] | 0,6252 [0,5984; 0,6510] |
| SyncNet | 0,8261 [0,8086; 0,8432] | 0,8039 [0,7832; 0,8254] |

- Projetada relativa menos absoluta: +0,0036 [-0,0051; 0,0126]. Não há ganho de desempenho.
- Projetada relativa menos SyncNet relativo: -0,0173 [-0,0291; -0,0074].
- Vídeo falso com áudio real, projetada relativa: 0,7260 [0,7043; 0,7461]. Vídeo e áudio
  falsos: 0,8957 [0,8732; 0,9161].

## Leitura

Com o áudio de outra pessoa, a separação desaparece, no escore relativo e também no absoluto
(0,4713). O escore depende, portanto, do par de áudio e vídeo daquele clipe.

Isso enfraquece a leitura dada antes ao controle de áudio congelado (0,6681). O SyncNet
original também falha nele (0,7717 [0,7519; 0,7888]), logo o efeito não surgiu no modelo leve.
O espectro médio é uma entrada artificial e ainda vem do próprio clipe. A troca também tem um
limite: com pares sem sincronia, as distâncias ficam altas para todos e podem esconder um viés
visual pequeno.
