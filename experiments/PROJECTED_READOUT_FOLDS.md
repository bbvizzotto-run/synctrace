# Leitura projetada em identidades novas

Estado: protocolo fixado; **ainda sem resultado**.

## Pergunta

No piloto com recorte da boca, a leitura principal ficou em 0,6633 nas falsificações
reais, abaixo de 0,70. A leitura secundária, no espaço projetado, deu 0,7428. Essa
diferença foi vista depois do resultado, em 75 identidades. Ela se repete em outras?

## Desenho

- O modelo, a perda e o orçamento de treino são os do piloto. Só muda a leitura principal.
- As 350 identidades do treino histórico (semente 42) formam cinco grupos de 70. Cada
  grupo é avaliado por modelos treinados sem ele.
- As 75 identidades que geraram a hipótese só entram no treino e nunca são avaliadas.
- As 75 identidades do teste histórico não são lidas. Ficam para uma confirmação final.
- Três sementes de otimização por grupo: 15 modelos. Checkpoint do passo final.
- A AUROC é calculada em cada modelo e depois se tira a média. Os escores nunca são
  misturados entre modelos. O intervalo de 95% reamostra as identidades de cada grupo.

## Critérios, fixados antes de rodar

| Verificação | Exigido |
|---|---|
| SyncNet original, falsificações reais (valida o pipeline) | 0,77 a 0,87 |
| Projetada, falsificações reais | média ≥ 0,70 e limite inferior ≥ 0,65 |
| Projetada menos latente | limite inferior acima de 0 |
| Projetada, ±240 ms | ≥ 0,75 |
| Vídeo congelado e áudio congelado, falsificações reais | 0,40 a 0,60 |

Os dois controles congelados testam se o escore depende de uma só modalidade. Se um
deles falhar, o resultado não pode ser atribuído apenas à sincronia.

A diferença para o SyncNet é relatada, mas não decide.

## Limites

É validação cruzada de desenvolvimento, não confirmação. As identidades já foram
usadas na v1 e em treinos anteriores, embora nunca para avaliar esta leitura. O
intervalo não cobre a escolha dos grupos nem doadores compartilhados. A sobreposição
com o pré-treino do SyncNet não foi auditada.
