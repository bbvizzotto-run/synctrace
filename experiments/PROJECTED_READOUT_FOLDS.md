# Leitura projetada em identidades novas

Estado: executado em 25/12/2026 no Kaggle (notebook privado, versão 1). A hipótese se repetiu,
mas **um controle falhou**: o escore não pode ser atribuído apenas à sincronia.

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

## Resultado (349 reais e 1.477 falsos avaliados, 15 modelos)

Sete clipes foram excluídos antes do treino. O protocolo foi registrado em commit antes da execução.

| Verificação | Exigido | Obtido | |
|---|---|---|---|
| SyncNet original, falsificações reais | 0,77 a 0,87 | 0,8260 | passou |
| Projetada, falsificações reais | ≥ 0,70; limite inferior ≥ 0,65 | 0,7829 [0,7614; 0,8023] | passou |
| Projetada menos latente | limite inferior > 0 | +0,0895 [0,0735; 0,1046] | passou |
| Projetada, ±240 ms | ≥ 0,75 | 0,7739 | passou |
| Vídeo congelado | 0,40 a 0,60 | 0,4863 [0,4619; 0,5097] | passou |
| Áudio congelado | 0,40 a 0,60 | 0,6681 [0,6470; 0,6881] | **falhou** |

- Latente em falsificações reais: 0,6934 [0,6704; 0,7158]; em ±240 ms: 0,8512.
- Projetada menos SyncNet: -0,0431 [-0,0564; -0,0307].
- Por tipo, projetada e SyncNet: vídeo e áudio falsos, 0,8871 e 0,9394; vídeo falso com
  áudio real, 0,7253 e 0,7631.

## Leitura

A leitura projetada separa falsificações em identidades que não geraram a hipótese. Porém,
com o áudio congelado o escore ainda chega a 0,6681: parte da separação vem só da
imagem da boca. O mesmo controle não foi medido no SyncNet, então não se sabe se essa parte
vem do professor. A leitura projetada também é mais fraca que a latente em deslocamentos
de áudio, o que aponta na mesma direção.
