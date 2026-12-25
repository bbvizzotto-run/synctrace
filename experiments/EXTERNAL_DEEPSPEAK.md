# Teste externo no DeepSpeak

Estado: protocolo aprovado pelo autor em 25/12/2026. Nenhum vídeo do DeepSpeak foi baixado; o
acesso foi pedido no mesmo dia. **O ensaio do preparo no FakeAVCeleb passou.** Por prazo, o teste
externo principal passou a ser o LipSync-A, aberto, com os mesmos critérios
(`EXTERNAL_LIPSYNC_A.md`). Este protocolo fica como teste adicional, se o acesso sair.

## Pergunta e critérios

O escore relativo dos três modelos confirmados, sem treino novo, separa vídeos de lip-sync de
autênticos em pessoas, câmeras e gravações que o projeto nunca viu?

| Verificação (AUROC) | Exigido | Se falhar |
|---|---|---|
| Validade: SyncNet relativo, par certo contra áudio trocado, só autênticos do piloto | limite do ensaio | o teste não começa |
| Principal: escore relativo, autênticos contra lip-sync | limite inferior do IC 95% ≥ 0,60 | não generaliza |
| Áudio de outra pessoa | 0,40 a 0,60 | não generaliza |
| Vídeo de outra pessoa | 0,40 a 0,60 | não generaliza |

Secundária, só se a principal passar: modelo leve menos SyncNet, ambos relativos, com limite
inferior acima de -0,05. Resultados por gerador, tipo de voz, SyncNet absoluto e troca de rosto
são relatados, sem decidir.

## Preparo novo

O código confirmado lê os primeiros 3,2 s. No DeepSpeak há silêncio no início e gravação de webcam,
que pode ter taxa de quadros variável. Todo clipe passa antes por `scripts/normalize_clips.py`:

- Janela de 3,2 s com o maior nível médio de áudio em dB, sem consultar o rótulo. A escala em dB,
  com piso de -50 dB, impede que uma palma pese mais que a fala.
- 25 quadros por segundo constantes e os dois fluxos contados desde o início da gravação, com o
  mesmo comando para reais e falsos.

## Ensaio, com critério fixado antes de rodar

Os 15 modelos de `projected_readout_folds_v1` pontuam de novo as identidades de desenvolvimento
do FakeAVCeleb que não treinaram cada um, agora com o preparo novo. O teste reservado não é lido.

| Verificação | Exigido |
|---|---|
| Escore relativo novo menos o salvo, nos mesmos clipes | limite inferior do IC 95% ≥ -0,05 |
| Áudio e vídeo trocados | 0,40 a 0,60 |

Se falhar, a proposta volta ao autor. O ensaio também mede quanto o SyncNet separa o par certo do
par trocado em autênticos. O limite de validade do piloto é esse valor menos 0,10.

Os modelos leves não são alterados por nenhum desses resultados.

## Resultado do ensaio (Kaggle, 25/12/2026, commit `a498093`)

1.826 clipes, sete excluídos por duração ou rosto ausente, os mesmos do protocolo anterior.

| Verificação | Exigido | Obtido | |
|---|---|---|---|
| Relativo novo (0,7754) menos o salvo (0,7866) | limite inferior ≥ -0,05 | -0,0112 [-0,0221; -0,0003] | passou |
| Áudio trocado | 0,40 a 0,60 | 0,5002 | passou |
| Vídeo trocado | 0,40 a 0,60 | 0,4945 | passou |

- O preparo novo custa cerca de 0,01 de AUROC, no modelo leve e no SyncNet (-0,0118). A perda é
  pequena, mas o intervalo não inclui zero.
- Par certo contra áudio trocado, só autênticos: SyncNet relativo 0,8415 [0,8091; 0,8737]. O limite
  de validade externo é 0,8415 - 0,10 = **0,7415**.
- Nos autênticos, o menor valor do SyncNet fica mais vezes em +1 ou +2 quadros do que em zero. O
  método não corrige atraso, e isso não foi alterado.

Intervalos do ensaio: projetada relativa 0,7754 [0,7540; 0,7959]; SyncNet relativo 0,7922 [0,7693; 0,8153].
A janela mudou de lugar em 64,2% dos clipes.
