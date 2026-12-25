# Piloto de alinhamento local com recorte da boca

Estado: executado em 24/12/2026 no Kaggle (notebook privado, versão 2). **Não passou** em um dos critérios.

## Por que

O piloto v2 com distância a um centro global ficou no acaso (24/12/2026, semente 42):
AUROC sintético 0,5326, exigido 0,75; validação real 0,4771. Os atalhos sumiram,
mas o modelo não aprendeu a sincronia.

O piloto de alinhamento local de dezembro **já usava negativos sem mistura**: o eco
da v1 nunca o afetou. O que a v2 acrescenta aqui é o recorte da boca. No quadro
reduzido da v1, a boca media cerca de 21×12 pixels.

## Pergunta e desenho

Trocar o rosto em 112 px pela boca em 112 px melhora o encoder local?

- Uma mudança: o recorte. Passos, lote, taxa, arquitetura, perda e atrasos são os
  de `local_alignment_pilot_v1`, e um teste automático confere isso.
- Dois modelos: sem ajuda externa e guiado pelo SyncNet pré-treinado.
- Três sementes de otimização, na mesma partição por identidade (semente 42).
- Treino só com autênticos. Validação só no passo final. O teste nunca é lido.

A cobertura difere um pouco: a v2 excluiu clipes curtos demais para o contexto
temporal. A comparação com os números antigos é, portanto, aproximada.

## Critérios, fixados antes de rodar (médias das três sementes)

| Verificação | Exigido | Referência anterior |
|---|---|---|
| SyncNet original na validação real (valida o pipeline) | 0,77 a 0,87 | 0,8166 |
| Guiado, deslocamentos de ±240 ms | ≥ 0,75 | 0,7585 com rosto |
| Guiado, com vídeo congelado (atalho de áudio) | ≤ 0,60 | não medido |
| Guiado, falsificações reais | ≥ 0,70 | 0,6543 com rosto |

Se a primeira falhar, o piloto é inválido e nada se conclui. Se só as outras
falharem, o recorte da boca não resolve, e não se gasta GPU em uma campanha maior.
O modelo sem guia é relatado, mas não decide.

## Limites

É desenvolvimento em validação já observada, não confirmação. O SyncNet é dos
autores originais (Chung e Zisserman, 2016), e a sobreposição entre as identidades
do seu pré-treino e o FakeAVCeleb não foi auditada.

## Resultado (349 autênticos de treino; 75 reais e 328 falsos de validação)

| Verificação | Exigido | Obtido | |
|---|---|---|---|
| SyncNet original, validação real | 0,77 a 0,87 | 0,8150 | passou |
| Guiado, ±240 ms | ≥ 0,75 | 0,8697 ± 0,0083 | passou |
| Guiado, vídeo congelado | ≤ 0,60 | 0,5075 | passou |
| Guiado, falsificações reais | ≥ 0,70 | 0,6633 ± 0,0255 | **falhou** |

Sem guia: 0,5008 ± 0,0322 em falsificações reais e 0,5993 ± 0,1011 em ±240 ms.
Leitura secundária do guiado, no espaço projetado: 0,7428 ± 0,0117 em falsificações reais.
O critério foi fixado na leitura principal, e a secundária não o substitui.
SyncNet em ±240 ms: 0,8639. O desvio é entre três sementes de otimização na mesma partição.
