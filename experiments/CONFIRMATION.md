# Confirmação no teste reservado

Estado: protocolo aprovado, modelos registrados e teste lido uma única vez em 25/12/2026.
**Confirmado** nas quatro verificações e na comparação secundária. O teste reservado está gasto.

## Pergunta e critérios

O escore relativo do modelo leve separa vídeos falsos de autênticos em identidades que
nunca avaliaram este método? Só se as quatro verificações passarem juntas.

| Verificação (AUROC) | Exigido | No desenvolvimento |
|---|---|---|
| Escore relativo, falsificações reais | limite inferior do IC 95% ≥ 0,70 | 0,7866 [0,7654; 0,8052] |
| Mesmo escore, com áudio de outra pessoa | 0,40 a 0,60 | 0,4806 |
| Mesmo escore, com vídeo de outra pessoa | 0,40 a 0,60 | 0,5058 |
| SyncNet original, distância absoluta (valida o processamento) | 0,75 a 0,90 | 0,8261 |

Se só a última falhar, a execução é inválida e nada se conclui. Se qualquer outra falhar, a
confirmação falhou.

Comparação secundária, avaliada só se a principal passar: o limite inferior da diferença entre
o modelo leve e o SyncNet, ambos com o escore relativo, precisa ficar acima de -0,05. No
desenvolvimento, a diferença foi -0,0173 [-0,0291; -0,0074].

## O que está congelado

- **Treino:** autênticos das 425 identidades de desenvolvimento (treino e validação da
  partição 42), 2.000 passos, sementes de otimização 42, 52 e 62, checkpoint do passo final.
- **Teste:** 75 identidades reservadas. Entram os autênticos e os falsos cujas identidades
  estão todas nesse grupo.
- **Escore:** distância no atraso 0 menos a média com atraso de 6 a 12 quadros nos dois
  sentidos, em vetores normalizados do espaço projetado.
- **Análise:** média das AUROCs das três sementes; intervalo por 2.000 reamostragens das
  identidades de origem, comuns a todas as comparações.
- **Exclusões:** só clipes curtos demais ou sem rosto detectável. Acima de 5%, a execução é inválida.

Tudo está em `config/confirmation_v1.yaml`. Não há limiar de decisão nem calibração.

## Uso único

1. Código testado apenas com dados artificiais e registrado em commit.
2. Treino dos três modelos, sem abrir vídeos do teste. Os hashes vão para
   `config/confirmation_v1_models.json`, em commit.
3. Leitura do teste. O script recusa modelos sem hash registrado e só mostra escores depois
   de gravar todos os resultados.
4. Publicação do resultado, seja qual for.

Uma falha técnica permite repetir com o mesmo código e os mesmos modelos somente se nenhum
escore do teste tiver sido mostrado.

## Limites

- Confirma, no máximo, o método dentro do FakeAVCeleb.
- As 75 identidades já foram avaliadas na v1. Em 24/12/2026, o preparo da v2 recortou a boca
  desses vídeos, mas nenhum modelo da v2 ou posterior os pontuou.
- A sobreposição de pessoas com o pré-treino do SyncNet não foi auditada.
- A troca de áudio ou vídeo pode esconder um viés visual pequeno.
- O intervalo não cobre doadores compartilhados entre falsos.

## Resultado (75 autênticos e 351 falsos, leitura única no commit `44443ac`)

| Verificação (AUROC) | Exigido | Obtido | |
|---|---|---|---|
| Escore relativo, falsificações reais | limite inferior ≥ 0,70 | 0,7756 [0,7311; 0,8197] | passou |
| Áudio de outra pessoa | 0,40 a 0,60 | 0,5113 [0,4516; 0,5757] | passou |
| Vídeo de outra pessoa | 0,40 a 0,60 | 0,4424 [0,3786; 0,5071] | passou |
| SyncNet original, distância absoluta | 0,75 a 0,90 | 0,8012 [0,7594; 0,8422] | passou |

Secundária: modelo leve menos SyncNet, ambos relativos, -0,0006 [-0,0243; 0,0242]. Passou (> -0,05).

Por semente de otimização: 0,7827, 0,7699 e 0,7742.

| AUROC em falsificações reais | Absoluto | Relativo |
|---|---|---|
| Projetada | 0,7799 [0,7343; 0,8253] | 0,7756 [0,7311; 0,8197] |
| Latente | 0,7054 [0,6497; 0,7603] | 0,6232 [0,5604; 0,6866] |
| SyncNet | 0,8012 [0,7594; 0,8422] | 0,7762 [0,7251; 0,8259] |

| Tipo de falsificação | Projetada relativa | SyncNet relativo | SyncNet absoluto |
|---|---|---|---|
| Vídeo e áudio falsos | 0,8768 [0,8214; 0,9262] | 0,8755 [0,8155; 0,9289] | 0,9219 [0,8771; 0,9621] |
| Vídeo falso, áudio real | 0,7206 [0,6776; 0,7677] | 0,7222 [0,6719; 0,7739] | 0,7351 [0,6902; 0,7821] |

Um clipe foi excluído por ser curto demais
(`FakeVideo-FakeAudio/African/women/id02586/00042_id02071_wavtolip.mp4`).

## Leitura

- O modelo leve separa falsos de autênticos em identidades novas, e a separação some quando o
  áudio ou o vídeo vem de outra pessoa.
- Ele empata com o SyncNet no escore relativo. A comparação com o melhor escore do SyncNet, o
  absoluto (0,8012), não fazia parte dos critérios.
- O escore relativo não melhora o absoluto: -0,0043 [-0,0191; 0,0113].
- Vídeo falso com áudio real continua sendo o caso difícil, com limite inferior abaixo de 0,70.
- Vídeo real com áudio falso não foi avaliado. As médias por tipo só fecham com um único clipe
  desse tipo no teste, e ele empata com um autêntico em todos os escores. Pode ser conteúdo
  repetido com outro rótulo; isso não foi verificado. O clipe foi mantido na análise.
- Não há limiar de decisão: a AUROC não informa a taxa de erro em uso.
- Qualquer mudança no método exige agora outro conjunto de teste.

## Controles completos

| AUROC | SyncNet, relativo | SyncNet, absoluto | Projetada, absoluta |
|---|---|---|---|
| Áudio de outra pessoa | 0,4956 [0,4242; 0,5676] | 0,5652 [0,5013; 0,6258] | 0,5492 [0,4915; 0,6044] |
| Vídeo de outra pessoa | 0,4644 [0,3942; 0,5360] | 0,4613 [0,3975; 0,5290] | 0,4513 [0,3900; 0,5102] |

SyncNet absoluto com áudio congelado: 0,7557 [0,7176; 0,7960].
