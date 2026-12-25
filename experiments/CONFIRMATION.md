# Confirmação no teste reservado

Estado: protocolo aprovado pelo autor em 25/12/2026; modelos finais treinados e registrados;
**teste ainda não pontuado**.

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
