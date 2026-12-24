# Recuperação científica do SyncTrace

Data: 01/12/2026. Objetivo: identificar a falha, testar uma correção pequena e
decidir se há evidência para uma nova campanha. Não há garantia de recuperar
o desempenho com uma alteração específica.

Primeira etapa executada: ver [diagnóstico e resultados](DIAGNOSTICO_RECUPERACAO_20261201.md).
O comparativo de desenvolvimento em validação encontrou AUROC 0,4363 no
SyncTrace congelado e 0,8166 na referência SyncNet adaptada, sobre os mesmos
407 vídeos. Uma candidata autoral revisada e sua confirmação independente
continuam pendentes; não confundir o resultado da referência com correção do método.

## O que sabemos

- O modelo completo obteve AUROC real 0,4503 ± 0,0268 nas três repetições.
- Na calibração com perturbações sintéticas de validação, os AUROCs foram
  0,6850, 0,7003 e 0,6364. O aprendizado nessa tarefa é limitado e não transfere
  aos deepfakes reais testados.
- Há 350 clipes autênticos de treino por repetição. O modelo completo tem cerca
  de 5 milhões de parâmetros treinados sem representação audiovisual pré-treinada.
- A entrada visual usa 16 quadros em até 3,2 segundos; a extração reduz o quadro
  inteiro a 112×112. A região usada para priorizar atividade é um recorte fixo
  na imagem, não uma boca rastreada.
- O score é distância ao centro normalizado dos autênticos de treino. A perda
  inclui separação sintética em torno de centros de minibatch. A adequação dessa
  geometria ao conjunto real ainda precisa ser demonstrada.

Esses pontos são evidências do funcionamento atual, não causas já comprovadas.
Curvas e calibração foram conferidas nos relatórios YAML/JSON existentes;
`experiments/audits/recovery_initial_diagnostic.json` guarda o extrato local.

## Etapa 1 — provar que o sistema aprende o problema controlado

Usar somente identidades de treino/validação e conservar o teste v1 como histórico.

1. Selecionar um pequeno subconjunto de treino, fixar as perturbações e verificar
   se o modelo consegue separar os exemplos conhecidos. Registrar embeddings,
   variâncias, gradientes, margens satisfeitas e distâncias. Falhar em memorizar
   esse problema controlado exige corrigir implementação/otimização antes de
   discutir generalização. Memorizar não comprova detecção real.
2. Medir separadamente áudio, vídeo e alterações conjuntas, com exemplos visuais
   e auditoria de timestamps. Conferir perda de informação no resize, taxa de
   falha da face, transformações realmente aplicadas, repetição de quadros e
   áudio silencioso. Não aplicar todas as mudanças de uma vez.
3. Comparar o score atual com uma cabeça treinada nos mesmos exemplos sintéticos
   e com uma referência de vizinhos autênticos, mantendo o encoder congelado.
   Escolher configurações somente na validação sintética; isso isola a hipótese
   de falha da distância a um único centro. Nenhum score será invertido em função
   do teste real já visto.

Saída: relatório diagnóstico com uma causa testável e a menor alteração capaz
de corrigi-la. Se não houver evidência, registrar a incerteza.

## Etapa 2 — pilotos independentes para as hipóteses principais

| Hipótese | Experimento controlado | Condição para avançar |
| --- | --- | --- |
| Entrada perde informação labial | Comparar entrada atual com face/boca rastreada; depois comparar densidade temporal maior, preservando timestamps de áudio/vídeo | Alinhamento conferido e ganho consistente na validação controlada, sem atalhos de identidade |
| Perturbações deixam pistas artificiais | Avaliar receitas separadamente e reter uma família de perturbação fora do treino | Ganho em perturbações não vistas, além das receitas memorizadas |
| Distância ao centro é inadequada | Mesmo encoder, mesma partição e diferentes regras de score treinadas/calibradas sem teste | Melhora na validação com controles que descartem colapso dos embeddings |
| Dados autênticos insuficientes para aprender sincronia do zero | Comparar com representação audiovisual pré-treinada documentada, inicialmente congelada | Ganho em identidades de validação distintas e proveniência de pré-treino auditada |

A duração dos pilotos depende do diagnóstico; não repetir os 24 treinos antes
de passar por esses controles. No primeiro piloto, desativar as tarefas auxiliares
de severidade/atribuição para isolar a detecção; reintroduzi-las por ablação se
houver sinal útil. Essa é uma hipótese de experimento, não uma conclusão de que
o decoder prejudicou o modelo v1.

O SAVe é uma referência pertinente por combinar pistas visuais e alinhamento
com representações AV-HuBERT. Isso motiva um controle de pré-treino, sem garantir
que sua adoção resolverá o SyncTrace. Não chamar uma adaptação de reprodução
fiel nem reutilizar números de outra partição como comparação direta.
[Fonte primária](https://arxiv.org/html/2603.25140v1).

## Etapa 3 — confirmação e artigo

Uma mudança motivada pelos resultados v1 é desenvolvimento do método. Antes da
nova campanha, congelar código, sementes, orçamento, critérios de seleção,
partições e análise. Manter os resultados v1 no histórico, inclusive os negativos.

Como os testes v1 já foram observados, a confirmação requer dados independentes
e auditados; refazer as mesmas sementes não torna o teste novamente inédito.
O benchmark externo completo continua pendente. Não prometer superioridade,
generalização ou um limiar arbitrário de AUROC antes de definir o protocolo e
observar a evidência.

O artigo SIVP deve seguir uma das conclusões sustentadas: método revisado com
evidência independente ou estudo de limitações do aprendizado por perturbações.
Treinar com deepfakes reais constitui outra hipótese de supervisão e deve ser
declarado; não pode ser introduzido silenciosamente preservando a alegação de
treino somente em autênticos.
