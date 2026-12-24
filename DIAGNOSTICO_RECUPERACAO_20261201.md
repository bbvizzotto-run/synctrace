# SyncTrace: diagnóstico executado e direção de recuperação

## Resultado principal

Atualização: o encoder local e os pilotos de distilação foram executados em
[RESULTADOS_ALINHAMENTO_LOCAL_20261201.md](RESULTADOS_ALINHAMENTO_LOCAL_20261201.md).
O resultado principal do aluno guiado foi 0,6543 em 2.000 passos e 0,5784 em
8.000, na mesma validação. Os controles posteriores de leitura/modalidade são
identificados separadamente. A investigação ainda não constitui confirmação final.

A primeira etapa do plano foi executada. Há um sinal útil na referência
pré-treinada, mas ainda não há um SyncTrace corrigido nem uma nova avaliação final.

| Modelo congelado / score predefinido | Reais | Falsos | AUROC de validação | EER |
| --- | ---: | ---: | ---: | ---: |
| SyncTrace v1 / distância ao centro autêntico | 75 | 332 | 0,4363 | 0,5600 |
| SyncNet pré-treinado / distância audiovisual em alinhamento nominal | 75 | 332 | 0,8166 | 0,2560 |

Foram conferidos os mesmos **407 caminhos e rótulos** nos dois relatórios, sem
exclusões por falha de face. Fontes e doadores pertencem à validação da semente
42; o avaliador rejeita identidades de treino e teste. Nenhum vídeo do teste
dessa partição foi lido por esses diagnósticos. Não houve ajuste do score,
inversão de sinal ou busca de limiar nesse comparativo.

Isso é desenvolvimento em validação. Os métodos também diferem em arquitetura,
pré-treino, entrada e score: o ganho não pode ser atribuído exclusivamente ao
pré-treino ou a uma correção específica. As identidades usadas no pré-treino do
SyncNet não foram auditadas contra FakeAVCeleb; não apresentar esse comparativo
como garantia de independência das identidades ou generalização externa.

O SyncNet é dos autores originais, não uma contribuição nova do SyncTrace.
Código, licença e pesos foram obtidos das fontes oficiais em diretório isolado.
O exemplo oficial retornou offset 3, distância mínima 5,358 e confiança 10,081,
próximos dos valores documentados 3 / 5,353 / 10,021.
[Fonte oficial](https://github.com/joonson/syncnet_python).

## O que os controles mostraram

1. **Gradientes e aprendizado estão presentes.** Nos 16 exemplos fixos, o
   objetivo original chegou a AUROC 1,00 em modo de treino e 0,9336 em inferência;
   gradientes de áudio, vídeo, fusão e SSM foram finitos e não nulos. Isso afasta
   a hipótese de um bloqueio total de aprendizado, sem provar que toda a
   implementação esteja correta ou que haja generalização.
2. **Só trocar o score não resolveu.** Com o encoder v1 congelado, a validação
   sintética teve AUROC 0,6850 com o centro histórico, 0,6903 com classificador
   linear, 0,6400 com vizinhos e 0,6158 com distância de covariância regularizada.
   Esses últimos probes foram ajustados somente em 64 exemplos de treino, com
   hiperparâmetros fixados antes da validação. Não é uma comparação exaustiva de
   classificadores ou de regularizações.
3. **BatchNorm merece controle, mas não é solução demonstrada.** Em um piloto
   com 64 exemplos fixos de treino, 75 identidades de validação e 400 atualizações,
   as variantes separada/conjunta/fixa terminaram com AUROC sintético de validação
   0,5408 / 0,4805 / 0,5470. A condição conjunta não foi promovida ao padrão.
4. **Há informação temporal nos dados.** Nos 32 autênticos de validação, o
   SyncNet distinguiu alinhamento nominal de deslocamentos de ±240 ms com AUROC
   0,8965 em quadro inteiro e 0,8945 em recorte de face. É uma tarefa diferente
   da pseudofalsificação do SyncTrace, sem evidência de vantagem do recorte neste
   piloto. As duas condições usam a mesma região temporal interior, sem padding
   de embeddings ou mistura de ondas de áudio.

O recorte facial não deve ser apresentado como a correção já encontrada. Na
amostra auditada, a boca tinha mediana aproximada de 21×12 pixels após reduzir
o quadro para 112×112. A hipótese de perda visual ainda exige uma comparação
controlada no modelo que será efetivamente treinado.

## Limites do resultado promissor

Na validação real, o SyncNet atingiu AUROC 0,9557 em FakeVideo-FakeAudio
(120 falsos) e 0,7380 em FakeVideo-RealAudio (212 falsos), ambos contra os mesmos
75 autênticos. Não havia RealVideo-FakeAudio nesse manifesto: não extrapolar
para essa categoria. AP global = 0,9478, com prevalência falsa de 332/407;
interpretá-la junto de AUROC, EER e composição de classes.

O recorte usa caixa mediana do MediaPipe e não o rastreamento S3FD original.
Portanto, trata-se de uma adaptação diagnóstica do SyncNet, não de reprodução
integral de seu pipeline. Pesos e código original não foram incorporados à
licença dos dados nem publicados junto aos vídeos.

## Direção de implementação

A prioridade passa a ser um **objetivo explícito de alinhamento audiovisual
local**, em vez de depender somente da distância de um embedding global a um
centro. Antes de alegar uma melhoria autoral, devemos:

1. Usar a referência pré-treinada como controle e comparar representações de
   áudio e vídeo em janelas temporalmente correspondentes. O pipeline candidato
   deve tratar timestamps e registrar o pré-processamento como parte do método.
2. Testar o encoder leve do SyncTrace com esse objetivo; se necessário, comparar
   distilação de uma referência congelada, declarando os dados e pesos externos.
   Manter orçamento e partições equivalentes para distinguir objetivo, pré-treino
   e arquitetura. Essas são experiências propostas, ainda não executadas.
3. Conferir separadamente falsificações visuais, de áudio e conjuntas. Preservar
   ou acrescentar sinais de artefatos quando a sincronia sozinha for insuficiente;
   não tratar desincronização como sinônimo de toda falsificação audiovisual.
4. Reintroduzir severidade e localização somente depois de haver detecção útil
   na validação; demonstrar o custo e o efeito de cada tarefa por ablação.
5. Congelar a candidata e confirmar em dados independentes, com auditoria de
   identidades e pré-treino. Os testes v1 já observados continuam históricos;
   repeti-los não cria confirmação independente.

O artigo SIVP deve aguardar essa confirmação. O desempenho de uma referência
conhecida não demonstra novidade do SyncTrace, mas fornece um controle positivo
e uma direção de implementação sustentada por dados.

## Artefatos e reprodução

- Instruções: `experiments/RECOVERY_DIAGNOSTICS.md`.
- Evidência compacta pública: `experiments/results/recovery_diagnostics_20261201.json`.
- Relatórios integrais e embeddings: `experiments/reports/recovery_*` (locais).
- Manifesto de validação: `experiments/manifests/recovery_validation_seed42.csv` (local).
- Código: `scripts/diagnose_learning.py`, `scripts/diagnose_pretrained_sync.py`,
  `scripts/evaluate_pretrained_validation.py`, `scripts/evaluate_synctrace_validation.py`.
- A suíte deste trabalho passou com 96 testes. A extensão de baselines do PR #2
  mantém sua própria suíte; essas contagens não devem ser somadas como se fossem
  testes diferentes sem integrar as branches.
