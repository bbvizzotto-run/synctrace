# Synctrace — análise técnica e plano de conclusão

**Data da análise:** 01/12/2026.  
**Repositório:** [bbvizzotto-run/synctrace](https://github.com/bbvizzotto-run/synctrace).  
**Versão local analisada:** `fix/experimental-pipeline-integrity`, commit `7797583147b62f46185b88b21a4d62515dbf2f6e`.  
**Versão remota consultada:** `main`, commit `88c2de05ac8699d2b0653882c52b280866d505ee`.

## 1. Parecer

O Synctrace tem uma implementação funcional de pesquisa: carregamento de vídeos, geração de pseudo-falsificações, treinamento contrastivo, calibração, avaliação por manifesto, atribuição, exportação ONNX/INT8 e demonstração web. Entretanto, **a conclusão científica e a consolidação no repositório ainda estão pendentes**.

Os bloqueios principais são: correções locais ainda não publicadas; erro confirmado de Average Precision em escores empatados; ausência de relatórios finais sobre vídeos reais/falsos; campanha incompleta de sementes, ablações e baselines; e divergências entre código, protocolo e manuscrito. Há um treinamento FP32 completo aproveitável como candidato à avaliação, sem evidência suficiente para qualificá-lo como modelo final.

A análise original registrou ajustes e critérios de aceite sem alterar a implementação. O andamento posterior das correções e dos experimentos está registrado na seção 8.

### Afiliação e estratégia de publicação — atualização de 01/12/2026

O mantenedor confirmou vínculo com a **Universidade Federal do Pampa (UNIPAMPA), Brasil**. A equipe da SKKU forneceu os dados utilizados; isso não constitui afiliação do autor à SKKU. Registrar as citações oficiais dos datasets e os agradecimentos pelo fornecimento conforme a contribuição efetiva. O PDF atual ainda apresenta `Independent Research` e `user@example.com`; ambos precisam ser corrigidos no documento-fonte antes da submissão, com unidade/campus e contato reais.

A MTAP era o destino original, mas o mantenedor já tem outro trabalho previsto para esse periódico e deseja um alvo diferente para o Synctrace. A publicação por assinatura sem APC atende ao requisito de custo.

**Novo alvo confirmado pelo mantenedor:** *Signal, Image and Video Processing* (SIVP), Springer. O escopo inclui processamento multimídia, sinais e vídeo; considero compatível o foco em detecção audiovisual e explicação de inconsistências, sujeito à demonstração experimental. A revista confirma publicação por assinatura sem APC. Fontes: [escopo](https://link.springer.com/journal/11760/aims-and-scope) e [modalidades/custos](https://link.springer.com/journal/11760/how-to-publish-with-us), consultados em 01/12/2026.

Para essa opção, preparar uma apresentação concisa da contribuição metodológica e dos resultados, com código e detalhes adicionais em material suplementar. As [instruções de submissão](https://link.springer.com/journal/11760/submission-guidelines) pedem LaTeX `sn-jnl` e até dez páginas em duas colunas, excluindo referências. A página de escopo apresenta um limite mais restritivo, incluindo referências; esclarecer essa divergência antes de finalizar a diagramação ou adotar o limite mais restritivo. O texto de escopo também direciona contribuições centradas em implementação de tempo real à *Journal of Real-Time Image Processing*; portanto, não fundamentar o enquadramento na promessa de tempo real ainda não demonstrada.

Financiamento opcional de acesso aberto: consultar a elegibilidade institucional e individual no [acordo CAPES–Springer](https://www.springernature.com/gp/open-science/oa-agreements/brazil/capes). A rota recomendada sem APC por assinatura não depende da aprovação dessa cobertura.

## 2. Comparação entre a pasta local e o GitHub

As referências remotas foram consultadas diretamente no GitHub; a comparação não depende apenas do `origin/main` armazenado localmente.

| Item | Estado confirmado |
|---|---|
| Branch remota padrão | `main`, em `88c2de0` |
| Branch local de trabalho | `fix/experimental-pipeline-integrity`, em `7797583` |
| Divergência | 9 commits exclusivamente locais; nenhum exclusivamente remoto em relação ao `main` consultado |
| Dimensão da diferença | 50 arquivos, 2.913 inserções e 652 exclusões entre `origin/main` e `HEAD` |
| Arquivos rastreados com alterações pendentes | Nenhum no início da análise |
| Arquivos não rastreados | Dados em `FakeAV/`, patches, configurações, logs, auditoria e relatórios de treinamento |
| Branch de correções no remoto | Não encontrada; a consulta retornou somente `main` |
| Pull requests | A consulta não retornou PRs |
| Releases | A consulta não retornou releases |
| CI remoto mais recente consultado | Sucesso em `88c2de0`; não valida os nove commits locais |

Fontes remotas: [branches](https://github.com/bbvizzotto-run/synctrace/branches), [pull requests](https://github.com/bbvizzotto-run/synctrace/pulls), [releases](https://github.com/bbvizzotto-run/synctrace/releases) e [execução de CI consultada](https://github.com/bbvizzotto-run/synctrace/actions/runs/33787665000).

### Commits que precisam entrar na revisão de integração

| Commit | Conteúdo |
|---|---|
| `eb396ea` | Pipeline experimental calibrado e reprodutível |
| `8ca56e3` | Layout FakeAVCeleb v1.2 e subconjuntos piloto |
| `861a8d2` | Alinhamento de detecção calibrada e treinamento de severidade |
| `73c76ea` | Metodologia de manifold de sincronismo autêntico |
| `8e9834e` | Correção dos logits treináveis do SAE |
| `8c97a72` | Separação dos objetivos de explicação e detecção |
| `9533e33` | Congelamento da configuração detection v3 |
| `179e0d6` | Proteções contra divergência numérica |
| `7797583` | Configuração detection v3 em FP32 |

**Ação:** revisar e publicar a branch por PR após corrigir os bloqueios de software. Selecionar explicitamente os arquivos a versionar. `FakeAV/` não está protegido pelo `.gitignore` atual; um `git add .` pode incluir dados do benchmark. Preservar esses dados localmente e estabelecer regras de exclusão antes da integração.

## 3. Evidências locais e verificações realizadas

| Verificação | Resultado |
|---|---|
| `venv/bin/ruff check src tests scripts` | Aprovado |
| `venv/bin/python -m pip check` | Sem dependências declaradas quebradas |
| Coleta de testes | 53 testes coletados |
| Testes sem os três casos HTTP com `TestClient` | 50 aprovados; 3 desmarcados; 2 avisos de depreciação de Protobuf |
| Suíte integral | Não concluída: bloqueio em `test_app_analyze` |
| Isolamento de `test_app_analyze` | Timeout de 20 s; stack em `TestClient.__enter__` / portal AnyIO, antes da chamada ao endpoint |
| Smoke de treinamento em CPU, uma época | Concluído; perda final finita, aproximadamente 1,7567; resultado exclusivamente sintético |
| Checkpoint FP32 da semente 42 | Carregado em CPU; pesos finitos; época selecionada 4 |
| Manifesto gerado a partir desse checkpoint | 75 vídeos reais, 354 falsos, 75 identidades de teste |
| Inferência em um clipe real | Concluída com entradas `(1,80,320)` e `(1,16,3,112,112)` e embedding finito |
| Exportação e execução ONNX/INT8 | Testes existentes aprovados no modelo reduzido usado pela suíte |
| GPU no ambiente desta análise | `torch.cuda.is_available()` retornou `False`; os relatórios históricos registram RTX 5070 Ti |

Comandos principais executados:

```bash
venv/bin/ruff check src tests scripts
venv/bin/python -m pip check
PYTHONPATH=. venv/bin/python -m pytest tests/ --collect-only -q
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. \
  venv/bin/python -m pytest tests/ -q \
  -k 'not test_app_analyze and not test_app_rejects_bad_extension and not test_index_html'
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. \
  venv/bin/python -m src.engine.train \
  --config config/train.yaml --epochs 1 --device cpu
```

O manifesto de diagnóstico foi escrito em `/tmp/synctrace-audit-seed42-manifest.csv`. A geração do manifesto e uma inferência não substituem a avaliação completa. Os testes HTTP restantes também não devem ser contados como aprovados. A causa do bloqueio pode envolver o ambiente ou as dependências assíncronas; ainda não foi determinada.

### Estado dos dados e experimentos

- **Informação complementar do mantenedor, em 01/12/2026:** a equipe da Coreia forneceu um arquivo `FakeAVCeleb_v1.2.zip` de aproximadamente 6 GB, disponível para utilização se necessário. O ZIP não foi localizado dentro do workspace nesta verificação; seu conteúdo e sua correspondência com a extração existente ainda não foram conferidos.
- Foram encontrados 21.544 arquivos MP4 em `FakeAV/`, além de `FakeAV/FakeAVCeleb_v1.2/meta_data.csv`. Isso comprova presença local, sem constituir auditoria integral de integridade ou comprovação das condições de acesso.
- O treinamento FP32 completo registra 350 clipes/identidades de treino, 75 de validação e 75 de teste, 50 épocas e somente a semente 42.
- O relatório `experiments/training_synctrace_detectionv3_fp32_fakeavceleb_seed42.yaml` registra AUROC de calibração **0,61796**, balanced accuracy **0,62000** e escores médios real/pseudo de **0,57601 / 0,72282**. São métricas de validação contra pseudo-falsificações, não resultados de detecção sobre os 354 vídeos falsos do manifesto.
- A execução anterior com mixed precision, registrada em `experiments/training_synctrace_detectionv3_fakeavceleb_seed42.yaml`, apresenta perda de validação `NaN` nas épocas 12–50. A execução FP32 não apresenta esse problema nas perdas de validação registradas.
- A auditoria existente de pseudo-falsificações cobre somente 15 amostras da validação, semente 42: efetividade 1,0, MAE de rótulo 0 e nenhum fallback. Ainda não representa uma auditoria de toda a campanha.
- Não foram encontrados `experiments/reports/`, resultados finais das sementes 52/62, resultados de baselines ou dados utilizáveis do segundo benchmark nos diretórios inspecionados.

### Aproveitamento do ZIP fornecido pela equipe da Coreia

O arquivo pode servir como fonte para conferir ou recuperar a extração atual. Como o loader já reconhece `FakeAV/FakeAVCeleb_v1.2` e foi possível gerar um manifesto válido, não há necessidade demonstrada de extrair novamente o dataset inteiro.

Quando o caminho do ZIP estiver disponível, registrar origem e SHA-256, verificar a integridade do arquivo e comparar a lista de entradas e o `meta_data.csv` com a extração existente. Se houver diferenças ou arquivos ausentes, extrair em um diretório separado e comparar antes de substituir qualquer dado. Preservar os manifests e splits dos experimentos; uma alteração no conjunto de arquivos deve ser registrada na proveniência. Manter o ZIP fora do versionamento Git.

O recebimento desse pacote atualiza a disponibilidade informada de FakeAVCeleb, mas não resolve as pendências de avaliação, sementes adicionais, baselines ou acesso ao segundo benchmark.

## 4. Ajustes necessários, por prioridade

**P0:** impede confiar nos resultados finais ou consolidar a versão.  
**P1:** necessário antes da conclusão científica ou da entrega da demonstração.  
**P2:** organização e manutenção para uma entrega reproduzível.

### A01 — P0 — Corrigir Average Precision com escores empatados

**Evidência:** `src/engine/benchmark.py:128`. A função concatena positivos antes de negativos e calcula precisão por posição após ordenação, sem agrupar limiares empatados.

Reprodução confirmada:

```python
average_precision([torch.tensor([0.5])], [torch.tensor([0.5])])
# Resultado atual: 1.0
```

Com um positivo e um negativo indistinguíveis, a AP por limiares deve ser 0,5. O comportamento atual pode inflar AP de detecção e de atribuição. Os testes atuais verificam monotonicidade, mas não esse caso.

**Ajuste:** calcular a curva precisão–recall agrupando escores iguais; testar empates totais, parciais e invariância à ordem. Verificar também o consumo de memória: AUROC e EER criam matrizes de comparações/limiares, enquanto a calibração também usa comparações quadráticas. Preferir algoritmos baseados em ordenação para conjuntos maiores.

**Aceite:** AP 0,5 no exemplo; resultados invariantes a permutações; concordância com uma implementação de referência em casos conhecidos. Regerar métricas afetadas após a correção.

### A02 — P0 — Concluir avaliação real e integrar a versão correta

**Evidência:** nove commits locais não publicados; relatórios disponíveis são de treinamento/calibração; não há relatório final do manifesto real/falso.

**Ajuste:** preservar o checkpoint FP32 da semente 42 e avaliar os 429 vídeos elegíveis após corrigir A01. Manter o limiar de validação e o centróide de treino. Registrar versão do avaliador e versão de treinamento separadamente, pois o avaliador terá um novo commit.

**Aceite:** relatório com AUROC, AP, EER, sensibilidade, especificidade, balanced accuracy, contagens e predições por clipe; hashes dos artefatos; revisão por PR dos ajustes locais e novos. Não escolher arquitetura ou hiperparâmetros com base no teste final.

### A03 — P1 — Congelar um protocolo consistente antes das demais sementes

**Evidência:** `experiments/PROTOCOL.md:44` e o README dizem seleção pela perda total de validação; `src/engine/train.py:389` e as configurações atuais usam `val_contrastive_loss`. Essa perda inclui os componentes contrastivos/manifold/compactação e exclui as perdas de severidade e atribuição.

**Ajuste:** documentar o critério efetivamente escolhido, a justificativa e a configuração canônica. Registrar a troca para FP32 e o motivo numérico. Usar o mesmo protocolo nas sementes 42/52/62 e nas ablações comparáveis. As configurações `campaign.yaml`, `campaign_local.yaml` e `campaign_detectionv3_fp32.yaml` precisam ter papéis explícitos.

**Aceite:** documentação, YAML, checkpoints e manuscrito concordam sobre seleção, precisão numérica, janela de 3,2 s e orçamento. Resultados de protocolos diferentes permanecem identificados separadamente.

### A04 — P1 — Executar sementes, ablações e baselines que sustentam as conclusões

**Evidência:** apenas semente 42 nos relatórios locais; `experiments/baseline_contract.yaml` descreve saídas esperadas, sem implementações/resultados dos três comparadores no código rastreado. O contrato ainda pede uma janela de áudio de 8 s, divergindo dos 3,2 s do protocolo atual.

**Ajuste:** preparar adaptadores e execuções dos baselines, ou reduzir explicitamente o escopo de comparação do artigo. Executar `full`, `fixed_severity`, `no_mamba`, `dense_attention` e `no_sae` com sementes e entradas comparáveis. Corrigir a janela no contrato de baselines.

O SAE recebe `anomaly_direction.detach()` no treino. Assim, a ablação `no_sae` mede principalmente a retirada do explicador; não sustenta, por si, uma alegação de que o SAE melhora a representação de detecção.

**Aceite:** relatórios por método/semente, mesmos splits por semente, mesmo orçamento e hardware, médias/desvios/IC95% e interpretação compatível com o objetivo de cada ablação. As listas `seeds` e `ablations` do YAML não são executadas automaticamente pelo CLI atual: é necessário um orquestrador ou roteiro explícito.

### A05 — P1 — Implementar avaliação entre datasets e validar o segundo loader

**Evidência:** `src/engine/evaluate.py:65` aceita somente identidades pertencentes ao teste do checkpoint; identidades novas de outro dataset são rejeitadas. Além disso, a avaliação reconstrói os loaders usando a configuração do checkpoint. O loader AV-LipSync-TIMIT presume `TIMIT/<speaker_id>.mp4` e usa o nome inteiro do arquivo como identidade.

**Ajuste:** criar modos explícitos de avaliação dentro da base e entre bases. No segundo, manter modelo, centróide e limiar da origem, verificar ausência de sobreposição de pessoas e admitir identidades novas auditadas. Confirmar o layout e a regra real de identificação do segundo dataset; não presumir que cada arquivo é uma pessoa distinta.

**Aceite:** avaliação externa executável sem afrouxar a proteção da avaliação interna; dados e manifestos válidos do segundo benchmark, ou remoção formal dessa promessa do escopo e do artigo.

### A06 — P1 — Alinhar explicação exibida, explicação avaliada e ground truth

**Evidência:** `src/engine/evaluate.py:159` mede os logits do `AttributionDecoder`, enquanto a demo usa os mapas Grad-CAM de `SpatiotemporalAttributionEngine.attribution_map`. Esse método armazena o decoder, mas não utiliza seus logits para gerar os mapas. Além disso, `src/data/dataset.py:261` marca todas as quatro bandas de áudio em todos os frames quando há manipulação sonora.

**Impacto:** métricas boas do decoder não demonstram qualidade dos mapas exibidos na demo; o GT de áudio não permite demonstrar localização de uma banda específica. O delta do decoder também é calculado em relação ao centróide do batch no `forward`, não ao centróide fixo do checkpoint.

**Ajuste:** avaliar separadamente decoder e Grad-CAM, com nomes e alvos claros. Para Grad-CAM, usar o mesmo centróide fixo da detecção e medir IoU espacial contra `visual_gt`. Para alegações espectrais, implementar perturbações/GT específicos por banda ou limitar a afirmação à identificação da modalidade afetada. Definir e testar uma referência consistente para o decoder.

**Aceite:** toda métrica identifica qual explicação mede; os mapas efetivamente entregues têm avaliação correspondente; a alegação de localização espectral corresponde ao GT disponível.

### A07 — P1 — Tornar exportação e validação de INT8 critérios de entrega

**Evidência:** `src/export/export_onnx.py:321` apenas imprime o resultado de `--verify`; uma equivalência falsa não produz falha explícita. A verificação compara o FP32, mesmo quando `--quantize` é usado. O indicador `equivalent` não exige proximidade do embedding; a similaridade é apenas reportada.

Os testes existentes comprovam exportação, equivalência FP32 e execução INT8 de um modelo reduzido. Não medem a perda de qualidade do checkpoint final quantizado. A CLI atual preserva a atenção esparsa (`export_mode=False`); os comentários sobre substituição por atenção densa e batch dinâmico estão desatualizados.

**Ajuste:** falhar o comando quando a verificação obrigatória falhar; verificar todos os outputs relevantes; avaliar FP32/INT8 em entradas representativas e medir alteração de escores/vereditos e métricas. Incluir configuração de pré-processamento, versão e hashes no sidecar. Documentar batch estático igual a 1.

**Aceite:** exportação do checkpoint final reproduzível; política explícita de tolerância numérica e degradação de qualidade; teste que detecta divergência; metadados vinculados ao modelo correto.

### A08 — P1 — Corrigir medições e promessas de eficiência

**Evidência:** `src/encoder/sync_encoder.py:213` usa uma estimativa aproximada com constantes e contabiliza um termo Mamba mesmo quando `num_mamba_blocks=0`, por usar `max(1, ...)`. A estimativa não contempla adequadamente a mudança de atenção esparsa para densa. O smoke de benchmark também imprime FLOPs a partir de uma constante.

No checkpoint FP32 inspecionado, o CML completo tem **5.013.729 parâmetros**, excluindo o decoder; o PDF ainda apresenta aproximadamente 1,30 milhão. A implementação da atenção seleciona queries, mas mantém todos os tokens como keys/values, divergindo da descrição do PDF de atenção apenas no subconjunto e economia proporcional a `alpha²`.

**Ajuste:** medir ou calcular operações por módulo/configuração, declarar MACs versus FLOPs e definir quais componentes entram na contagem. Medir separadamente pré-processamento, inferência, explicação e tempo total em hardware identificado. Atualizar a descrição da atenção e remover vantagens não medidas.

**Aceite:** tabelas comparáveis para modelo completo, ablações e baselines; parâmetros recalculados; FLOPs sensíveis à arquitetura; mediana/p95 medidos; afirmação de tempo real sustentada por um orçamento de latência explícito.

### A09 — P1 — Fortalecer proveniência e agregação dos resultados

**Evidência:** `scripts/summarize_campaign.py:50` verifica sementes distintas e igualdade de três campos, mas não exige sementes exatamente 42/52/62, mesmo dataset, status válido ou hardware comparável. Campos ausentes podem concordar entre si. O relatório de avaliação não incorpora o runtime completo do checkpoint/avaliador. A serialização permite `NaN` e o agregador descarta valores não finitos por métrica.

Os relatórios históricos registram `git_dirty: true`. Isso pode refletir apenas arquivos não rastreados; não prova alteração do código, mas deixa a versão exata sem demonstração suficiente.

**Ajuste:** validar esquema e compatibilidade dos relatórios; registrar dataset, variante, escopo da avaliação, commit do avaliador, hash do checkpoint, dependências e hardware. Representar indisponibilidade por `null` e motivo, com JSON estrito. Rejeitar ausência de métricas primárias e explicitar `n` em cada estatística. Arquivar configurações/manifestações sem redistribuir dados restritos.

**Aceite:** agregações incompatíveis são recusadas; nenhuma tabela final trata uma ou duas observações como três; os artefatos permitem rastrear treinamento e avaliação.

### A10 — P1 — Resolver a validação HTTP e os gatilhos do CI

**Evidência:** bloqueio reproduzido em `tests/test_demo.py::test_app_analyze`, na inicialização do portal AnyIO. Os três casos HTTP ficaram fora da execução de 50 testes. O CI remoto aprovado corresponde ao código antigo. Em `.github/workflows/ci.yml:6`, o push filtra somente `main`, embora um job exija uma tag `v*`; sem gatilho para tags, esse job não é alcançado por um push de tag.

**Ajuste:** reproduzir o bloqueio com o ambiente assíncrono fixado e um caso mínimo; corrigir a causa no ambiente ou nos testes. Acrescentar timeout de job/teste e gatilho de tags, se esse smoke de release for mantido. Incluir `scripts/` no lint do CI. No workflow manual, passar entradas JSON por variáveis de ambiente e validá-las, em vez de interpolá-las diretamente no código Python.

**Aceite:** 53 testes executados integralmente no ambiente suportado; CI da nova versão aprovado; job de release acionável; entradas da grade validadas.

### A11 — P1 — Corrigir os contratos da demonstração

**Evidência:** `src/demo/inference.py:158` calcula o índice máximo no eixo de 320 bins temporais do mel e o retorna como `top_suspicious_frame`, embora existam 16 frames. Esse valor é um proxy de energia, sem validação como atribuição de suspeita. O backend PyTorch não retorna `inference_time_ms`; o HTML usa o tempo de pré-processamento como fallback para a coluna “Inference”. O limite de 100 MB só é checado depois de copiar todo o upload para disco.

**Ajuste:** remover o frame suspeito ou mapear corretamente o tempo e identificar o proxy; medir inferência e explicação no backend PyTorch; padronizar campos de resposta. Aplicar limite durante leitura/cópia e evitar inferência bloqueante no event loop; validar concorrência, pois o motor mantém estado de hooks/ativações compartilhado. A demo deve consumir o pré-processamento registrado no modelo, ou rejeitar configurações fora do contrato fixo.

**Aceite:** índices dentro de 0–15 quando presentes; latências nomeadas corretamente; upload limitado antes da cópia integral; respostas e mapas consistentes sob requisições concorrentes.

### A12 — P2 — Unificar pré-processamento e ambiente reproduzível

**Evidência:** `src/engine/train.py:50` não propaga `model.frame_size` ao dataset, que usa o tamanho padrão de 112; avaliação usa o tamanho configurado e demo/exportação têm dimensões fixas. `src/data/dataloaders.py:182` continua decodificando até o fim do vídeo depois de coletar a janela necessária. `requirements*.txt` deixa várias versões abertas; o ambiente analisado usa Python 3.12.14, Torch 2.14.0 e Torchaudio 2.11.0, enquanto o workflow manual fixa outra combinação.

**Ajuste:** compartilhar um contrato validado de pré-processamento, propagar dimensões ou restringir explicitamente as opções suportadas; interromper a extração após o último frame requerido; registrar dependências exatas de uma execução aprovada e preparar perfis CPU/CUDA reproduzíveis. O `pip check` aprovado não substitui compatibilidade funcional da pilha multimídia.

**Aceite:** o mesmo clipe produz tensores equivalentes em treino sem aumento, avaliação e demo; configurações incompatíveis falham cedo; instalação limpa reproduz os testes.

### A13 — P1/P2 — Atualizar manuscrito, checklist e condições de distribuição

**Evidência:** o PDF ainda contém a perda triplet com sinal inverso ao código (`d_neg - d_pos`), objetivo antigo sem os termos de manifold/compactação, 32 testes, 1,30 M parâmetros, aproximadamente 14 ms e tabelas de warm-start. `paper/README.md` já alerta para parte disso, mas também registra uma contagem antiga de 37 testes. `experiments/experimental_campaign_audit.md` descreve o estado de agosto, anterior ao loader/treinamento atual. O `todo.md` ainda mistura acesso pendente com tarefas antigas marcadas como concluídas.

O repositório não tem arquivo `LICENSE` rastreado e a API do GitHub retorna licença não identificada. A escolha da licença do código cabe ao mantenedor; não deve ser inferida a partir das licenças dos datasets ou das dependências.

**Ajuste:** atualizar o documento-fonte externo do artigo e substituir o PDF; separar histórico e estado atual nos documentos; revisar o checklist com evidências de aceite. Definir licença do código, instruções de citação e política de distribuição de pesos, relatórios e dados conforme as permissões efetivas.

**Aceite:** artigo e README descrevem a implementação entregue e resultados verificados; nenhuma tabela sintética aparece como benchmark final; documentação de instalação, licença e acesso aos artefatos está completa.

## 5. Sequência recomendada para concluir

| Etapa | Trabalho | Dependência | Entrega verificável |
|---|---|---|---|
| 1 | Preservar experimentos e excluir dados/temporários do versionamento | Nenhuma | Inventário, hashes e política de artefatos |
| 2 | Corrigir AP e fechar validação HTTP/CI | Etapa 1 | Suíte integral aprovada e correção de métricas revisada |
| 3 | Alinhar protocolo, explicações e configuração canônica | Etapa 2 | Protocolo congelado com limites explícitos |
| 4 | Publicar a branch para revisão | Etapas 2–3 | PR com os nove commits e correções adicionais |
| 5 | Avaliar checkpoint FP32 seed 42 nos dados reais/falsos | Etapas 2–3 | Relatório dos 75 reais / 354 falsos elegíveis |
| 6 | Executar sementes 52/62 e demais variantes | Protocolo aprovado | Relatórios por semente e variante |
| 7 | Executar baselines e avaliação externa prevista | Dados e adaptadores validados | Comparações e análise de generalização |
| 8 | Medir eficiência, exportar modelo final e validar demo | Modelo e protocolo finais | ONNX/INT8, sidecars, qualidade e latências medidas |
| 9 | Atualizar artigo e documentação; fechar versão | Evidências anteriores | PDF final, tabelas, instruções e release identificada |

Se a avaliação externa ou os três baselines forem retirados do escopo, registrar essa decisão antes de fechar o artigo e adequar as conclusões. Não atribuir percentuais de conclusão sem critérios mensuráveis.

### Comandos já existentes para a próxima avaliação

Executar **após A01 e o congelamento do protocolo**. Os caminhos abaixo correspondem ao checkpoint realmente encontrado, não ao exemplo genérico `synctrace_official_v3` do README.

```bash
PYTHONPATH=. venv/bin/python scripts/build_fakeavceleb_manifest.py \
  --data-root ./FakeAV \
  --checkpoint experiments/checkpoints/synctrace_detectionv3_fp32/best_seed42.pt \
  --output experiments/manifests/fakeavceleb_detectionv3_fp32_seed42.csv

PYTHONPATH=. venv/bin/python -m src.engine.evaluate \
  --config config/campaign_detectionv3_fp32.yaml \
  --data-root ./FakeAV \
  --test-manifest experiments/manifests/fakeavceleb_detectionv3_fp32_seed42.csv \
  --checkpoint experiments/checkpoints/synctrace_detectionv3_fp32/best_seed42.pt \
  --seed 42 --device cpu \
  --output experiments/reports/fakeavceleb_detectionv3_fp32_seed42.json
```

CPU permite avaliação funcional no ambiente inspecionado. Para uma tabela de eficiência comparável em GPU, executar no hardware definido pelo protocolo e registrar o dispositivo. Não misturar os números de latência de CPU e GPU.

## 6. Checklist de encerramento

- [ ] Correções locais revisadas e disponíveis no GitHub, com CI da nova versão aprovado.
- [ ] AP corrigida e validada em empates; métricas finais geradas pela versão corrigida.
- [ ] Suíte integral executada, incluindo os três testes HTTP.
- [ ] Configuração, seleção de checkpoint, precisão numérica e pré-processamento congelados.
- [ ] Treinos finitos e avaliações reais das sementes 42, 52 e 62, ou escopo menor explicitamente justificado.
- [ ] Manifestos, splits, hashes e predições por clipe arquivados de forma permitida.
- [ ] Ablações e baselines concluídos conforme o escopo final.
- [ ] Avaliação externa concluída, ou promessa retirada do artigo.
- [ ] Explicações exibidas avaliadas; limites da supervisão de áudio documentados.
- [ ] Parâmetros, FLOPs e latências recalculados com hardware e componentes identificados.
- [ ] FP32 e INT8 do checkpoint final validados em qualidade e execução.
- [ ] Demo com contratos, latências, upload e concorrência verificados.
- [ ] Manuscrito atualizado, incluindo equações, arquitetura, tabelas e limitações.
- [ ] README, protocolo, auditoria histórica e `todo.md` reconciliados.
- [ ] Licença e política de distribuição definidas pelo mantenedor; entrega final identificada por versão/commit.

## 7. Limites desta análise

Esta revisão combina leitura do código/documentação, consulta ao GitHub, inspeção de relatórios/checkpoint e verificações locais. Não executou a avaliação completa dos 429 vídeos, novos treinamentos, baselines, uma auditoria de licença ou benchmarks de latência no hardware original. A fonte editável do manuscrito está fora do repositório e não foi acessada. Os achados de código confirmados estão separados de pendências experimentais e de limitações do ambiente.

## 8. Implementação das correções — 01/12/2026

O mantenedor confirmou a SIVP como alvo e autorizou resolver as pendências antes
da redação do artigo. A fonte LaTeX será baixada do Prism; o AV-LipSync-TIMIT
completo não está disponível. O ZIP FakeAVCeleb será transferido para
`data/raw/FakeAVCeleb_v1.2.zip`; a extração atual permite continuar sem aguardar.

### Entregas verificadas

- AP corrigida em empates; AUROC, EER e calibração por ordenação sem matrizes quadráticas.
- Pré-processamento compartilhado e tamanho de frame propagado ao treino.
- Manifesto consolidado por arquivo, com união das identidades e métodos ambíguos preservados. Corrigida a contagem de 354 metadados falsos para **352 vídeos falsos únicos** na semente histórica 42.
- Proteção de dados/arquivos temporários no `.gitignore`.
- JSON estrito, hashes de código/checkpoint/manifesto e validação de agregações.
- Gatilhos de tags do CI, timeout dos jobs e entradas da grade via variáveis de ambiente.
- Limite de upload durante cópia, limpeza de temporários, execução em worker e serialização do Grad-CAM; removido o índice de mel apresentado como frame suspeito.
- Tempos de inferência e explicação separados; explicações Grad-CAM avaliadas separadamente do decoder.
- Correção adicional: nas receitas conjuntas, somente frames com pixels visuais alterados recebem GT visual. Clipping do detector e do decoder passou a ser independente para preservar a separação dos objetivos.
- Exportação preserva atenção esparsa, usa opset 18, verifica todos os outputs e testa FP32/INT8 separadamente; falhas numéricas reprovam a CLI. Sidecars registram hashes e pré-processamento.
- **77 testes passaram integralmente**, incluindo HTTP, exportação e INT8. O TestClient funciona fora do sandbox; o bloqueio anterior decorre do isolamento local.
- Piloto de uma época/12 identidades na RTX 5070 Ti aprovado, com perda finita, em diretório separado (`synctrace_sivp_v1_pilot12`).
- Ambiente registrado em `experiments/environment_sivp_20261201.json`; é um snapshot validado, não um lockfile portátil.

### Resultado histórico real e exportação

Checkpoint `synctrace_detectionv3_fp32/best_seed42.pt`, 75 reais / 352 falsos:

| Medida | PyTorch | FP32 ONNX | INT8 ONNX |
|---|---:|---:|---:|
| AUROC | 0,520436 | 0,520436 | 0,520208 |
| AP | 0,843808 | 0,843808 | 0,843566 |
| EER | 0,506667 | 0,506667 | 0,502841 |
| Divergência de vereditos contra PyTorch | — | 0% | 0,4684% |

A AP deve ser interpretada com a prevalência elevada de falsos (352/427,
aproximadamente 82,44%); não demonstra boa discriminação isoladamente. A AUROC
é próxima do acaso. A quantização preserva esse comportamento, sem transformá-lo
em um detector competitivo. A comparação de exportação passou nos limites
previamente definidos pelo script: queda máxima de AUROC de 0,01 e divergência
de decisões de 1%. O erro máximo de escore INT8 nos dados reais foi 0,077805;
os testes numéricos sintéticos não devem ser usados como garantia universal
de erro absoluto nas entradas reais.

Arquivos locais: `experiments/reports/fakeavceleb_detectionv3_fp32_seed42.json`
e `experiments/reports/detectionv3_export_quality_seed42.json`. Esses resultados
são de desenvolvimento, preservados como evidência negativa; não misturar com
a nova campanha. A revisão visual de GT muda a avaliação de localização; os
valores de localização desse primeiro relatório serão regenerados pelo novo
avaliador e não devem ser transportados para o artigo.

### Nova campanha e pendências restantes

A configuração `config/campaign_sivp_v1.yaml` congela o orçamento e os
hiperparâmetros FP32 anteriores, incorporando as correções de GT e clipping.
A metodologia é `synctrace_visual_gt_v3`. **Os três treinos devem ser novos**,
sem reaproveitar a semente 42 histórica no agregado. Não houve busca de
hiperparâmetros guiada pelo teste; a alteração tem motivação em erros de código
cobertos por testes de regressão.

O orquestrador `scripts/run_campaign.py` gera quinze execuções (três sementes
vezes modelo completo/quatro ablações), preserva saídas existentes e avalia
cada variante com a configuração de seu checkpoint. O roteiro
`scripts/run_sivp_campaign.sh` executa a matriz e as agregações. A execução e
a conclusão devem ser confirmadas pelos logs e relatórios, não pela mera
existência do plano.

Permanecem pendentes: conclusão da campanha; comparadores de referência
implementados e avaliados; segundo benchmark e modo externo auditado; contagem
total de FLOPs além dos operadores suportados pelo profiler; licença do
código; revisão/integracão remota; fonte LaTeX e redação do artigo com os
resultados efetivamente obtidos. As alegações espectrais foram limitadas ao
GT disponível, em vez de apresentar os quatro canais idênticos como validação
de localização de frequência.

### Execução iniciada e integração

As correções foram publicadas na branch `fix/experimental-pipeline-integrity`,
com [PR #1 em rascunho](https://github.com/bbvizzotto-run/synctrace/pull/1).
O CI do commit `3c44772` passou. Uma regressão adicional em CUDA identificou
índices de GPU usados sobre o GT temporal em CPU no Grad-CAM; o GT passou a
ser transferido para o dispositivo da saliência, com teste parametrizado CPU/
CUDA. A suíte passou com **77 testes** e a avaliação integral do piloto na GPU
gerou o relatório estrito com sucesso.

A matriz de quinze execuções foi iniciada na sessão tmux
`synctrace-sivp-20261201`, com log em `experiments/logs/sivp_campaign.log`.
O primeiro treino conserva o commit de início e os hashes originais; a correção
posterior é exclusiva da avaliação de Grad-CAM, sem alterar o cálculo de treino.
As avaliações usam o código corrigido e seu próprio snapshot de proveniência.
A conclusão exige os quinze relatórios e cinco agregações; a campanha não está
concluída apenas por estar em execução.

## Consolidação após as execuções — 01/12/2026

A campanha e os controles terminaram: 24 execuções, oito grupos de três sementes.
O modelo completo obteve AUROC 0,4503 ± 0,0268 e não demonstrou detecção útil.
A licença MIT foi escolhida e aplicada, o ZIP foi integralmente validado e o
LaTeX foi importado com autores/afiliação corrigidos em metadados próprios.

O estado atualizado, a tabela de resultados e a ordem das pendências estão em
[PENDENCIAS_SIVP_20261201.md](PENDENCIAS_SIVP_20261201.md). Esse documento
substitui os status anteriores de campanha em andamento, fonte ainda ausente
e licença indefinida; o diagnóstico histórico acima permanece preservado.
