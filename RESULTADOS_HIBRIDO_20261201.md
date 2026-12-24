# SyncTrace: híbrido executável, transferência visual e repetição de sementes

## Resultado principal desta etapa

O controle híbrido agora executa sobre vídeos brutos: não depende de embeddings
visuais pré-calculados para fazer inferência. A candidata mantém o ramo visual
pré-treinado do SyncNet e substitui seu áudio por um aluno treinado em autênticos.
A arquitetura de referência permanece atribuída aos autores originais, com
aviso MIT preservado; não é uma contribuição autoral nova.

Nas três sementes de otimização, sobre os mesmos **75 reais e 332 falsos de
validação**, o híbrido obteve **AUROC 0,7936 ± 0,0018** em vídeo bruto. São três
inicializações/ordens de minibatches na **mesma partição por identidade**,
não três partições independentes nem evidência de generalização externa.

| Semente de otimização | AUROC com vídeo bruto |
| --- | ---: |
| 42 | 0,7928 |
| 52 | 0,7923 |
| 62 | 0,7956 |

A semente 42 foi preservada como candidata por ser a primeira registrada,
sem escolher a maior AUROC. Seu bundle local e hash estão congelados em
`config/hybrid_candidate_v1.yaml`. A escolha ocorreu durante desenvolvimento,
antes de qualquer nova avaliação externa; não a apresentar como seleção cega
ou confirmação final.

## Comparação com áudio e score mantidos fixos

O primeiro ensaio isolou a alteração visual. O áudio, sua normalização e seu
projetor foram congelados, e seus tensores permaneceram exatamente iguais nas
quatro condições correspondentes. As duas adaptações receberam os mesmos
349 autênticos, 2.000 passos adicionais, inicialização, sequência de minibatches
e orçamento. Um dos 350 autênticos selecionados foi excluído por ausência de
landmarks; nenhum vídeo de validação foi excluído.

| Pipeline | AUROC real de validação | Parâmetros |
| --- | ---: | ---: |
| SyncNet completo, leitura normalizada | 0,8008 | 13.631.616 |
| Visual pré-treinado + áudio aluno | 0,7928 | 8.490.304 |
| Visual aluno inicial + áudio aluno | 0,7110 | 1.029.408 |
| Visual adaptado por features + áudio aluno | 0,7193 | 1.029.408 |
| Visual adaptado por features e relações + áudio aluno | 0,6968 | 1.029.408 |

O score comum é a distância L2 entre embeddings normalizados, no espaço de
1.024 dimensões, sobre timestamps interiores idênticos. A referência com sua
leitura original sem normalização, já medida nos mesmos dados, permanece
**0,8166**: não omitir esse resultado ao discutir a comparação com o professor.

As projeções visual e de áudio agora são independentes, para permitir alterar
uma sem modificar a outra. Por isso, estas condições compactas têm 1,03 milhão
de parâmetros, e não os 0,77 milhão da leitura latente do protótipo anterior.
A adaptação visual testada não fechou a diferença para o ramo pré-treinado.
Os dois resultados foram mantidos, inclusive a piora com a perda relacional.

## Verificação em vídeo bruto

Os cinco pipelines processaram os mesmos **407 caminhos e rótulos**, com
decodificação, landmarks, recorte e MFCC refeitos. Fontes e doadores foram
restritos à validação. Nenhum vídeo do teste dessa partição foi lido. Pixels
RGB112 e MFCCs coincidiram bit a bit com o cache nos 407 casos.

A execução densa visual foi comparada com janelas independentes e com as
features armazenadas. As diferenças máximas por coordenada foram aproximadamente
0,000067 no vídeo e 0,000278 no áudio. Não há alegação de equivalência em precisão
de máquina. As métricas agregadas do controle normalizado foram reproduzidas.

As duas novas sementes também foram verificadas em vídeo bruto. Na semente 52,
a AUROC passou de 0,792229 no cache para 0,792269 na execução real; diferença de
0,000040. O erro máximo dos scores entre as execuções foi inferior a 0,000021
nas três sementes. A média com cache é 0,7935; a média final em vídeo bruto,
usada aqui, é 0,7936. Ambos os relatórios permanecem preservados.

## Custo medido

O híbrido reduz a contagem de parâmetros em **37,7%** frente à referência.
Um ensaio isolado na RTX 5070 Ti, com um clipe autêntico de validação de 3,2 s,
mediu:

| Pipeline | Mediana neural | Mediana com vídeo bruto, modelo já carregado |
| --- | ---: | ---: |
| Referência normalizada | 16,15 ms | 89,42 ms |
| Híbrido | 14,73 ms | 89,13 ms |
| Compacto inicial | 2,80 ms | 76,89 ms |
| Compacto adaptado por features | 2,83 ms | 77,03 ms |
| Compacto adaptado por features e relações | 2,85 ms | 76,48 ms |

A etapa neural do híbrido foi 8,8% mais curta neste ensaio. O tempo completo
ficou praticamente igual: **não há evidência de aceleração relevante da análise
completa** com essa medição. O caminho completo inclui decodificação, landmarks,
os dois formatos de recorte, MFCC, transferência e score, após carregar modelo
e detector. O caminho neural usa entradas pré-processadas residentes na GPU.
Foram dez aquecimentos e trinta medições neurais, além de dez medições completas,
com um modelo por vez e sem outros processos de computação na GPU. São medidas
de um único clipe; não extrapolar para CPU, cold start ou throughput geral.

## Estado da candidata

- Implementação executável e bundle local com todos os pesos necessários.
- Score contínuo sem probabilidade ou limiar calibrado.
- Áudio treinado apenas na partição autêntica, com supervisão do professor.
- Nenhum dataset, vídeo, cache ou peso de terceiros publicado no repositório.
- **114 testes locais aprovados** e Ruff aprovado.
- Generalização externa, identidades do pré-treino, calibração, severidade,
  atribuição e exportação para a nova arquitetura ainda pendentes.

O manifesto de validação contém duas categorias de falsos. Na candidata 42,
AUROC foi 0,9501 para FakeVideo-FakeAudio e 0,7038 para FakeVideo-RealAudio.
Não havia RealVideo-FakeAudio; não estender essas conclusões a áudio falso com
vídeo real. A baixa dispersão entre inicializações não substitui novos sujeitos,
novas partições ou uma avaliação independente.

## Próxima prioridade

Manter a candidata congelada e obter uma avaliação externa, sem retreino,
calibração ou seleção de semente no novo alvo. A compressão visual pode continuar
como desenvolvimento separado; não reutilizar o alvo externo para escolher
alterações. A demo e a exportação legadas não foram trocadas silenciosamente
pelo modelo experimental. O manuscrito permanece em revisão até que a evidência
sustente a conclusão científica.

Reprodução: [experiments/VISUAL_TRANSFER.md](experiments/VISUAL_TRANSFER.md).
Evidência compacta: `experiments/results/visual_transfer_20261201.json`.
