# SyncTrace: diagnóstico externo concluído — 02/12/2026

Atualização editorial: a [minuta revisada em LaTeX](paper/sivp/revised/main.tex)
e o [PDF de revisão](paper/sivp/revised/manuscript_draft.pdf) foram preparados
com os resultados abaixo. As declarações foram fornecidas pelo usuário; resta
a revisão científica e editorial final pelos autores.

**O candidato principal não superou a referência.** O teste complementar
DeepfakeTIMIT/VidTIMIT terminou com 960 entradas, 320 trios completos e nenhuma
exclusão de face. O modelo principal continua sendo a semente 42, congelada
antes da aquisição. A semente 52 não será promovida pelo resultado observado.

## Resultados

AUROC; maior score significa maior suspeita de falsificação. Cada comparação
HQ/LQ usa os mesmos 320 autênticos; o combinado usa esses autênticos apenas uma
vez, contra 640 falsos.

| Modelo congelado | HQ | LQ | Combinado |
| --- | ---: | ---: | ---: |
| Referência SyncNet, distância unitária | 0,6356 | 0,7011 | 0,6684 |
| **Híbrido seed 42 — candidato principal** | **0,6132** | **0,6662** | **0,6397** |
| Híbrido seed 52 — secundário | 0,6439 | 0,7094 | 0,6766 |
| Híbrido seed 62 — secundário | 0,6228 | 0,6852 | 0,6540 |

Para o candidato principal, os intervalos percentis exploratórios de 95%
foram [0,5844; 0,6470] em HQ, [0,6213; 0,7149] em LQ e [0,6071; 0,6760] no
combinado. Os intervalos pareados da diferença candidato menos referência
foram, respectivamente, [−0,0404; −0,0044], [−0,0510; −0,0211] e
[−0,0434; −0,0143]. São 2.000 reamostragens dos **16 pares fonte/doador**,
usando as mesmas amostras para os modelos; não são 960 pessoas independentes.
Não foi registrada margem de não inferioridade, logo não cabe alegar
equivalência ou não inferioridade.

A média secundária dos três híbridos no combinado é 0,6568, com DP amostral
0,0186. As mesmas inicializações apresentaram 0,7936 ± 0,0018 na validação
FakeAVCeleb. Essa diferença mostra que pouca variabilidade entre inicializações
naquela validação não garante pouca variabilidade no novo domínio. As médias
não substituem o candidato principal nem representam três coortes externas.

## O que a evidência permite

Há redução de parâmetros: 13.631.616 na referência contra 8.490.304 no híbrido,
ou 37,7%. O ensaio anterior de uma única amostra mediu redução de 8,8% no tempo
neural, mas a cadeia completa ficou aproximadamente em 89 ms nos dois modelos.
O novo diagnóstico acrescenta **o custo em discriminação externa**, sem
demonstrar ganho geral de velocidade ou um detector competitivo.

DeepfakeTIMIT contém troca de rosto com fala preservada. Não substitui
AV-LipSync-TIMIT/LipSyncTIMIT, nem comprova detecção de manipulação de áudio.
Permanece a diferença de codificação visual: originais em JPEG, falsos H.264.
Também não foram auditadas sobreposições de pessoas com FakeAVCeleb ou com o
pré-treino do SyncNet. O status permanece exploratório e `confirmatory: false`.
O desempenho não pode ser atribuído exclusivamente à inconsistência labial.

## Integridade e execução

- TAR oficial conferido por tamanho, MD5 do publicador e SHA-256; seus 1.353
  arquivos extraídos foram novamente conferidos antes da inferência.
- ZIPs VidTIMIT acessados em sequência; membros selecionados conferidos por
  CRC ZIP e SHA-256. Não declarar verificado o MD5 de ZIPs baixados parcialmente.
- Manifestos dos 32 sujeitos conferidos contra os hashes da aquisição concluída.
- Um mesmo WAV 16 kHz foi usado para cada trio real/HQ/LQ; correlação mínima
  0,998205 com o original 32 kHz reamostrado, sem deslocamento temporal.
- Vinte sequências por qualidade têm um quadro terminal adicional; duas são
  curtas. A emenda de leitura foi registrada antes de qualquer predição externa,
  preservando o horizonte original comum e sem busca de alinhamento.
- Manifesto: SHA-256
  `e7b65257353a1e5f51eec109ba24f42f61b45ca16117c23689843a28ca71731d`.
- Código executado: commit `c71852a`; snapshot das 69 fontes/configs com SHA-256
  `11cc893e2375788c5c9ec973f01b1ca708a896583dfefbdd221e992106d178ca`.
  Os snapshots antes e depois da inferência são idênticos. A configuração local
  não versionada foi preservada e explica a árvore marcada como modificada.
- **132 testes passaram**, Ruff passou com alvo Python 3.11 e
  [CI do PR #6 aprovado](https://github.com/bbvizzotto-run/synctrace/actions/runs/46869128519).
- pdfLaTeX instalado localmente e template `sn-jnl` em duas colunas compilado
  com sucesso; ver [ambiente de compilação](paper/sivp/COMPILACAO.md).

Resumo público sem mídia ou caminhos individuais:
[`experiments/results/external_timit_20261202.json`](experiments/results/external_timit_20261202.json).
O relatório integral permanece em `experiments/reports/external_timit_v1.json`,
SHA-256 `0eeb77efa667706ef77de08896cbf3714c0e1653d031600fadf819b8fcaf579a`.
Protocolo e fontes dos dados em
[`experiments/EXTERNAL_TIMIT_DIAGNOSTIC.md`](experiments/EXTERNAL_TIMIT_DIAGNOSTIC.md).

## Encaminhamento para SIVP

O artigo deve ser reescrito como **estudo empírico das limitações da supervisão
sintética e da compressão assimétrica**, com o resultado negativo v1 e as etapas
posteriores explicitamente exploratórias. Há base para uma minuta honesta e
revisável; os resultados não sustentam a narrativa competitiva do PDF original.
Não iniciar outra busca de hiperparâmetros neste benchmark externo já observado.

Antes de submeter: concluir a revisão bibliográfica e o argumento de contribuição,
decidir com os autores se o escopo exploratório é suficiente, revisar a redação,
compilar o manuscrito completo e confirmar contribuições, financiamento e
interesses. Se a alegação desejada for generalização independente ou lip-sync
competitivo, ainda serão necessários dados apropriados e auditoria de identidades.
O acesso LipSyncTIMIT continua pelo processo dos seus autores.
