# Diagnóstico externo pareado: protocolo v1

Este protocolo foi registrado antes de qualquer inferência nos novos dados.
O candidato principal já estava congelado em `config/hybrid_candidate_v1.yaml`;
seu SHA-256 termina em `46fa9b`. Não selecionar outra semente, inverter scores,
calibrar limiar ou treinar nos novos vídeos a partir destes resultados.

## Pergunta e alcance

Comparar o candidato híbrido congelado com a referência pré-treinada nas
trocas de rosto do DeepfakeTIMIT. O áudio não foi manipulado pelos responsáveis.
Isso é um diagnóstico complementar, não AV-LipSync-TIMIT/LipSyncTIMIT, nem
validação de manipulação de áudio ou garantia de generalização de lip-sync.
O acesso ao benchmark LIPINC-V2 continua dependendo do processo de seus autores.

Fontes primárias:
[DeepfakeTIMIT/Idiap](https://www.idiap.ch/en/dataset/deepfaketimit),
[arquivo oficial](https://zenodo.org/records/4068245),
[VidTIMIT e aviso original](https://conradsanderson.id.au/vidtimit/),
[ZIPs oficiais](https://zenodo.org/records/158963).
Preservar os avisos, citar Korshunov/Marcel e Sanderson/Lovell. Os registros
Zenodo indicam CC BY-NC-ND 4.0; a licença MIT do projeto não cobre estes dados.
Nenhum vídeo, áudio, JPEG ou peso é enviado ao GitHub por este procedimento.

O TAR foi conferido integralmente contra tamanho/MD5 do publicador: 226.611.200
bytes, MD5 `79b5dcee896ab825db43f1dfbdc8fdb5`, SHA-256
`9291bb413e0998484a3fbd7f875a3ec08f33093a6056dbcd746dfcf311650b59`.
A contagem do arquivo é 640 AVIs: 320 HQ e 320 LQ, 32 sujeitos e dez enunciados
por sujeito. A descrição usa 620, inconsistente com os arquivos e 32×10×2.
Os três MOVs de demonstração ficam fora do benchmark.

## Integridade e pares

`scripts/acquire_external_timit.py` extrai o TAR com verificação de caminho e
tipos de membro. Obtém os ZIPs de sujeitos em sequência, conforme pedido do
publicador. Baixa somente os intervalos necessários aos JPEGs de fala e WAVs;
não baixa as rotações de cabeça. Cada membro é conferido por CRC ZIP e SHA-256,
e cada intervalo HTTP é armazenado com SHA-256. **O MD5 do ZIP completo não é
declarado verificado quando o download é parcial.**

`scripts/build_external_timit_manifest.py` exige aquisição completa, confere
hashes de todos os JPEGs/WAVs, contiguidade, geometria e número de quadros contra
ambas as versões falsas. Audita 25 fps e compara o WAV original 32 kHz com o
WAV publicado 16 kHz após reamostragem, sem deslocamento, correlação mínima
pré-fixada de 0,98 e diferença máxima de um sample. Exige PCM idêntico entre
HQ e LQ. Usa o mesmo WAV 16 kHz para o autêntico e suas duas versões falsas,
evitando que somente uma classe use áudio AAC do contêiner.

Na auditoria de mídia, antes de inferência, foi encontrado um AVI com 113
quadros contra 112 JPEGs originais (`fcft0/si1808`, HQ). Os primeiros 80 quadros
continuam disponíveis em ambas as versões; uma inspeção de pixels na borda,
fora do rosto, indicou correspondência no mesmo índice e repetição terminal
aproximada. A auditoria completa de 02/12/2026, ainda antes de qualquer
inferência externa, encontrou 20 sequências com um quadro adicional em cada
versão falsa; duas delas têm somente 56 JPEGs originais. A regra inicial,
que permitia a diferença somente após 80 quadros, interrompeu corretamente a
preparação. Foi registrada a emenda `terminal_frame_handling_20261202`: exigir
zero ou um quadro adicional no falso e usar **o horizonte original comum**, até
80 quadros, descartando somente esse excedente terminal. Verificar também que
o número efetivamente decodificado corresponde ao contêiner. Não há deslocamento,
busca temporal ou ajuste por score; todos os 320 trios permanecem elegíveis.

A fala identifica o sujeito da pasta; o doador facial vem do sufixo do AVI.
O manifesto exige o grafo de 16 pares recíprocos. Esses IDs são locais ao
dataset: não comprovam que as pessoas diferem das de FakeAVCeleb ou do
pré-treino do SyncNet. Ambas as auditorias continuam pendentes; o relatório
marca `confirmatory: false`. Não produzir um registro de identidades fictício
para contornar essa limitação.

## Avaliação congelada

Configuração executável: `config/external_timit_diagnostic_v1.yaml`, com hashes
de quatro bundles. Comparação primária: referência vs híbrido seed 42 em HQ e
LQ separadamente. Seeds 52 e 62 são secundárias; todas foram treinadas sobre
a mesma partição FakeAVCeleb e nunca serão escolhidas pelo resultado externo.
O combinado usa 320 autênticos únicos e 640 falsos, sem duplicar autênticos.

Reutilizar a receita de 25 fps, até 3,2 s, MFCC13, janela de cinco quadros,
crop contextual mediano MediaPipe e distância unitária no interior comum.
Registrar falta de face como exclusão comum aos modelos, sem fallback.
Reportar também apenas os trios autêntico/HQ/LQ completos. Erros de hash,
formato ou decodificação interrompem a execução, em vez de exclusão silenciosa.

Intervalos percentis com 2.000 reamostragens dos 16 pares fonte/doador,
semente 20261201; mesma amostra para diferenças pareadas de AUROC. Não tratar
as 960 entradas como pessoas independentes. Esses intervalos não resolvem
sobreposição de pré-treino ou outros vieses. Há diferença de codificação visual
entre originais JPEG e falsos H.264, ainda não controlada; interpretar ganhos
com essa limitação. A execução conjunta dos modelos mede funcionalidade,
sem alegação de latência.

## Execução

```bash
PYTHONPATH=. venv/bin/python -u scripts/acquire_external_timit.py
PYTHONPATH=. venv/bin/python -u scripts/build_external_timit_manifest.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. \
  venv/bin/python -u scripts/evaluate_external_timit.py
```

Artefatos completos permanecem ignorados em `data/raw/external_timit/`,
`experiments/manifests/` e `experiments/reports/`. Preservar os relatórios e o
snapshot das fontes antes de editar código após a inferência. Apenas um resumo
sem mídia ou caminhos individuais deve ser incluído na evidência pública.
