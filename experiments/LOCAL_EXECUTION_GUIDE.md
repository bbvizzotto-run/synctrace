# Guia de execução local do SyncTrace

Este roteiro separa explicitamente testes de software, treinamento com dados
autorizados, avaliação e demonstração. Saídas do modo sintético servem apenas
para validar o código e não constituem resultados científicos.

## 1. Preparação

Pré-requisitos: Python 3.11 ou 3.12, FFmpeg disponível no `PATH`, driver NVIDIA
compatível e um ambiente PyTorch/CUDA que reconheça a GPU.

```bash
git clone https://github.com/bbvizzotto-run/synctrace.git
cd synctrace
python -m venv venv
```

Ative o ambiente:

```bash
# Linux
source venv/bin/activate

# Windows PowerShell
venv\Scripts\Activate.ps1
```

Instale primeiro a versão CUDA do PyTorch adequada ao driver da máquina e,
depois, as dependências do projeto:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

## 2. Diagnóstico e testes

```bash
python scripts/check_local_env.py \
  --fakeavceleb /caminho/para/FakeAV \
  --avtimit /caminho/para/avspoof

ruff check src tests
PYTHONPATH=. pytest tests/ -q
python -m src.engine.train --config config/train.yaml --epochs 1 --device cpu
```

No Windows PowerShell, defina `$env:PYTHONPATH = "."` antes do `pytest`, ou
execute `python -m pytest tests/ -q` a partir da raiz do repositório.

## 3. Auditoria das pseudo-falsificações

Antes de treinar, valide 30 amostras de validação de um subconjunto com 100
identidades:

```bash
python scripts/audit_pseudo_forgeries.py \
  --config config/campaign_sivp_v1.yaml \
  --benchmark fakeavceleb --data-root "$PWD/FakeAV" \
  --max-clips 100 --max-samples 30 --seed 42
```

O comando deve terminar com `effective_rate=1.0000`, MAE de rótulo zero no
JSON e uma taxa pequena de fallback entre identidades. O fallback visual para
áudio é esperado quando o FaceMesh não localiza uma face e fica registrado;
um fallback entre identidades elevado exige revisar os clipes antes do treino.

## 4. Treinamento oficial

Use somente uma raiz de dataset autorizada. O argumento `--data-root` é
obrigatório para ativar treinamento real; sem ele, `train.py` executa apenas o
smoke test sintético.

A raiz pode apontar diretamente para `FakeAVCeleb_v1.2` ou para sua pasta pai
`FakeAV`; o loader detecta ambas. Antes da campanha completa, faça o teste
funcional com 12 identidades, uma época e saídas isoladas:

```bash
python -m src.engine.train --config config/campaign_sivp_v1.yaml \
  --benchmark fakeavceleb --data-root "$PWD/FakeAV" \
  --max-clips 12 --epochs 1 --seed 42 --device cuda
```

O teste grava o checkpoint em
`experiments/checkpoints/synctrace_sivp_v1_pilot12/`.
Depois, faça o piloto metodológico com 100 identidades e 10 épocas:

```bash
python -m src.engine.train --config config/campaign_sivp_v1.yaml \
  --benchmark fakeavceleb --data-root "$PWD/FakeAV" \
  --max-clips 100 --epochs 10 --seed 42 --device cuda
```

No YAML, confirme: perdas finitas, `ineffective_manipulation_rate: 0`, média
do escore pseudo maior que a média real e AUROC de calibração acima do acaso.
Se a direção do escore estiver invertida ou sem separação, não inicie as três
execuções completas.

Com o piloto aprovado, execute sem `--max-clips` e sem `--epochs`:

```bash
python -m src.engine.train --config config/campaign_sivp_v1.yaml \
  --benchmark fakeavceleb --data-root "$PWD/FakeAV" \
  --seed 42 --device cuda
```

Repita com `--seed 52` e `--seed 62`. Os checkpoints calibrados serão gravados
em `experiments/checkpoints/synctrace_sivp_v1/` e conterão o centróide
autêntico, o tipo de escore, o limiar escolhido exclusivamente na validação e
os pesos do SAE. O escore de detecção é a distância ao centróide autêntico,
explicitamente otimizada pela perda de compactação e separação do manifold. O
regressor permanece uma saída contínua complementar.

Não reutilize checkpoints sem o campo
`score_type: authentic_centroid_l2_v2`: versões anteriores não alinham
treinamento, calibração e inferência e são recusadas pelas ferramentas atuais.

Para AV-LipSync-TIMIT, altere apenas o loader e a raiz:

```bash
python -m src.engine.train --config config/campaign_sivp_v1.yaml \
  --benchmark avlipsync-timit --data-root /caminho/para/avspoof \
  --seed 42 --device cuda
```

O `batch_size` inicial é 8. Se ocorrer falta de memória, reduza para 4 no YAML
e registre a alteração. Se houver folga consistente de VRAM, teste 12 ou 16
antes de iniciar todas as sementes.

## 5. Ablações

As opções implementadas são `full`, `fixed_severity`, `no_mamba`,
`dense_attention` e `no_sae`. Cada ablação usa um diretório de checkpoint
separado.

```bash
python -m src.engine.train --config config/campaign_sivp_v1.yaml \
  --data-root /caminho/para/fakeavceleb --seed 42 --device cuda \
  --ablation no_mamba
```

Repita a matriz planejada de sementes para cada ablação. Não misture execuções
com configurações diferentes ao calcular média e desvio padrão.

## 6. Avaliação auditável

Gere automaticamente um manifesto sem vazamento a partir do checkpoint e do
`meta_data.csv`:

```bash
python scripts/build_fakeavceleb_manifest.py \
  --data-root "$PWD/FakeAV" \
  --checkpoint experiments/checkpoints/synctrace_sivp_v1/best_seed42.pt \
  --output experiments/manifests/fakeavceleb_seed42.csv
```

O construtor inclui uma falsificação somente se origem e todos os alvos forem
identidades de teste. Em seguida, execute:

```bash
python -m src.engine.evaluate --config config/campaign_sivp_v1.yaml \
  --data-root "$PWD/FakeAV" \
  --test-manifest experiments/manifests/fakeavceleb_seed42.csv \
  --checkpoint experiments/checkpoints/synctrace_sivp_v1/best_seed42.pt \
  --seed 42 --device cuda \
  --output experiments/reports/fakeavceleb_seed42.json
```

Repita treinamento, manifesto e avaliação para 52 e 62. Agregue somente os
três relatórios da mesma configuração:

```bash
python scripts/summarize_campaign.py \
  experiments/reports/fakeavceleb_seed42.json \
  experiments/reports/fakeavceleb_seed52.json \
  experiments/reports/fakeavceleb_seed62.json \
  --output experiments/reports/fakeavceleb_summary.json
```

Cada relatório conserva as predições por clipe para análise de erros e
subgrupos. O resumo calcula média, desvio-padrão amostral e IC95% entre
sementes.

## 7. Exportação e demo

```bash
python -m src.export.export_onnx \
  --ckpt experiments/checkpoints/synctrace_sivp_v1/best_seed42.pt \
  --out artifacts/synctrace.onnx --quantize --verify

# Linux
SYNCTRACE_ONNX_PATH=artifacts/synctrace_int8.onnx \
  python -m uvicorn src.demo.app:app --port 8000

# Windows PowerShell
$env:SYNCTRACE_ONNX_PATH = "artifacts/synctrace_int8.onnx"
python -m uvicorn src.demo.app:app --port 8000
```

A exportação cria um arquivo JSON ao lado de cada ONNX contendo o limiar
calibrado. A aplicação retorna estado `unavailable` e recusa análises quando o
checkpoint, o centróide autêntico ou esse metadado estiverem ausentes.

## Campanha SIVP congelada

As correções de ground truth visual e clipping independente inauguram
`methodology_version: synctrace_visual_gt_v3`. Não combinar resultados com
checkpoints históricos v2. Para planejar ou executar as quinze combinações:

```bash
PYTHONPATH=. venv/bin/python scripts/run_campaign.py --data-root ./FakeAV --stage plan
PYTHONPATH=. venv/bin/python scripts/run_campaign.py --data-root ./FakeAV --stage all --device cuda
```

O orquestrador preserva saídas existentes e escreve configurações resolvidas
por variante para a avaliação. A execução sequencial completa com agregação
está em `scripts/run_sivp_campaign.sh`; execute-a da raiz dentro de tmux.
Consulte o log `experiments/logs/sivp_campaign.log`.

A suíte HTTP requer execução sem as restrições de sockets do sandbox local.
O bloqueio observado no TestClient desapareceu fora desse isolamento.
Exportações atuais usam opset 18 e sidecars com hashes e pré-processamento;
reexporte modelos antigos antes de utilizá-los na demo atual.
