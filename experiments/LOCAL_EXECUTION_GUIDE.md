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

## 3. Treinamento oficial

Use somente uma raiz de dataset autorizada. O argumento `--data-root` é
obrigatório para ativar treinamento real; sem ele, `train.py` executa apenas o
smoke test sintético.

A raiz pode apontar diretamente para `FakeAVCeleb_v1.2` ou para sua pasta pai
`FakeAV`; o loader detecta ambas. Antes da campanha completa, faça um piloto
determinístico com 12 identidades, uma época e saídas isoladas:

```bash
python -m src.engine.train --config config/campaign_local.yaml \
  --benchmark fakeavceleb --data-root "$PWD/FakeAV" \
  --max-clips 12 --epochs 1 --seed 42 --device cuda
```

O piloto grava o checkpoint em
`experiments/checkpoints/synctrace_local_rtx5070ti_scorev1_pilot12/`. Se terminar sem
erro, execute a campanha completa sem `--max-clips` e sem `--epochs 1`:

```bash
python -m src.engine.train --config config/campaign_local.yaml \
  --benchmark fakeavceleb --data-root "$PWD/FakeAV" \
  --seed 42 --device cuda
```

Repita com `--seed 52` e `--seed 62`. Os checkpoints calibrados serão gravados
em `experiments/checkpoints/synctrace_local_rtx5070ti_scorev1/` e conterão o centróide
autêntico, o tipo de escore, o limiar escolhido exclusivamente na validação e
os pesos do SAE. O escore implantado é o regressor de severidade treinado com
alvo zero para clips autênticos e alvo contínuo para pseudo-falsificações.

Não reutilize checkpoints sem o campo `score_type: severity_head_v1`: eles
foram produzidos pela calibração antiga baseada em distância ao centróide e
são recusados pela avaliação, exportação e demonstração atuais.

Para AV-LipSync-TIMIT, altere apenas o loader e a raiz:

```bash
python -m src.engine.train --config config/campaign_local.yaml \
  --benchmark avlipsync-timit --data-root /caminho/para/avspoof \
  --seed 42 --device cuda
```

O `batch_size` inicial é 8. Se ocorrer falta de memória, reduza para 4 no YAML
e registre a alteração. Se houver folga consistente de VRAM, teste 12 ou 16
antes de iniciar todas as sementes.

## 4. Ablações

As opções implementadas são `full`, `fixed_severity`, `no_mamba`,
`dense_attention` e `no_sae`. Cada ablação usa um diretório de checkpoint
separado.

```bash
python -m src.engine.train --config config/campaign_local.yaml \
  --data-root /caminho/para/fakeavceleb --seed 42 --device cuda \
  --ablation no_mamba
```

Repita a matriz planejada de sementes para cada ablação. Não misture execuções
com configurações diferentes ao calcular média e desvio padrão.

## 5. Avaliação auditável

Copie `experiments/test_manifest_template.csv`, preencha os caminhos relativos,
rótulos, identidades e fontes e execute:

```bash
python -m src.engine.evaluate --config config/campaign_local.yaml \
  --data-root /caminho/para/fakeavceleb \
  --test-manifest experiments/test_manifest.csv \
  --checkpoint experiments/checkpoints/synctrace_local_rtx5070ti_scorev1/best_seed42.pt \
  --seed 42 --device cuda \
  --output experiments/reports/fakeavceleb_seed42.json
```

## 6. Exportação e demo

```bash
python -m src.export.export_onnx \
  --ckpt experiments/checkpoints/synctrace_local_rtx5070ti_scorev1/best_seed42.pt \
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
