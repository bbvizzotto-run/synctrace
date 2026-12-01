# Comparadores de arquitetura para a campanha SIVP

Estes três controles recebem os mesmos stems convolucionais, dados, janelas,
sementes, objetivo CML e orçamento do Synctrace. Não usam pré-treinamento
externo nem rótulos de deepfakes de treino. Seus nomes identificam as
arquiteturas implementadas neste repositório; não representam reprodução de
sistemas SOTA ou seus números publicados.

| Nome | Arquitetura após os stems | Configuração |
|---|---|---|
| `av_cnn` | Média temporal de cada modalidade e fusão MLP | `config/baseline_av_cnn.yaml` |
| `cnn_lstm_transformer` | Fusão por frame, BiLSTM e duas camadas Transformer | `config/baseline_cnn_lstm_transformer.yaml` |
| `cross_modal_transformer` | Cross-attention bidirecional e duas camadas Transformer | `config/baseline_cross_modal_transformer.yaml` |

O placeholder anterior `audio_video_xception` não foi implementado como se
fosse Xception oficial: os stems atuais são leves e compartilhados com o
Synctrace. O nome correto do controle é `av_cnn`. Para uma comparação com
Xception ou um detector publicado, será necessário um adaptador separado,
versão/citação de origem e declaração do regime de supervisão.

O [repositório oficial FakeAVCeleb](https://github.com/DASH-Lab/FakeAVCeleb)
disponibiliza experimentos de modelos e ensembles; esses protocolos não devem
ser presumidos iguais à aprendizagem somente com vídeos autênticos deste
projeto. Seus números não podem substituir execuções no split atual.

Cada comparação usa três sementes, 50 épocas, batch 8, LR 0,0003, FP32 e
seleção por `val_contrastive_loss`. A referência autêntica e o limiar vêm
respectivamente de treino e validação. O loader, receitas e pré-processamento
são compartilhados. Os dados de teste não escolhem configuração nem sinal
do escore. Comparar parâmetros e latências de fato medidos; a contagem de
FLOPs do profiler é parcial e pode omitir operadores recorrentes/attention.

A fábrica de modelos preserva os módulos e as chaves dos checkpoints antigos
do Synctrace. Um teste verifica igualdade exata das saídas após carregar o
estado antigo. Os novos backbones são carregados a partir da configuração
registrada no checkpoint em treinamento, avaliação, exportação e demo.

## Execução

Executar da raiz desta cópia do código, com o ambiente validado e uma raiz de
dados autorizada. O plano não inicia treinamento:

```bash
PYTHONPATH=. python scripts/run_campaign.py \
  --config config/baseline_av_cnn.yaml --data-root /caminho/para/FakeAV \
  --stage plan --ablations full
```

O roteiro `scripts/run_reference_baselines.sh` espera a campanha original
terminar antes de ocupar a GPU e então executa as nove combinações. Saídas
existentes não são substituídas. Resultados desses controles permanecem
separados das ablações e são identificados pelo campo `backbone`.
