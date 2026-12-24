# Avaliação externa com auditoria de identidade

O modo `in_domain` mantém as verificações originais: somente identidades de
teste do checkpoint, mesmos manifestos de clipes autênticos e mesmo split.

O modo `cross_dataset` admite identidades novas somente com um registro de
auditoria explícito. Reutiliza o modelo, centróide, pré-processamento e limiar
da origem. Não treina, recalibra ou seleciona checkpoint no destino. Não gera
resultados de severidade/localização sem GT correspondente no dataset externo.

```bash
PYTHONPATH=. python -m src.engine.evaluate --config CONFIG_ORIGEM.yaml \
  --checkpoint CHECKPOINT_ORIGEM.pt --seed 42 --device cuda \
  --data-root RAIZ_DESTINO --test-manifest MANIFESTO_DESTINO.csv \
  --evaluation-mode cross_dataset --target-dataset NOME_DESTINO \
  --identity-audit AUDITORIA.json --output RELATORIO.json
```

A auditoria JSON contém `source_dataset`, `target_dataset`, `verified_by`,
`verification_method`, `evidence`, `source_identity_sha256`,
`target_identity_sha256` e `canonical_identity_map`. Os hashes são SHA-256 dos
IDs únicos ordenados e unidos por quebra de linha, sem quebra final. A origem
inclui todas as identidades de treino, validação e teste do checkpoint. O
destino inclui os IDs de todas as linhas, inclusive todos os doadores de
falsificações. Linhas falsas externas exigem `identity_ids` explícito.

O mapa associa chaves `source:ID` e `target:ID` a identificadores canônicos de
pessoas, definidos por um curador a partir da proveniência das bases. Qualquer
pessoa compartilhada reprova a avaliação. Isso é validação de um registro
curado, não verificação biométrica automática. Um mapa meramente inventado
não constitui evidência de independência dos datasets.

Para treinamento autêntico em um corpus externo, fornecer
`authentic_manifest.csv` com `relative_path,speaker_id,label`; todas as linhas
devem ser reais. Várias sentenças da mesma pessoa devem compartilhar o mesmo
`speaker_id`. O loader deixou de presumir que cada nome de arquivo era uma
pessoa distinta. O uso do nome `avlipsync-timit` no código é legado e não
comprova equivalência entre datasets de nomes parecidos.

**Limite atual:** o dataset externo completo não foi disponibilizado. O modo
está coberto por testes de integridade/identidades, mas nenhuma métrica externa
real foi produzida. A origem, licença, nome e layout do pacote efetivamente
obtido ainda precisarão ser confirmados antes de alegar generalização externa.
