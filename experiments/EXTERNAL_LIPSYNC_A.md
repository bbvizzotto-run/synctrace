# Teste externo no LipSync-A

Estado: registrado em 25/12/2026, depois do ensaio do preparo. **Nenhum vídeo pontuado.** Até este
registro, só metadados, duração e presença de som foram consultados.

## Por que este dataset

O acesso ao DeepSpeak depende de liberação e o artigo tem prazo. O autor pediu uma alternativa
aberta. O [LipSync-A](https://huggingface.co/datasets/AnsonShe/LipSync-A) (ICML 2026, CC BY-NC-SA 4.0)
foi publicado sem controle de acesso pelos próprios autores e lista a origem de cada clipe. A revisão
usada está fixada na configuração.

O [artigo do dataset](https://arxiv.org/pdf/2610.08417) informa AUC de 24,8% para o AVAD, um detector
baseado em sincronia. Isso já indicava, antes da leitura, chance alta de reprovação.

## Critérios, os mesmos aprovados para o DeepSpeak

| Verificação (AUROC) | Exigido | Se falhar |
|---|---|---|
| Validade: SyncNet relativo, par certo contra áudio trocado, 40 pessoas autênticas fora do teste | ≥ 0,7415 | nenhum falso é pontuado |
| Principal: escore relativo, autênticos contra falsos guiados por áudio | limite inferior do IC 95% ≥ 0,60 | não generaliza |
| Áudio de outra pessoa | 0,40 a 0,60 | não generaliza |
| Vídeo de outra pessoa | 0,40 a 0,60 | não generaliza |

Secundária, só se a principal passar: modelo leve menos SyncNet, ambos relativos, com limite inferior
acima de -0,05. Resultados por gerador e SyncNet absoluto são relatados, sem decidir.

## Amostra, escolhida antes do download

- **Falsos:** os 16 geradores que os autores classificam como guiados por áudio, com até 300 clipes
  sorteados de cada um. Os outros cinco copiam o movimento de um vídeo e são distribuídos sem som.
- **Autênticos:** uma gravação por pessoa, entre as que serviram de origem aos falsos.
- **Pessoa:** faixa de rosto de cada gravação do VFHQ, orador do HDTF ou a própria imagem. A
  reamostragem do intervalo é por pessoa.
- **Elegibilidade:** som presente e ao menos 2,2 s, verificados antes de qualquer escore. As perdas
  são contadas à parte. O teto de 5% vale para falhas de preparo depois disso.

Preparo, modelos e escore são os do ensaio e da confirmação (`EXTERNAL_DEEPSPEAK.md`, `CONFIRMATION.md`).

## Limites conhecidos

- Os falsos usam principalmente fala lida em estúdio (VCTK); os autênticos são entrevistas. O
  controle com vídeo trocado mede se só o áudio já separa as classes.
- Os falsos costumam ser mais curtos que os autênticos.
- A mesma pessoa pode aparecer em gravações diferentes do VFHQ com nomes diferentes.
- Sobreposição de pessoas com o FakeAVCeleb e com o pré-treino do SyncNet não foi auditada.
