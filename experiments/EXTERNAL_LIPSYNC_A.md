# Teste externo no LipSync-A

Estado: registrado e lido uma única vez em 25/12/2026. **Não generaliza: 0,3681 [0,3550; 0,3815],
abaixo do acaso.** Até o registro (commit `75319e4`), só metadados, duração e presença de som foram consultados.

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

## Resultado (2.678 autênticos e 3.793 falsos de 15 geradores)

| Verificação (AUROC) | Exigido | Obtido | |
|---|---|---|---|
| Validade, 40 autênticos | ≥ 0,7415 | 0,8663 [0,7687; 0,9481] | passou |
| Principal, escore relativo | limite inferior ≥ 0,60 | 0,3681 [0,3550; 0,3815] | **falhou** |
| Áudio de outra pessoa | 0,40 a 0,60 | 0,4950 [0,4822; 0,5080] | passou |
| Vídeo de outra pessoa | 0,40 a 0,60 | 0,5192 [0,5068; 0,5313] | passou |

SyncNet nos mesmos clipes: relativo 0,3911 [0,3776; 0,4052], absoluto 0,4205 [0,4062; 0,4347].
A comparação secundária não se aplica, porque a principal falhou. De forma descritiva, o modelo leve
menos o SyncNet, relativos, dá -0,0230 [-0,0305; -0,0152]. Por semente: 0,3635, 0,3706 e 0,3703.

| Gerador | Clipes | Modelo leve, relativo | SyncNet, relativo | SyncNet, absoluto |
|---|---|---|---|---|
| MakeItTalk | 263 | 0,8294 [0,8123; 0,8468] | 0,9029 [0,8897; 0,9155] | 0,7813 [0,7565; 0,8051] |
| Wav2Lip | 272 | 0,8163 [0,7972; 0,8342] | 0,8581 [0,8421; 0,8736] | 0,9127 [0,8993; 0,9246] |
| OmniSync | 76 | 0,7245 [0,6921; 0,7546] | 0,8392 [0,8166; 0,8605] | 0,7698 [0,7207; 0,8143] |
| SkyReels | 296 | 0,4238 [0,3935; 0,4520] | 0,4239 [0,3967; 0,4497] | 0,4131 [0,3841; 0,4408] |
| V-Express | 295 | 0,4204 [0,3923; 0,4473] | 0,4627 [0,4370; 0,4898] | 0,5191 [0,4886; 0,5474] |
| EAT | 294 | 0,3856 [0,3591; 0,4119] | 0,4979 [0,4715; 0,5257] | 0,5629 [0,5319; 0,5925] |
| KDTalker | 282 | 0,3611 [0,3301; 0,3924] | 0,3754 [0,3432; 0,4088] | 0,3770 [0,3433; 0,4104] |
| TalkLip | 281 | 0,3294 [0,3015; 0,3576] | 0,3009 [0,2765; 0,3265] | 0,3937 [0,3679; 0,4210] |
| IP-LAP | 271 | 0,3076 [0,2827; 0,3336] | 0,2605 [0,2379; 0,2822] | 0,2811 [0,2582; 0,3035] |
| WavSV | 78 | 0,2701 [0,2314; 0,3070] | 0,3130 [0,2801; 0,3459] | 0,4474 [0,4069; 0,4900] |
| DINet | 264 | 0,2427 [0,2165; 0,2733] | 0,2679 [0,2451; 0,2928] | 0,3250 [0,2989; 0,3516] |
| DreamTalk | 270 | 0,1774 [0,1575; 0,1982] | 0,2965 [0,2741; 0,3200] | 0,4021 [0,3768; 0,4270] |
| Sonic | 286 | 0,1760 [0,1560; 0,1968] | 0,1114 [0,0940; 0,1300] | 0,0981 [0,0839; 0,1131] |
| SadTalker | 274 | 0,1725 [0,1515; 0,1960] | 0,1955 [0,1754; 0,2169] | 0,2199 [0,1991; 0,2417] |
| LatentSync | 291 | 0,1028 [0,0897; 0,1167] | 0,0647 [0,0540; 0,0758] | 0,1067 [0,0938; 0,1194] |

**Amostra.** De 7.219 clipes escolhidos, 613 não tinham som ou 2,2 s, inclusive os 300 do InfiniteTalk.
Dos 6.606 restantes, 49 (0,7%) foram excluídos no preparo e 86 saíram com as 40 pessoas do piloto.

## Leitura

- O escore não perde só força: ele inverte. Na maioria dos geradores, o falso parece **mais**
  sincronizado que a gravação autêntica, também para o SyncNet original.
- O modelo leve ordena os geradores quase como o SyncNet (correlação de postos 0,95, calculada depois
  da leitura). O limite aparece na pista de sincronia, não só na compressão.
- Wav2Lip, MakeItTalk e OmniSync continuam detectáveis (0,72 a 0,83).
- Inverter o sinal do escore depois de ver este resultado não é uma correção válida: os mesmos três
  geradores passariam a ser perdidos, e o FakeAVCeleb também.
- A causa não foi isolada. Nos autênticos do piloto, o melhor alinhamento do SyncNet fica tipicamente em +2
  quadros, e o método não corrige atraso. A fala dos falsos é de estúdio, a dos autênticos é de entrevista.
- Este dataset está gasto para confirmar qualquer mudança motivada por ele.

## Controles completos

| AUROC | Pares originais | Áudio trocado | Vídeo trocado |
|---|---|---|---|
| Projetada, relativa | 0,3681 [0,3550; 0,3815] | 0,4950 [0,4822; 0,5080] | 0,5192 [0,5068; 0,5313] |
| Projetada, absoluta | 0,3546 [0,3418; 0,3673] | 0,5073 [0,4947; 0,5204] | 0,4759 [0,4630; 0,4889] |
| SyncNet, relativo | 0,3911 [0,3776; 0,4052] | 0,5016 [0,4881; 0,5160] | 0,5269 [0,5140; 0,5408] |
| SyncNet, absoluto | 0,4205 [0,4062; 0,4347] | 0,5197 [0,5052; 0,5335] | 0,5535 [0,5393; 0,5683] |

Por semente: 0,3635 [0,3498; 0,3776], 0,3706 [0,3568; 0,3841] e 0,3703 [0,3565; 0,3840].
No piloto, 42,5% dos autênticos têm o melhor atraso a no máximo um quadro de zero.
