# SyncTrace v2: sinal corrigido e execução no Kaggle

Estado: código testado; **nenhum resultado com dados reais ainda**.

## O que estava errado na v1

O áudio dos negativos era `(1 - α) · original + α · original atrasado`. Com α entre
0,1 e 0,8, a voz sincronizada permanecia em todos eles, e o sinal de treino era um
eco. Além disso, metade das vistas autênticas era espelhada e nenhum negativo era.
A mistura veio dos commits `eb396ea` e `73c76ea`.

## O que muda na v2

| Item | v1 | v2 |
|---|---|---|
| Negativo de áudio | original + cópia atrasada | trecho único, deslocado, sem mistura |
| Deslocamento | 124 a 256 ms | 160, 240, 320 e 400 ms |
| Severidade | peso da mistura | só o tamanho do deslocamento |
| Negativo visual | transparência em quadros sorteados | boca substituída por outro instante, em trecho contínuo |
| Espelhamento | só nas vistas autênticas | igual nas três vistas |
| Brilho, contraste e volume | não havia | mesma distribuição nas três vistas |
| Vídeo | 16 quadros inteiros (cerca de 5 fps) | 80 recortes da boca a 25 fps |

Continuam iguais à v1: arquitetura, função de perda, pesos, 50 épocas, sementes 42/52/62
e partições por identidade. A região `full_face` saiu, porque a entrada agora é a boca.
O código e as configurações da v1 foram preservados.

A v2 muda várias coisas ao mesmo tempo. Uma melhora mostrará que o conjunto funciona,
não qual das mudanças foi responsável.

## Antes de começar

1. Conta do Kaggle com telefone verificado, para liberar GPU e internet.
2. Conferir se o formulário de acesso ao FakeAVCeleb permite guardar uma cópia
   **privada** em um serviço de nuvem. A página pública do dataset não informa isso.
   Não usar cópias de terceiros publicadas no Kaggle.
3. Enviar o dataset como **Private**, com `meta_data.csv` e as quatro pastas de vídeos.
4. Importar `notebooks/synctrace_v2_kaggle.ipynb` e mantê-lo privado: a saída da
   primeira etapa contém recortes de rosto.

## Etapas

Mudar só `STAGE` e usar **Save Version → Save & Run All**.

| Ordem | `STAGE` | Acelerador | Entradas |
|---|---|---|---|
| 1 | `cache` | CPU | FakeAVCeleb |
| 2 | `pilot` | GPU T4 x2 | FakeAVCeleb + saída da etapa 1 |
| 3 | `train` | GPU T4 x2 | as mesmas + saída da última sessão com GPU |
| 4 | `evaluate` | GPU T4 x2 | as mesmas + saída da última sessão de treino |

- `cache` não consome a cota de GPU. Cada clipe ocupa cerca de 4 MB. A execução é
  interrompida se mais de 5% dos clipes forem rejeitados.
- `train` usa uma GPU por treino e não inicia um treino que provavelmente não caiba
  no tempo restante. Repetir até aparecer `finished=24/24`.
- Cada sessão guarda também os resultados que recebeu, então basta anexar a última.
- Um treino interrompido recomeça do zero. Os concluídos não são repetidos.
- Não mudar `COMMIT` nem a versão do ambiente do notebook entre sessões. O executor
  recusa checkpoints de outra revisão do código.

## Critério para seguir depois do piloto

Fixado antes de qualquer resultado real. Usa só a validação da semente 42.

1. A auditoria de atalhos passa: pelo menos 95% dos áudios deslocados e detector de
   eco entre 0,4 e 0,6 de AUROC.
2. `audio_and_video` tem AUROC sintético de pelo menos 0,75.
3. `audio_only` e `video_only` ficam em até 0,60.

Se 2 ou 3 falhar, parar e investigar antes de gastar a cota. O AUROC em falsificações
reais de validação deve ser relatado, mas não decide a continuação: um valor próximo do
acaso com 1 a 3 satisfeitos é um resultado negativo legítimo.

## Alcance das conclusões

Os testes das três partições já foram observados na v1. A campanha v2 é, portanto,
**exploratória**. Uma alegação confirmatória exige dados novos. O executor só abre o
teste depois dos 24 treinos, em uma única sessão.
