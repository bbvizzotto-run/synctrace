# SIVP: requisitos conferidos em 01/12/2026

Atualização em 02/12: a minuta já foi redigida e compilada em
[`revised/`](revised/README.md). O usuário forneceu as declarações de autoria,
ausência de financiamento/conflitos e agradecimento à UNIPAMPA, registradas em
`author_metadata.json`. A revisão científica final permanece pendente.

Destino escolhido: **Signal, Image and Video Processing**, Springer Nature,
publicação por **assinatura, sem APC**. A escolha não depende de afiliação SKKU;
os autores são da UNIPAMPA e os dados coreanos recebem a atribuição adequada.
A página oficial confirma que a rota de assinatura não cobra APC; Open Choice
é uma alternativa paga, não a opção escolhida.
[Opções de publicação e taxas](https://link.springer.com/journal/11760/how-to-publish-with-us).

## Preparação da versão revisada

Conferência nas [instruções oficiais](https://link.springer.com/journal/11760/submission-guidelines):

- LaTeX obrigatório, classe `sn-jnl`; opção `iicol` recomendada.
- Até dez páginas no formato final de duas colunas, excluindo referências;
  as referências podem ocupar páginas adicionais.
- Entregar PDF compilado e fontes editáveis, incluindo estilos e figuras.
- Resumo entre 150 e 250 palavras; quatro a seis palavras-chave.
- Referências numéricas em colchetes, com DOI quando disponível. A lista deve
  respeitar a orientação editorial sobre trabalhos publicados ou aceitos;
  conferir o status dos preprints antes de decidir como mencioná-los.
- Revisão por pares single-blind; a página de título identifica autores,
  afiliação, autor correspondente e e-mail. ORCIDs entram se disponíveis.
- Disponibilidade de dados, interesses concorrentes e demais declarações
  aplicáveis devem constar na versão preparada. Contribuições e conflitos
  também são informados no sistema de submissão; a revista diz que os valores
  enviados por esse sistema serão usados na versão publicada.
- Documentar uso de LLM que exceda correção de linguagem, como assistência
  generativa na programação, análise e redação. A ferramenta não é autora;
  todos os autores humanos precisam revisar e assumir a responsabilidade.

## Aplicação ao SyncTrace

Preservar o PDF e o LaTeX importados como histórico. O texto revisado deve
derivar dos relatórios e configs congelados, sem reutilizar gráficos com números
estimados, desempenho CPU não medido ou alegações de superioridade não
sustentadas. O estudo negativo v1 e as decisões posteriores de desenvolvimento
precisam ser identificados como etapas distintas.

O híbrido atual permanece uma candidata em desenvolvimento. A avaliação
DeepfakeTIMIT em preparação é complementar e exploratória; não resolve, por si,
a falta de AV-LipSync-TIMIT nem a auditoria de identidades do pré-treino.
Não escrever conclusão de generalização independente com base em nomes
diferentes de datasets. Tampouco afirmar ganho de latência da análise completa:
os ensaios atuais demonstram redução de parâmetros e tempo neural, com pouca
diferença na cadeia de leitura e pré-processamento.

Antes da submissão, obter dos autores as declarações reais de financiamento,
interesses e contribuições; não preencher automaticamente “nenhum”. Confirmar
autor correspondente e ordem final, e incluir ORCIDs se fornecidos. A submissão
depende da revisão e aprovação de todos os autores. Esses itens não impedem
concluir código, experimentos, tabelas e uma minuta revisável.
