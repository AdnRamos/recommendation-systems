# Implementações

Exemplos em Python puro (sem dependências externas) dos algoritmos de
filtragem colaborativa, baseada em conteúdo e baseada em conhecimento vistos na
disciplina. Os métodos colaborativos e o de conteúdo usam a mesma base dummy de
avaliações (gerada por [`generate_dataset.py`](generate_dataset.py)), o que
permite compará-los entre si; o baseado em conhecimento usa um catálogo próprio.

O [projeto MovieLens 1M](movielens-1m/README.md) usa NumPy e PyTorch e pode
ser aberto com a opção 3 da primeira tela do menu.

| Pasta | Método | Status |
|---|---|---|
| [`userbased-nearestneighbor`](userbased-nearestneighbor) | Filtragem colaborativa baseada em **usuário** (similaridade de Pearson) | Algoritmo + avaliação de notas e ranking |
| [`itembased-nearestneighbor`](itembased-nearestneighbor) | Filtragem colaborativa baseada em **item** (cosseno ajustado) | Algoritmo + avaliação de notas e ranking |
| [`content-based_recommendation`](content-based_recommendation) | Filtragem baseada em **conteúdo** (TF-IDF + cosseno; vizinhos mais próximos e perfil de Rocchio) | Algoritmo + avaliação (MAE/RMSE/cobertura e Precision/Recall@N) |
| [`knowledge-based_recommendation`](knowledge-based_recommendation) | Recomendação **baseada em conhecimento** (Slide 4): consulta conjuntiva, QuickXPlain, diagnósticos e reparos, utilidade multiatributo e casos com críticas | Algoritmo + demonstração com o catálogo de câmeras P1 a P8 |

## Terminal navegável

Em vez de decorar os comandos abaixo, dá pra rodar tudo por um menu
interativo (biblioteca padrão, sem dependências):

```powershell
cd implementations
py menu.py
```

Ele guia em 3 passos:

1. **Base de dados** — gerar/regerar ou pular.
2. **Escolher o algoritmo** (user-based, item-based, content-based ou
   knowledge-based) — ao entrar, já roda o exemplo do slide. Nos KNN colaborativos, responde as 3
   perguntas: **1. similaridade**, **2. quantos vizinhos**, **3. nota
   estimada**. No content-based, mostra o TF-IDF dos itens, o cosseno com o
   perfil e o ranking. No knowledge-based, reproduz o exemplo das câmeras do
   capítulo (usa o catálogo próprio `data/catalog.csv`, não a base de notas).
3. **O que fazer com ele** — treinar e recomendar ou avaliar os métodos
   user-based, item-based e content-based. No knowledge-based, informe
   requisitos para receber recomendações do catálogo.

Os parâmetros são pedidos só quando fazem sentido (ex.: pra qual usuário
recomendar, ou os parâmetros da avaliação), com um padrão sensato se você só
apertar Enter. Sai com `0` em qualquer passo.

## Métricas de avaliação

As funções do [Slide 5](../slides/Slide%205.pdf) ficam em [metrics.py](metrics.py).
A avaliação usa notas escondidas do treino.

- **MAE** é a média de `|nota prevista − nota real|` nos pares de teste com
  previsão. O avaliador também exibe RMSE e cobertura das previsões.
- **Precision@N** é a quantidade de itens relevantes recomendados dividida
  pela quantidade de itens efetivamente retornados, até o limite de N.
- **Recall@N** é a quantidade de itens relevantes recomendados dividida pela
  quantidade total de itens relevantes nas notas escondidas do usuário.

Uma nota escondida de pelo menos 4 define um item relevante. Os rankings
excluem itens presentes no treino. A avaliação calcula a média por usuário
entre aqueles com pelo menos um item relevante no teste. Uma lista vazia
para um desses usuários dá zero nas duas métricas. No content-based, o KNN
prevê as notas e o perfil de Rocchio gera o ranking. Nos colaborativos, o
mesmo KNN faz ambas as tarefas.

No exercício do slide, o recomendador 1 retorna 5 itens relevantes entre 10
e o recomendador 2 retorna 3 entre 5. Com 20 itens relevantes no total, isso
dá Precision de 50% e 60% e Recall de 25% e 15%, respectivamente.

## Base dummy

`generate_dataset.py` escreve `data/ratings.csv` (`user_id,item_id,rating`) e
`data/items.csv` (`item_id,title`) **direto dentro de cada pasta de
implementação** (`userbased-nearestneighbor/data/`,
`itembased-nearestneighbor/data/` e `content-based_recommendation/data/`), com
uma cópia idêntica das notas em todas — nada
manual, nada pedido a um LLM.

O tamanho da base é sorteado a cada execução, não fixo: entre 22 e 38
usuários, entre 14 e 26 itens (de um pool de 30, em 3 gêneros), e entre 8 e
20 avaliações por usuário — então o total de avaliações varia de uma semente
para outra. Todo usuário tem pelo menos 8 avaliações e todo item é avaliado
por vários usuários; pares não aparecem repetidos e nota ausente nunca é 0
(significa "ainda não avaliado"). O gerador também cria de propósito um par
de usuários muito parecidos (`U01`/`U02`), um par de gostos opostos
(`U03`/`U04`, notas quase invertidas) — úteis para mostrar na apresentação
como cada caso se comporta.

A aleatoriedade usa uma semente (`--seed`, padrão `42`), então a mesma
semente sempre reproduz exatamente a mesma base; mudar a semente sorteia um
tamanho e um conteúdo novos:

```powershell
cd implementations
py generate_dataset.py            # semente 42 (padrão)
py generate_dataset.py --seed 7   # outro tamanho/base, igualmente reproduzível
```

## Ambiente de execução

Nenhuma dependência externa é necessária — tudo usa a biblioteca padrão do
Python (`csv`, `math`, `random`, `argparse`). Não precisa de venv nem de
`pip install` nada.

**Requisito:** Python 3.10 ou mais recente.

```powershell
py --version   # confirma que o Python 3.10+ está instalado
cd implementations
py menu.py
```
