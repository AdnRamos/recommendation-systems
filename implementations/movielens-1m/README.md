# Projeto de conclusão de conteúdo — MovieLens 1M

**Entrega em 08/12/2026.** Experimento de filtragem colaborativa baseada em
itens, com treino em 80% das avaliações e teste nos 20% restantes.

## Executar no Windows

Na raiz do repositório, use Python 3.11. A instalação padrão funciona em
CPU. O script também usa CUDA quando estiver disponível no PyTorch.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r implementations/movielens-1m/requirements.txt
& $py -u implementations/movielens-1m/experiment.py
```

O experimento baixa o ZIP na primeira execução, verifica o SHA-256 e salva
as métricas em `implementations/movielens-1m/runs/results.json`. Se já tiver
o ZIP oficial, passe seu caminho com `--archive`. Use `--device cpu` para
forçar CPU, `--neighbors 5 20 50` para comparar outras quantidades de
vizinhos ou `--output` para guardar outra execução. Também é possível rodar
`implementations/menu.py` com o mesmo ambiente e escolher **3) Rodar o
projeto MovieLens 1M** na primeira tela.

```powershell
& $py -m unittest discover -s implementations/movielens-1m -v
```

## Base e protocolo

Usamos o MovieLens 1M original do GroupLens. O experimento lê as **1.000.209
notas**, de **6.040 usuários** para **3.706 filmes com avaliações**. O ZIP
fica em `data/` e cada pessoa pode obtê-lo diretamente da fonte.
[MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) · [Formato e licença](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt)

1. Sorteamos os registros uma vez, com semente **42**. As primeiras
   **800.167** avaliações da permutação formam o treino. As **200.042**
   restantes formam o teste. O número inteiro de registros mais próximo
   de 80% para o treino é 800.167.
2. O KNN calcula a média de cada usuário no treino e usa notas
   centralizadas por essa média para calcular o **cosseno ajustado** dos
   pares de filmes, sobre os usuários que avaliaram ambos. A similaridade
   exige pelo menos dois usuários em comum. A versão vetorizada segue o
   [Item-based da disciplina](../itembased-nearestneighbor/recommender.py).
3. Para prever uma nota, o modelo seleciona até **K** filmes já avaliados
   pelo usuário com similaridade positiva ao filme alvo. A previsão é a
   média dessas notas, ponderada pelas similaridades. Para avaliar notas
   sem vizinho disponível, o modelo usa a média do usuário no treino. Se
   o usuário não tiver histórico no treino, usa a média geral do treino.
4. Para montar o ranking, o modelo considera filmes do catálogo de treino
   que o usuário ainda não avaliou e para os quais há vizinhos. Ordena as
   notas previstas e devolve até **5** filmes. Empates a seis casas
   decimais são resolvidos pelo menor ID de filme.
5. Repetimos as previsões com **K = 5, 10, 20 e 40**, mantendo a mesma
   partição e o mesmo corte do ranking. As notas de teste são usadas
   para pontuar cada resultado.

## Métricas

Um filme relevante é aquele com nota de teste **maior ou igual a 4**.
Precision e Recall são calculados por usuário e depois promediados entre
os usuários com pelo menos um filme relevante no teste.

| Métrica | Cálculo |
|---|---|
| Precision@5 | Filmes relevantes recomendados ÷ filmes efetivamente recomendados |
| Recall@5 | Filmes relevantes recomendados ÷ filmes relevantes no teste |
| MAE | Média de `abs(nota prevista - nota real)` |
| MSE | Média de `(nota prevista - nota real)²` |

MAE e MSE incluem as **200.042** notas de teste em cada configuração.

## Resultados

Execução com semente 42 em uma NVIDIA RTX 3050, com PyTorch 2.5.1 e
CUDA 11.8. O ranking foi avaliado para **5.985 usuários**. Em cada
configuração, **107** notas de teste usaram a média do treino por
falta de vizinhos. A execução em CPU confirmou as mesmas conclusões,
com pequenas diferenças numéricas.

| Vizinhos (K) | Precision@5 | Recall@5 | MAE | MSE |
|---:|---:|---:|---:|---:|
| **5** | **0,030309** | **0,006016** | 0,769714 | 0,984811 |
| 10 | 0,015405 | 0,002247 | 0,735503 | 0,885498 |
| 20 | 0,006683 | 0,000774 | 0,718017 | 0,837699 |
| **40** | 0,002239 | 0,000234 | **0,710892** | **0,817429** |

Nesta divisão, **5 vizinhos** recuperaram mais filmes relevantes no Top-5.
**40 vizinhos** aproximaram mais as notas previstas das notas reais.
Os valores do ranking são proporções. Precision de 0,030309 equivale a
aproximadamente 3,03%. As métricas de erro usam pontos de nota no MAE e
pontos de nota ao quadrado no MSE.

## Referência

Harper, F. M., e Konstan, J. A. (2015). *The MovieLens Datasets: History
and Context*. ACM Transactions on Interactive Intelligent Systems, 5(4),
artigo 19. [DOI 10.1145/2827872](https://doi.org/10.1145/2827872)
