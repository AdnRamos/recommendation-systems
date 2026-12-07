"""Avalia ItemBasedKNN com o mesmo protocolo de treino/teste do User-Based."""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

from recommender import ItemBasedKNN, Ratings, load_ratings

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from metrics import evaluate_ranking, mae

DEFAULT_PATH = Path(__file__).parent / "data" / "ratings.csv"


def split_ratings(ratings: Ratings, test_ratio: float = 0.2, seed: int = 42,
                  min_train: int = 3) -> tuple[Ratings, list[tuple[str, str, float]]]:
    """Esconde notas por usuário, mantendo ao menos min_train notas no treino.

    A ordem do sorteio é a mesma de userbased-nearestneighbor/evaluate.py.
    Com a mesma base e parâmetros, ambos avaliam os mesmos pares.
    """
    if not 0 <= test_ratio < 1:
        raise ValueError("test_ratio deve estar entre 0 (inclusive) e 1 (exclusive).")
    rng = random.Random(seed)
    train: Ratings = {user: dict(items) for user, items in ratings.items()}
    test: list[tuple[str, str, float]] = []
    for user in sorted(train):
        items = train[user]
        item_ids = sorted(items)
        rng.shuffle(item_ids)
        max_removable = max(0, len(item_ids) - min_train)
        n_test = min(max_removable, round(len(item_ids) * test_ratio))
        for item_id in item_ids[:n_test]:
            test.append((user, item_id, items.pop(item_id)))
    return train, test


def evaluate(train: Ratings, test: list[tuple[str, str, float]], k: int = 2,
             min_common: int = 2, top_n: int = 5) -> dict[str, float]:
    """Avalia as notas escondidas e o ranking de itens fora do treino."""
    model = ItemBasedKNN(train, k=k, min_common=min_common)
    errors: list[float] = []
    for user_id, item_id, true_rating in test:
        # Um item que ficou sem nenhuma nota no treino não tem similaridade
        # calculável; conta como ausência de previsão na cobertura.
        if item_id not in model.items:
            continue
        prediction = model.predict(user_id, item_id)
        if prediction is not None:
            errors.append(prediction.score - true_rating)
    rmse = math.sqrt(sum(e * e for e in errors) / len(errors)) if errors else math.nan
    coverage = len(errors) / len(test) if test else math.nan
    return {
        "mae": mae(errors),
        "rmse": rmse,
        "coverage": coverage,
        "evaluated": len(errors),
        "total_test": len(test),
        **evaluate_ranking(test, lambda user, n: (item.item_id for item in model.recommend(user, n)), top_n),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-train", type=int, default=3)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--min-common", type=int, default=2)
    parser.add_argument("--top-n", type=int, default=5)
    args = parser.parse_args()
    if args.top_n < 1:
        parser.error("--top-n deve ser pelo menos 1.")

    ratings = load_ratings(args.data)
    train, test = split_ratings(ratings, args.test_ratio, args.seed, args.min_train)
    metrics = evaluate(train, test, args.k, args.min_common, args.top_n)

    print(f"Usuários: {len(ratings)}  Notas de teste: {metrics['total_test']}")
    print(f"Cobertura: {metrics['coverage']:.1%} ({metrics['evaluated']} previstas)")
    print(f"MAE:  {metrics['mae']:.4f}")
    print(f"RMSE: {metrics['rmse']:.4f}")
    print(f"Precision@{args.top_n}: {metrics['precision']:.4f}")
    print(f"Recall@{args.top_n}:    {metrics['recall']:.4f} ({metrics['users']} usuários com itens relevantes)")


if __name__ == "__main__":
    main()
