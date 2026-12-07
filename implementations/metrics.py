"""Métricas do Slide 5 para notas previstas e listas de recomendação."""

import math
from collections.abc import Callable, Iterable, Sequence, Set


def mae(errors: Sequence[float]) -> float:
    """Soma dos erros absolutos / número de previsões"""
    """Média de |nota prevista - nota real| nos pares com previsão."""
    return sum(abs(error) for error in errors) / len(errors) if errors else math.nan


def mse(errors: Sequence[float]) -> float:
    """Média de (nota prevista - nota real)² nos pares com previsão."""
    return sum(error ** 2 for error in errors) / len(errors) if len(errors) else math.nan


def precision(recommended: Set[str], relevant: Set[str]) -> float:
    """Acertos / total de itens recomendados"""
    """Fração dos itens recomendados que são relevantes."""
    return len(recommended & relevant) / len(recommended) if recommended else 0.0


def recall(recommended: Set[str], relevant: Set[str]) -> float:
    """Acertos / total de itens relevantes"""
    """Fração dos itens relevantes que foram recomendados."""
    return len(recommended & relevant) / len(relevant) if relevant else 0.0


def evaluate_ranking(test: Iterable[tuple[str, str, float]],
                     recommend: Callable[[str, int], Iterable[str]],
                     n: int = 5, like_threshold: float = 4.0) -> dict[str, float]:
    """Média por usuário com pelo menos um item relevante no teste."""
    if n < 1:
        raise ValueError("top-n deve ser pelo menos 1.")
    relevant_by_user: dict[str, set[str]] = {}
    for user_id, item_id, rating in test:
        if rating >= like_threshold:
            relevant_by_user.setdefault(user_id, set()).add(item_id)

    precision_sum = recall_sum = 0.0
    for user_id, relevant in relevant_by_user.items():
        recommended = set(recommend(user_id, n))
        precision_sum += precision(recommended, relevant)
        recall_sum += recall(recommended, relevant)
    count = len(relevant_by_user)
    return {
        "precision": precision_sum / count if count else math.nan,
        "recall": recall_sum / count if count else math.nan,
        "users": count,
    }
