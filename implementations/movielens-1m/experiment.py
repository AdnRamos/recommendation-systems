"""Compare neighbor counts on a single 80/20 holdout of MovieLens 1M."""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from zipfile import BadZipFile

try:
    import numpy as np
    import torch
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Instale NumPy e PyTorch com o mesmo Python usado para iniciar o experimento.\n"
        "Na raiz do projeto, execute python -m pip install -r "
        "implementations/movielens-1m/requirements.txt."
    ) from exc

from dataset import ARCHIVE, ROOT, SHA256, URL, load_ratings, split_ratings, verified_archive
from item_knn import ItemBasedKNN

sys.path.insert(1, str(ROOT.parent))
from metrics import evaluate_ranking, mae, mse

MIN_COMMON = 2
RELEVANCE = 4.0


@torch.inference_mode()
def evaluate(model, train, test, neighbors, top_n, batch_size):
    errors = []
    with_neighbors = np.zeros(len(neighbors), dtype=np.int64)
    cutoff = min(top_n, train.shape[1])
    rankings = np.empty((len(neighbors), len(train), cutoff), dtype=np.int32)
    # Batching users with similar history lengths reduces padding.
    ordered_users = np.count_nonzero(train, axis=1).argsort(kind="stable")
    expected = np.count_nonzero(test)
    for start in range(0, len(train), batch_size):
        users = ordered_users[start:start + batch_size]
        history = train[users]
        scores, available = model.predict(history, users, neighbors)

        test_batch = test[users]
        row, col = test_batch.nonzero()
        row = torch.from_numpy(row).to(model.device)
        col = torch.from_numpy(col).to(model.device)
        actual = torch.from_numpy(test_batch[test_batch > 0]).to(model.device)
        errors.append((scores[:, row, col] - actual).cpu().numpy())
        with_neighbors += available[:, row, col].sum(dim=1).cpu().numpy()

        seen = torch.from_numpy(history > 0).to(model.device)
        eligible = available & ~seen & model.catalog
        # Round only for ranking to make numeric ties use ascending movie ID.
        ranking_scores = scores.mul(1e6).round().masked_fill(~eligible, -torch.inf)
        top = ranking_scores.argsort(dim=-1, descending=True, stable=True)[..., :cutoff]
        rankings[:, users] = top.masked_fill(~eligible.gather(-1, top), -1).cpu().numpy()

    errors = np.concatenate(errors, axis=1)
    if errors.shape[1] != expected:
        raise RuntimeError("A avaliação deve incluir todas as notas de teste.")
    relevant_users, relevant_items = np.nonzero(test >= RELEVANCE)
    relevant = [(str(user), str(item), RELEVANCE) for user, item in zip(relevant_users, relevant_items)]
    results = []
    for i, k in enumerate(neighbors):
        ranking = evaluate_ranking(
            relevant, lambda user, n: (str(item) for item in rankings[i, int(user), :n] if item >= 0),
            n=top_n, like_threshold=RELEVANCE,
        )
        residuals = errors[i].tolist()
        results.append({
            "neighbors": k, "precision": ranking["precision"], "recall": ranking["recall"],
            "mae": mae(residuals), "mse": mse(residuals),
            "users_with_relevant_test": ranking["users"],
            "test_ratings": int(expected), "fallback_predictions": int(expected - with_neighbors[i]),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neighbors", type=int, nargs="+", default=[5, 10, 20, 40], metavar="K")
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "results.json")
    args = parser.parse_args()
    if min(*args.neighbors, args.top_n, args.batch_size) < 1 or args.seed < 0:
        parser.error("Vizinhos, top-n e tamanho do lote devem ser positivos. Use uma semente não negativa.")
    if len(set(args.neighbors)) < 2:
        parser.error("Informe pelo menos dois números diferentes de vizinhos.")
    neighbors = sorted(set(args.neighbors))
    device_name = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA indisponível. Use --device cpu ou --device auto.")
    device = torch.device(device_name)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.set_float32_matmul_precision("highest")

    started = perf_counter()
    print(f"Preparando o MovieLens 1M em {args.archive}...", flush=True)
    try:
        ratings = load_ratings(verified_archive(args.archive))
        train, test = split_ratings(ratings, args.seed)
    except (OSError, ValueError, BadZipFile) as exc:
        parser.exit(1, f"Falha ao preparar o MovieLens 1M: {exc}\n")
    n_train, n_test = (int(np.count_nonzero(part)) for part in (train, test))
    print(f"{len(ratings):,} avaliações | {train.shape[0]:,} usuários | {train.shape[1]:,} filmes")
    print(f"Treino: {n_train:,} | Teste: {n_test:,} | Semente: {args.seed}", flush=True)
    print(f"Calculando similaridades no treino em {device}...", flush=True)
    model = ItemBasedKNN(train, device, MIN_COMMON)
    print(f"Avaliando K = {neighbors} com Top-{args.top_n} fixo...", flush=True)
    results = evaluate(model, train, test, neighbors, args.top_n, args.batch_size)
    report = {
        "dataset": "MovieLens 1M", "source": URL, "archive_sha256": SHA256,
        "ratings": len(ratings), "users": train.shape[0], "movies_with_ratings": train.shape[1],
        "train_ratings": n_train, "test_ratings": n_test, "seed": args.seed,
        "top_n": args.top_n, "relevance_threshold": RELEVANCE, "min_common": MIN_COMMON,
        "device": str(device), "torch": torch.__version__, "numpy": np.__version__,
        "elapsed_seconds": round(perf_counter() - started, 2), "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(f"\n{'K':>4} {'Precision@' + str(args.top_n):>13} {'Recall@' + str(args.top_n):>11} "
          f"{'MAE':>9} {'MSE':>9} {'Sem vizinho':>12}")
    for row in results:
        print(f"{row['neighbors']:>4} {row['precision']:>13.6f} {row['recall']:>11.6f} "
              f"{row['mae']:>9.6f} {row['mse']:>9.6f} {row['fallback_predictions']:>12}")
    print(f"\nResultados gravados em {args.output}")


if __name__ == "__main__":
    main()
