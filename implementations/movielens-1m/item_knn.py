"""Batched version of the course's adjusted-cosine ItemBasedKNN."""

import numpy as np
import torch


class ItemBasedKNN:
    def __init__(self, train: np.ndarray, device: torch.device, min_common: int = 2):
        ratings = torch.from_numpy(train).to(device)
        known = (ratings > 0).to(ratings.dtype)
        counts = known.sum(dim=1, keepdim=True)
        self.user_means = torch.where(
            counts > 0, ratings.sum(dim=1, keepdim=True) / counts.clamp_min(1),
            ratings.sum() / counts.sum(),
        )
        self.catalog = known.any(dim=0)

        # Center ratings by user. The squared norms below are restricted
        # to the users who rated both movies, as in the course implementation.
        centered = (ratings - self.user_means) * known
        squared_norms = centered.square().T @ known
        denominator = (squared_norms * squared_norms.T).sqrt()
        overlap = (known.T @ known) >= min_common
        similar = (centered.T @ centered) / denominator.clamp_min(torch.finfo(ratings.dtype).tiny)
        self.similarities = torch.where(overlap & (denominator > 0), similar.clamp(0, 1), 0.0)
        self.device = device

    def predict(self, history: np.ndarray, users: np.ndarray,
                neighbors: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return scores and a mask of estimates with at least one neighbor."""
        seen_counts = np.count_nonzero(history, axis=1)
        width = max(1, int(seen_counts.max()))
        row, item = np.nonzero(history)
        positions = np.arange(len(item)) - np.repeat(seen_counts.cumsum() - seen_counts, seen_counts)
        columns = np.zeros((len(users), width), dtype=np.int64)
        values = np.zeros((len(users), width), dtype=history.dtype)
        columns[row, positions] = item
        values[row, positions] = history[row, item]

        indices = torch.from_numpy(columns).to(self.device)
        values = torch.from_numpy(values).to(self.device)
        similarities = self.similarities[:, indices].permute(1, 0, 2).contiguous()
        similarities.masked_fill_(values[:, None, :] == 0, 0)
        weights, order = similarities.sort(dim=-1, descending=True, stable=True)
        last = min(max(neighbors), width)
        weights = weights[..., :last].double()
        neighbor_ratings = values.gather(1, order[..., :last].reshape(len(users), -1)).reshape(weights.shape)
        cutoffs = torch.tensor([min(k, width) - 1 for k in neighbors], device=self.device)
        totals = weights.cumsum(dim=-1).index_select(-1, cutoffs).permute(2, 0, 1)
        weighted = (weights * neighbor_ratings).cumsum(dim=-1).index_select(-1, cutoffs).permute(2, 0, 1)
        available = totals > 0
        means = self.user_means[torch.from_numpy(users).to(self.device)]
        scores = torch.where(available, weighted / totals.clamp_min(torch.finfo(totals.dtype).tiny), means)
        return scores.clamp(1, 5), available
