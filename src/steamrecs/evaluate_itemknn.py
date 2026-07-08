from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np
import pandas as pd

from steamrecs.train_itemknn import apply_filters, build_matrix, load_interactions, train_knn


def train_test_split_one_per_user(df: pd.DataFrame, seed: int, sample_users: int | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    test_rows = []

    user_ids = sorted(df["steamid"].astype(str).unique())
    if sample_users is not None and sample_users < len(user_ids):
        user_ids = sorted(rng.choice(user_ids, size=sample_users, replace=False).tolist())

    for steamid in user_ids:
        user_rows = df[df["steamid"].astype(str) == steamid]
        if len(user_rows) < 2:
            continue
        weights = user_rows["playtime_weight"].astype(float).to_numpy()
        probabilities = weights / weights.sum() if weights.sum() > 0 else None
        row_position = int(rng.choice(np.arange(len(user_rows)), p=probabilities))
        test_rows.append(user_rows.iloc[row_position])

    if not test_rows:
        raise SystemExit("No users had enough interactions for evaluation.")

    test_df = pd.DataFrame(test_rows)
    heldout_pairs = set(zip(test_df["steamid"].astype(str), test_df["appid"].astype(int)))
    train_df = df[
        ~df.apply(lambda row: (str(row["steamid"]), int(row["appid"])) in heldout_pairs, axis=1)
    ].copy()
    return train_df, test_df


def precompute_neighbors(user_item, neighbors: int) -> tuple[np.ndarray, np.ndarray]:
    model = train_knn(user_item, neighbors)
    item_user = user_item.T.tocsr()
    distances, neighbor_idxs = model.kneighbors(item_user, return_distance=True)
    similarities = 1.0 - distances
    return neighbor_idxs, similarities


def recommend_itemknn(
    user_idx: int,
    user_item,
    neighbor_idxs: np.ndarray,
    similarities: np.ndarray,
    limit: int,
) -> list[int]:
    liked = user_item[user_idx]
    owned = set(int(idx) for idx in liked.indices)
    scores: dict[int, float] = defaultdict(float)

    for item_idx, weight in zip(liked.indices, liked.data):
        for neighbor_idx, similarity in zip(neighbor_idxs[int(item_idx)], similarities[int(item_idx)]):
            neighbor_idx = int(neighbor_idx)
            if neighbor_idx == int(item_idx) or neighbor_idx in owned or similarity <= 0:
                continue
            scores[neighbor_idx] += float(similarity) * float(weight)

    return [item_idx for item_idx, _score in sorted(scores.items(), key=lambda row: row[1], reverse=True)[:limit]]


def popularity_ranking(train_df: pd.DataFrame, item_to_idx: dict[int, int]) -> list[int]:
    weighted = train_df.copy()
    weighted["model_weight"] = weighted["playtime_weight"].astype(float) * weighted["depth_weight"].astype(float)
    popularity = (
        weighted.groupby("appid")["model_weight"]
        .sum()
        .sort_values(ascending=False)
    )
    return [item_to_idx[int(appid)] for appid in popularity.index if int(appid) in item_to_idx]


def recommend_popularity(user_idx: int, user_item, ranking: list[int], limit: int) -> list[int]:
    owned = set(int(idx) for idx in user_item[user_idx].indices)
    recs = []
    for item_idx in ranking:
        if item_idx not in owned:
            recs.append(item_idx)
        if len(recs) == limit:
            break
    return recs


def rank_metrics(recs: list[int], heldout_idx: int, k: int) -> tuple[float, float, float]:
    top_k = recs[:k]
    if heldout_idx not in top_k:
        return 0.0, 0.0, 0.0
    rank = top_k.index(heldout_idx) + 1
    hit = 1.0
    mrr = 1.0 / rank
    ndcg = 1.0 / np.log2(rank + 1)
    return hit, mrr, ndcg


def evaluate_recommender(
    *,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    user_item,
    user_to_idx: dict[str, int],
    item_to_idx: dict[int, int],
    neighbors: int,
    k_values: list[int],
) -> dict[str, dict[int, dict[str, float]]]:
    max_k = max(k_values)
    neighbor_idxs, similarities = precompute_neighbors(user_item, neighbors)
    popularity = popularity_ranking(train_df, item_to_idx)

    metrics = {
        "itemknn": {k: {"hit": 0.0, "mrr": 0.0, "ndcg": 0.0} for k in k_values},
        "popularity": {k: {"hit": 0.0, "mrr": 0.0, "ndcg": 0.0} for k in k_values},
    }
    recommended_items = {"itemknn": set(), "popularity": set()}
    evaluated = 0

    for row in test_df.itertuples(index=False):
        steamid = str(row.steamid)
        appid = int(row.appid)
        if steamid not in user_to_idx or appid not in item_to_idx:
            continue

        user_idx = user_to_idx[steamid]
        heldout_idx = item_to_idx[appid]
        itemknn_recs = recommend_itemknn(user_idx, user_item, neighbor_idxs, similarities, max_k)
        popularity_recs = recommend_popularity(user_idx, user_item, popularity, max_k)
        recommended_items["itemknn"].update(itemknn_recs)
        recommended_items["popularity"].update(popularity_recs)

        for k in k_values:
            for name, recs in [("itemknn", itemknn_recs), ("popularity", popularity_recs)]:
                hit, mrr, ndcg = rank_metrics(recs, heldout_idx, k)
                metrics[name][k]["hit"] += hit
                metrics[name][k]["mrr"] += mrr
                metrics[name][k]["ndcg"] += ndcg
        evaluated += 1

    if evaluated == 0:
        raise SystemExit("No held-out users could be evaluated after train/test filtering.")

    for name in metrics:
        for k in k_values:
            for metric_name in metrics[name][k]:
                metrics[name][k][metric_name] /= evaluated
            metrics[name][k]["coverage"] = len(recommended_items[name]) / max(1, user_item.shape[1])
            metrics[name][k]["evaluated_users"] = float(evaluated)
    return metrics


def parse_k_values(raw: str) -> list[int]:
    values = sorted({int(value.strip()) for value in raw.split(",") if value.strip()})
    if not values or any(value < 1 for value in values):
        raise argparse.ArgumentTypeError("Use positive comma-separated integers, e.g. 10,20,50")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate item-item KNN against a popularity baseline.")
    parser.add_argument("--neighbors", type=int, default=50)
    parser.add_argument("--min-games-per-user", type=int, default=5)
    parser.add_argument("--min-users-per-game", type=int, default=5)
    parser.add_argument("--k", type=parse_k_values, default=parse_k_values("10,20,50"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-users", type=int, default=None, help="Optional user sample for faster test runs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_interactions()
    print(f"raw interactions: {len(df)}")
    if df.empty:
        raise SystemExit("No interactions found.")

    df = apply_filters(df, args.min_games_per_user, args.min_users_per_game)
    print(
        "filtered interactions:",
        len(df),
        "users:",
        df["steamid"].nunique(),
        "games:",
        df["appid"].nunique(),
    )
    if df.empty:
        raise SystemExit("No data after filters.")

    train_df, test_df = train_test_split_one_per_user(df, args.seed, args.sample_users)
    train_df = apply_filters(train_df, args.min_games_per_user - 1, args.min_users_per_game)
    user_item, user_to_idx, item_to_idx, _idx_to_user, _idx_to_item = build_matrix(train_df)
    print(
        "evaluation train:",
        len(train_df),
        "users:",
        len(user_to_idx),
        "games:",
        len(item_to_idx),
        "heldout:",
        len(test_df),
    )

    metrics = evaluate_recommender(
        train_df=train_df,
        test_df=test_df,
        user_item=user_item,
        user_to_idx=user_to_idx,
        item_to_idx=item_to_idx,
        neighbors=args.neighbors,
        k_values=args.k,
    )

    print("\nmetric\tk\titemknn\tpopularity\tlift")
    for k in args.k:
        for metric_name in ["hit", "mrr", "ndcg", "coverage"]:
            itemknn_value = metrics["itemknn"][k][metric_name]
            popularity_value = metrics["popularity"][k][metric_name]
            lift = (
                ((itemknn_value / popularity_value) - 1.0) * 100.0
                if popularity_value > 0
                else float("inf")
            )
            print(
                f"{metric_name}@{k}\t{k}\t"
                f"{itemknn_value:.4f}\t{popularity_value:.4f}\t{lift:.1f}%"
            )
    evaluated = int(metrics["itemknn"][args.k[0]]["evaluated_users"])
    print(f"\nevaluated users: {evaluated}")


if __name__ == "__main__":
    main()
