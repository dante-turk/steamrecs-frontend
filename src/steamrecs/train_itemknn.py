from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix, save_npz
from sklearn.neighbors import NearestNeighbors

from steamrecs.db import connect


def load_interactions() -> pd.DataFrame:
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT steamid, appid, depth, depth_weight, playtime_weight,
                   playtime_forever_minutes, playtime_2weeks_minutes
            FROM training_interactions
            WHERE playtime_weight > 0
            """,
        ).fetchall()
    return pd.DataFrame([dict(row) for row in rows])


def apply_filters(df: pd.DataFrame, min_games_per_user: int, min_users_per_game: int) -> pd.DataFrame:
    filtered = df.copy()
    for _ in range(2):
        user_counts = filtered.groupby("steamid")["appid"].count()
        keep_users = user_counts[user_counts >= min_games_per_user].index
        filtered = filtered[filtered["steamid"].isin(keep_users)]

        game_counts = filtered.groupby("appid")["steamid"].count()
        keep_games = game_counts[game_counts >= min_users_per_game].index
        filtered = filtered[filtered["appid"].isin(keep_games)]
    return filtered


def build_matrix(df: pd.DataFrame) -> tuple[csr_matrix, dict[str, int], dict[int, int], dict[int, str], dict[int, int]]:
    user_ids = sorted(df["steamid"].astype(str).unique())
    appids = sorted(df["appid"].astype(int).unique())

    user_to_idx = {steamid: idx for idx, steamid in enumerate(user_ids)}
    item_to_idx = {appid: idx for idx, appid in enumerate(appids)}
    idx_to_user = {idx: steamid for steamid, idx in user_to_idx.items()}
    idx_to_item = {idx: appid for appid, idx in item_to_idx.items()}

    rows = df["steamid"].astype(str).map(user_to_idx).to_numpy()
    cols = df["appid"].astype(int).map(item_to_idx).to_numpy()
    weights = (df["playtime_weight"].astype(float) * df["depth_weight"].astype(float)).to_numpy(dtype=np.float32)

    user_item = coo_matrix((weights, (rows, cols)), shape=(len(user_to_idx), len(item_to_idx)))
    return user_item.tocsr(), user_to_idx, item_to_idx, idx_to_user, idx_to_item


def train_knn(user_item: csr_matrix, neighbors: int) -> NearestNeighbors:
    item_user = user_item.T.tocsr()
    neighbor_count = min(neighbors + 1, item_user.shape[0])
    model = NearestNeighbors(n_neighbors=neighbor_count, metric="cosine", algorithm="brute")
    model.fit(item_user)
    return model


def save_artifacts(
    output: Path,
    model: NearestNeighbors,
    user_item: csr_matrix,
    user_to_idx: dict[str, int],
    item_to_idx: dict[int, int],
    idx_to_user: dict[int, str],
    idx_to_item: dict[int, int],
    params: dict,
) -> None:
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    matrix_path = output.with_suffix(".user_item.npz")
    save_npz(matrix_path, user_item)
    joblib.dump(
        {
            "model_type": "item_item_knn",
            "model": model,
            "matrix_path": str(matrix_path),
            "user_to_idx": user_to_idx,
            "item_to_idx": item_to_idx,
            "idx_to_user": idx_to_user,
            "idx_to_item": idx_to_item,
            "params": params,
        },
        output,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train sparse item-item KNN recommendations.")
    parser.add_argument("--output", default="artifacts/itemknn.joblib")
    parser.add_argument("--neighbors", type=int, default=50)
    parser.add_argument("--min-games-per-user", type=int, default=5)
    parser.add_argument("--min-users-per-game", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_interactions()
    print(f"raw interactions: {len(df)}")
    if df.empty:
        raise SystemExit("No training interactions found. Crawl more public users first.")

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
        raise SystemExit("No training data after filters.")

    user_item, user_to_idx, item_to_idx, idx_to_user, idx_to_item = build_matrix(df)
    model = train_knn(user_item, args.neighbors)
    save_artifacts(
        Path(args.output),
        model,
        user_item,
        user_to_idx,
        item_to_idx,
        idx_to_user,
        idx_to_item,
        vars(args),
    )
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
