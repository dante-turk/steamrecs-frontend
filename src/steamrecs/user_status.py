from __future__ import annotations

import argparse
from pathlib import Path

import joblib

from steamrecs.db import connect


def db_user_status(steamid: str) -> dict:
    with connect() as conn:
        user = conn.execute(
            """
            SELECT steamid, persona_name, is_public, min_depth, last_fetched_at
            FROM users
            WHERE steamid = %s
            """,
            (steamid,),
        ).fetchone()
        game_count = conn.execute(
            """
            SELECT COUNT(*) AS n
            FROM user_games
            WHERE steamid = %s
            """,
            (steamid,),
        ).fetchone()["n"]
        training_count = conn.execute(
            """
            SELECT COUNT(*) AS n
            FROM training_interactions
            WHERE steamid = %s
            """,
            (steamid,),
        ).fetchone()["n"]
    return {
        "user": dict(user) if user else None,
        "game_count": game_count,
        "training_count": training_count,
    }


def artifact_user_status(artifact_path: Path, steamid: str) -> dict:
    if not artifact_path.exists():
        return {"artifact_exists": False, "in_model": False}
    artifact = joblib.load(artifact_path)
    user_to_idx = artifact["user_to_idx"]
    return {
        "artifact_exists": True,
        "in_model": steamid in user_to_idx,
        "model_users": len(user_to_idx),
        "model_games": len(artifact["item_to_idx"]),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect whether a user is usable for recommendations.")
    parser.add_argument("steamid")
    parser.add_argument("--artifact", default="artifacts/itemknn.joblib")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    db_status = db_user_status(args.steamid)
    artifact_status = artifact_user_status(Path(args.artifact), args.steamid)

    user = db_status["user"]
    if user is None:
        print(f"steamid: {args.steamid}")
        print("database: not found")
    else:
        print(f"steamid: {user['steamid']}")
        print(f"name: {user['persona_name'] or 'Unknown'}")
        print(f"public: {user['is_public']}")
        print(f"depth: {user['min_depth']}")
        print(f"last fetched: {user['last_fetched_at']}")
        print(f"user_games rows: {db_status['game_count']}")
        print(f"training_interactions rows: {db_status['training_count']}")

    print(f"artifact exists: {artifact_status['artifact_exists']}")
    if artifact_status["artifact_exists"]:
        print(f"in trained model: {artifact_status['in_model']}")
        print(f"model users: {artifact_status['model_users']}")
        print(f"model games: {artifact_status['model_games']}")


if __name__ == "__main__":
    main()
