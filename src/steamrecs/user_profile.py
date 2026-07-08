from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity

from steamrecs.db import connect


def get_user_header(steamid: str) -> dict | None:
    with connect() as conn:
        row = conn.execute(
            """
            SELECT steamid, persona_name, is_public, min_depth, last_fetched_at
            FROM users
            WHERE steamid = %s
            """,
            (steamid,),
        ).fetchone()
    return dict(row) if row else None


def get_library_rows(steamid: str) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            """
            WITH game_stats AS (
                SELECT
                    appid,
                    COUNT(*) AS network_players,
                    AVG(playtime_forever_minutes) / 60.0 AS avg_network_hours,
                    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY playtime_forever_minutes) / 60.0 AS median_network_hours
                FROM user_games
                GROUP BY appid
            )
            SELECT
                ug.appid,
                g.name,
                ug.playtime_forever_minutes / 60.0 AS hours,
                ug.playtime_2weeks_minutes / 60.0 AS recent_hours,
                gs.network_players,
                gs.avg_network_hours,
                gs.median_network_hours
            FROM user_games ug
            JOIN games g ON g.appid = ug.appid
            JOIN game_stats gs ON gs.appid = ug.appid
            WHERE ug.steamid = %s
            ORDER BY ug.playtime_forever_minutes DESC
            """,
            (steamid,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_network_summary() -> dict:
    with connect() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(DISTINCT steamid) AS users_with_games,
                COUNT(*) AS interactions,
                AVG(game_count) AS avg_games_per_user,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY game_count) AS median_games_per_user,
                AVG(total_hours) AS avg_hours_per_user,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY total_hours) AS median_hours_per_user
            FROM (
                SELECT
                    steamid,
                    COUNT(*) AS game_count,
                    SUM(playtime_forever_minutes) / 60.0 AS total_hours
                FROM user_games
                GROUP BY steamid
            ) user_stats
            """
        ).fetchone()
    return dict(row)


def percentile(value: float, population: list[float]) -> float:
    if not population:
        return 0.0
    return 100.0 * sum(item <= value for item in population) / len(population)


def get_user_stat_populations() -> dict[str, list[float]]:
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT
                COUNT(*) AS game_count,
                SUM(playtime_forever_minutes) / 60.0 AS total_hours,
                AVG(playtime_forever_minutes) / 60.0 AS avg_hours_per_game
            FROM user_games
            GROUP BY steamid
            """
        ).fetchall()
    return {
        "game_count": [float(row["game_count"]) for row in rows],
        "total_hours": [float(row["total_hours"]) for row in rows],
        "avg_hours_per_game": [float(row["avg_hours_per_game"]) for row in rows],
    }


def classify_profile(game_count: int, total_hours: float, avg_hours_per_game: float) -> list[str]:
    labels = []
    if game_count >= 100:
        labels.append("broad library explorer")
    elif game_count >= 40:
        labels.append("moderate library explorer")
    else:
        labels.append("focused library")

    if avg_hours_per_game >= 40:
        labels.append("deep-investment player")
    elif avg_hours_per_game >= 15:
        labels.append("balanced depth player")
    else:
        labels.append("sampler")

    if total_hours >= 2000:
        labels.append("high-volume player")
    elif total_hours >= 500:
        labels.append("active player")
    return labels


def top_rows(rows: list[dict], key: str, limit: int) -> list[dict]:
    return sorted(rows, key=lambda row: float(row[key] or 0), reverse=True)[:limit]


def safe_text(value: object) -> str:
    text = str(value)
    return text.encode("ascii", errors="replace").decode("ascii")


def signature_games(rows: list[dict], limit: int, min_network_players: int) -> list[dict]:
    scored = []
    for row in rows:
        network_players = int(row["network_players"] or 0)
        if network_players < min_network_players:
            continue
        hours = float(row["hours"] or 0)
        network_players_float = max(float(network_players), 1.0)
        avg_network_hours = max(float(row["avg_network_hours"] or 0), 0.1)
        lift = hours / avg_network_hours
        rarity = 1.0 / np.log1p(network_players_float)
        signature_score = np.log1p(hours) * lift * rarity
        scored.append({**row, "lift": lift, "signature_score": signature_score})
    return sorted(scored, key=lambda row: row["signature_score"], reverse=True)[:limit]


def similar_users_from_artifact(artifact_path: Path, steamid: str, limit: int) -> list[tuple[str, float]]:
    if not artifact_path.exists():
        return []
    artifact = joblib.load(artifact_path)
    user_to_idx = artifact["user_to_idx"]
    idx_to_user = artifact["idx_to_user"]
    if steamid not in user_to_idx:
        return []

    user_item = load_npz(artifact["matrix_path"]).tocsr()
    user_idx = user_to_idx[steamid]
    similarities = cosine_similarity(user_item[user_idx], user_item).ravel()
    similarities[user_idx] = -1.0
    top_idxs = np.argsort(similarities)[::-1][:limit]
    return [(idx_to_user[int(idx)], float(similarities[int(idx)])) for idx in top_idxs if similarities[int(idx)] > 0]


def user_names(steamids: list[str]) -> dict[str, str]:
    if not steamids:
        return {}
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT steamid, persona_name
            FROM users
            WHERE steamid = ANY(%s)
            """,
            (steamids,),
        ).fetchall()
    return {str(row["steamid"]): row["persona_name"] or "Unknown" for row in rows}


def fmt_hours(value: float) -> str:
    return f"{value:,.1f}h"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a Steam user taste profile from crawled playtime data.")
    parser.add_argument("steamid")
    parser.add_argument("--artifact", default="artifacts/itemknn.joblib")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--similar-users", type=int, default=5)
    parser.add_argument("--min-signature-players", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    header = get_user_header(args.steamid)
    if header is None:
        raise SystemExit(f"{args.steamid} is not in the database.")

    rows = get_library_rows(args.steamid)
    if not rows:
        raise SystemExit(f"{args.steamid} has no stored user_games rows.")

    total_hours = sum(float(row["hours"] or 0) for row in rows)
    recent_hours = sum(float(row["recent_hours"] or 0) for row in rows)
    game_count = len(rows)
    avg_hours_per_game = total_hours / game_count
    populations = get_user_stat_populations()
    network = get_network_summary()
    labels = classify_profile(game_count, total_hours, avg_hours_per_game)

    print(f"# Taste Profile: {safe_text(header['persona_name'] or args.steamid)}")
    print(f"steamid: {args.steamid}")
    print(f"depth: {header['min_depth']}  public: {header['is_public']}  last_fetched: {header['last_fetched_at']}")
    print()
    print("## Summary")
    print(f"games stored: {game_count} ({percentile(game_count, populations['game_count']):.1f} percentile)")
    print(f"total playtime: {fmt_hours(total_hours)} ({percentile(total_hours, populations['total_hours']):.1f} percentile)")
    print(f"avg hours/game: {fmt_hours(avg_hours_per_game)} ({percentile(avg_hours_per_game, populations['avg_hours_per_game']):.1f} percentile)")
    print(f"recent 2-week playtime: {fmt_hours(recent_hours)}")
    print(f"profile labels: {', '.join(labels)}")
    print(
        "network comparison: "
        f"{int(network['users_with_games'])} users with games, "
        f"median {float(network['median_games_per_user']):.1f} games/user, "
        f"median {fmt_hours(float(network['median_hours_per_user']))}/user"
    )

    print("\n## Top Played Games")
    for idx, row in enumerate(top_rows(rows, "hours", args.limit), start=1):
        print(f"{idx}. {safe_text(row['name'])} ({row['appid']}) - {fmt_hours(float(row['hours']))}")

    print("\n## Signature Games")
    print("Games where this user plays much more than the crawled network average.")
    for idx, row in enumerate(signature_games(rows, args.limit, args.min_signature_players), start=1):
        print(
            f"{idx}. {safe_text(row['name'])} ({row['appid']}) - "
            f"{fmt_hours(float(row['hours']))}, "
            f"{row['lift']:.1f}x network avg, "
            f"{int(row['network_players'])} network players"
        )

    print("\n## Recently Active")
    recent = [row for row in top_rows(rows, "recent_hours", args.limit) if float(row["recent_hours"] or 0) > 0]
    if recent:
        for idx, row in enumerate(recent, start=1):
            print(f"{idx}. {safe_text(row['name'])} ({row['appid']}) - {fmt_hours(float(row['recent_hours']))} in last 2 weeks")
    else:
        print("No recent playtime stored.")

    similar = similar_users_from_artifact(Path(args.artifact), args.steamid, args.similar_users)
    print("\n## Similar Crawled Users")
    if similar:
        names = user_names([steamid for steamid, _score in similar])
        for idx, (steamid, score) in enumerate(similar, start=1):
            print(f"{idx}. {safe_text(names.get(steamid, 'Unknown'))} ({steamid}) - cosine={score:.3f}")
    else:
        print("No similar users available. Train the model or choose a user included in the artifact.")


if __name__ == "__main__":
    main()
