from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse import load_npz

from steamrecs.db import connect
from steamrecs.steam_api import SteamClient, SteamPrivacyError


@dataclass(frozen=True)
class Contribution:
    appid: int
    score: float
    similarity: float
    user_weight: float


@dataclass(frozen=True)
class Recommendation:
    appid: int
    score: float
    contributions: list[Contribution]


@dataclass(frozen=True)
class RecommendationResult:
    source: str
    recommendations: list[Recommendation]
    matched_games: int
    total_games: int


def playtime_weight(playtime_forever_minutes: int, playtime_2weeks_minutes: int = 0) -> float:
    hours = max(float(playtime_forever_minutes), 0.0) / 60.0
    recent_hours = max(float(playtime_2weeks_minutes), 0.0) / 60.0
    return float(np.log1p(hours) + 0.5 * np.log1p(recent_hours))


def score_from_user_vector(
    *,
    liked,
    model,
    idx_to_item: dict[int, int],
    item_user,
    limit: int,
    explain_top_n: int,
) -> list[Recommendation]:
    owned_item_idxs = set(liked.indices.tolist())
    scores: dict[int, float] = defaultdict(float)
    contributions: dict[int, list[Contribution]] = defaultdict(list)

    for item_idx, weight in zip(liked.indices, liked.data):
        distances, neighbor_idxs = model.kneighbors(item_user[int(item_idx)], return_distance=True)
        for distance, neighbor_idx in zip(distances[0], neighbor_idxs[0]):
            if neighbor_idx == item_idx or neighbor_idx in owned_item_idxs:
                continue
            similarity = 1.0 - float(distance)
            if similarity > 0:
                contribution_score = similarity * float(weight)
                neighbor_idx = int(neighbor_idx)
                scores[neighbor_idx] += contribution_score
                contributions[neighbor_idx].append(
                    Contribution(
                        appid=int(idx_to_item[int(item_idx)]),
                        score=contribution_score,
                        similarity=similarity,
                        user_weight=float(weight),
                    )
                )

    ranked = sorted(scores.items(), key=lambda row: row[1], reverse=True)[:limit]
    recommendations = []
    for item_idx, score in ranked:
        top_contributions = sorted(
            contributions[item_idx],
            key=lambda contribution: contribution.score,
            reverse=True,
        )[:explain_top_n]
        recommendations.append(
            Recommendation(
                appid=int(idx_to_item[item_idx]),
                score=float(score),
                contributions=top_contributions,
            )
        )
    return recommendations


def load_artifact(artifact_path: Path) -> dict:
    artifact = joblib.load(artifact_path)
    artifact["user_item"] = load_npz(artifact["matrix_path"]).tocsr()
    artifact["item_user"] = artifact["user_item"].T.tocsr()
    return artifact


def build_external_user_vector(games: list[dict], item_to_idx: dict[int, int]) -> tuple[csr_matrix, int]:
    cols = []
    data = []
    for game in games:
        appid = int(game["appid"])
        item_idx = item_to_idx.get(appid)
        if item_idx is None:
            continue
        weight = playtime_weight(
            int(game.get("playtime_forever", 0) or 0),
            int(game.get("playtime_2weeks", 0) or 0),
        )
        if weight <= 0:
            continue
        cols.append(item_idx)
        data.append(np.float32(weight))

    vector = csr_matrix(
        (np.array(data, dtype=np.float32), ([0] * len(cols), cols)),
        shape=(1, len(item_to_idx)),
    )
    return vector, len(cols)


def build_manual_user_vector(appids: list[int], item_to_idx: dict[int, int]) -> tuple[csr_matrix, int]:
    games = [
        {
            "appid": appid,
            "playtime_forever": 600,
            "playtime_2weeks": 0,
        }
        for appid in appids
    ]
    return build_external_user_vector(games, item_to_idx)


def recommend_for_user(
    artifact_path: Path,
    steamid: str | None,
    limit: int,
    explain_top_n: int = 3,
    fetch_external: bool = True,
    manual_appids: list[int] | None = None,
) -> RecommendationResult:
    artifact = load_artifact(artifact_path)
    user_to_idx = artifact["user_to_idx"]
    item_to_idx = artifact["item_to_idx"]
    model = artifact["model"]
    user_item = artifact["user_item"]
    item_user = artifact["item_user"]

    if manual_appids:
        liked, matched_games = build_manual_user_vector(manual_appids, item_to_idx)
        if liked.nnz == 0:
            raise SystemExit("None of the provided --games appids exist in the trained model.")
        recommendations = score_from_user_vector(
            liked=liked,
            model=model,
            idx_to_item=artifact["idx_to_item"],
            item_user=item_user,
            limit=limit,
            explain_top_n=explain_top_n,
        )
        return RecommendationResult(
            source="manual_games",
            recommendations=recommendations,
            matched_games=matched_games,
            total_games=len(manual_appids),
        )

    if steamid is None:
        raise SystemExit("Provide a steamid or use --games with comma-separated appids.")

    if steamid in user_to_idx:
        liked = user_item[user_to_idx[steamid]]
        recommendations = score_from_user_vector(
            liked=liked,
            model=model,
            idx_to_item=artifact["idx_to_item"],
            item_user=item_user,
            limit=limit,
            explain_top_n=explain_top_n,
        )
        return RecommendationResult(
            source="trained_user",
            recommendations=recommendations,
            matched_games=int(liked.nnz),
            total_games=int(liked.nnz),
        )

    if not fetch_external:
        raise SystemExit(f"{steamid} is not in the trained model.")

    try:
        games = SteamClient().get_owned_games(steamid)
    except SteamPrivacyError as exc:
        raise SystemExit(f"{steamid} is not in the trained model and their owned games are private.") from exc

    liked, matched_games = build_external_user_vector(games, item_to_idx)
    if liked.nnz == 0:
        raise SystemExit(
            f"{steamid} is not in the trained model. Steam returned {len(games)} games, "
            "but none had positive playtime overlap with the trained model."
        )

    recommendations = score_from_user_vector(
        liked=liked,
        model=model,
        idx_to_item=artifact["idx_to_item"],
        item_user=item_user,
        limit=limit,
        explain_top_n=explain_top_n,
    )
    return RecommendationResult(
        source="external_public_library",
        recommendations=recommendations,
        matched_games=matched_games,
        total_games=len(games),
    )


def get_game_names(appids: list[int]) -> dict[int, str]:
    if not appids:
        return {}
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT appid, name
            FROM games
            WHERE appid = ANY(%s)
            """,
            (appids,),
        ).fetchall()
    return {int(row["appid"]): row["name"] or "Unknown" for row in rows}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recommend games for a known crawled user.")
    parser.add_argument("steamid", nargs="?")
    parser.add_argument("--artifact", default="artifacts/itemknn.joblib")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--explain", action="store_true", help="Show top source games behind each recommendation.")
    parser.add_argument("--explain-top-n", type=int, default=3, help="Number of source games to show per recommendation.")
    parser.add_argument(
        "--games",
        help="Comma-separated Steam appids for manual cold-start recommendations, e.g. 730,252950,1172470.",
    )
    parser.add_argument(
        "--no-fetch-external",
        action="store_true",
        help="Only recommend for users already present in the trained artifact.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manual_appids = None
    if args.games:
        manual_appids = [int(value.strip()) for value in args.games.split(",") if value.strip()]

    result = recommend_for_user(
        Path(args.artifact),
        args.steamid,
        args.limit,
        explain_top_n=args.explain_top_n,
        fetch_external=not args.no_fetch_external,
        manual_appids=manual_appids,
    )
    recommendations = result.recommendations
    appids = [recommendation.appid for recommendation in recommendations]
    print(
        f"source={result.source} "
        f"matched_games={result.matched_games} "
        f"total_games={result.total_games}"
    )
    appids.extend(
        contribution.appid
        for recommendation in recommendations
        for contribution in recommendation.contributions
    )
    names = get_game_names(appids)
    for rank, recommendation in enumerate(recommendations, start=1):
        print(
            f"{rank}. {recommendation.appid}\t"
            f"{names.get(recommendation.appid, 'Unknown')}\t"
            f"score={np.round(recommendation.score, 4)}"
        )
        if args.explain:
            for contribution in recommendation.contributions:
                print(
                    "   because of "
                    f"{names.get(contribution.appid, 'Unknown')} "
                    f"(source_appid={contribution.appid}, "
                    f"similarity={contribution.similarity:.3f}, "
                    f"contribution={contribution.score:.3f})"
                )


if __name__ == "__main__":
    main()
