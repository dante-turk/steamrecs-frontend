from __future__ import annotations

import json
import math
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from urllib.parse import urlencode
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
GAME_NAMES = ROOT / "artifacts" / "game_names.json"
ITEM_NEIGHBORS = ROOT / "artifacts" / "item_neighbors.json"


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_game_names() -> dict[str, str]:
    return load_json(GAME_NAMES)


def load_item_neighbors() -> dict[str, list[dict]]:
    return load_json(ITEM_NEIGHBORS)


def playtime_weight(minutes: int) -> float:
    return math.log1p(max(minutes, 0) / 60.0)


def fetch_owned_games(steamid: str) -> list[dict]:
    api_key = os.environ.get("STEAM_API_KEY")
    if not api_key:
        raise RuntimeError("STEAM_API_KEY is not configured. Use manual app IDs or set the Vercel env var.")
    params = urlencode(
        {
            "key": api_key,
            "steamid": steamid,
            "include_appinfo": 1,
            "include_played_free_games": 1,
        }
    )
    url = f"https://api.steampowered.com/IPlayerService/GetOwnedGames/v0001/?{params}"
    with urlopen(url, timeout=20) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload.get("response", {}).get("games", []) or []


def source_games_from_query(query: dict[str, list[str]], neighbors: dict[str, list[dict]]) -> tuple[str, list[dict], int]:
    games = query.get("games", [""])[0].strip()
    steamid = query.get("steamid", [""])[0].strip()
    if games:
        appids = [value.strip() for value in games.split(",") if value.strip()]
        source = [
            {
                "appid": appid,
                "weight": playtime_weight(600),
            }
            for appid in appids
            if appid in neighbors
        ]
        return "manual_games", source, len(appids)
    if steamid:
        owned = fetch_owned_games(steamid)
        source = [
            {
                "appid": str(game["appid"]),
                "weight": playtime_weight(int(game.get("playtime_forever", 0) or 0)),
            }
            for game in owned
            if str(game.get("appid")) in neighbors and int(game.get("playtime_forever", 0) or 0) > 0
        ]
        return "external_public_library", source, len(owned)
    raise RuntimeError("Provide either games=appid,appid or steamid=STEAMID64.")


def recommend(query: dict[str, list[str]]) -> dict:
    limit = int(query.get("limit", ["20"])[0])
    neighbors = load_item_neighbors()
    names = load_game_names()
    source, source_games, total_games = source_games_from_query(query, neighbors)
    if not source_games:
        raise RuntimeError("No provided games matched the deployed model.")

    owned = {game["appid"] for game in source_games}
    scores: dict[str, float] = {}
    contributions: dict[str, list[dict]] = {}
    for game in source_games:
        source_appid = game["appid"]
        for neighbor in neighbors.get(source_appid, []):
            appid = str(neighbor["appid"])
            if appid in owned:
                continue
            contribution_score = float(neighbor["similarity"]) * float(game["weight"])
            scores[appid] = scores.get(appid, 0.0) + contribution_score
            contributions.setdefault(appid, []).append(
                {
                    "appid": int(source_appid),
                    "name": names.get(source_appid, "Unknown"),
                    "score": contribution_score,
                    "similarity": float(neighbor["similarity"]),
                }
            )

    ranked = sorted(scores.items(), key=lambda row: row[1], reverse=True)[:limit]
    return {
        "source": source,
        "matched_games": len(source_games),
        "total_games": total_games,
        "recommendations": [
            {
                "appid": int(appid),
                "name": names.get(appid, "Unknown"),
                "score": score,
                "contributions": sorted(
                    contributions.get(appid, []),
                    key=lambda contribution: contribution["score"],
                    reverse=True,
                )[:3],
            }
            for appid, score in ranked
        ],
    }


def payload_from_query(query: dict[str, list[str]]) -> dict:
    return recommend(query)


class handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        try:
            payload = payload_from_query(parse_qs(parsed.query))
            self.respond_json(HTTPStatus.OK, payload)
        except Exception as exc:
            self.respond_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def respond_json(self, status: HTTPStatus, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
