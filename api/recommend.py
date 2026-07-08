from __future__ import annotations

import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from steamrecs.recommend import recommend_for_user  # noqa: E402


ARTIFACT = ROOT / "artifacts" / "itemknn.joblib"
GAME_NAMES = ROOT / "artifacts" / "game_names.json"


def load_game_names() -> dict[str, str]:
    if not GAME_NAMES.exists():
        return {}
    return json.loads(GAME_NAMES.read_text(encoding="utf-8"))


def payload_from_query(query: dict[str, list[str]]) -> dict:
    steamid = query.get("steamid", [""])[0].strip() or None
    games = query.get("games", [""])[0].strip()
    limit = int(query.get("limit", ["20"])[0])
    manual_appids = [int(value.strip()) for value in games.split(",") if value.strip()] if games else None

    result = recommend_for_user(
        ARTIFACT,
        steamid,
        limit,
        explain_top_n=3,
        manual_appids=manual_appids,
    )
    names = load_game_names()
    return {
        "source": result.source,
        "matched_games": result.matched_games,
        "total_games": result.total_games,
        "recommendations": [
            {
                "appid": recommendation.appid,
                "name": names.get(str(recommendation.appid), "Unknown"),
                "score": recommendation.score,
                "contributions": [
                    {
                        "appid": contribution.appid,
                        "name": names.get(str(contribution.appid), "Unknown"),
                        "score": contribution.score,
                        "similarity": contribution.similarity,
                    }
                    for contribution in recommendation.contributions
                ],
            }
            for recommendation in result.recommendations
        ],
    }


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
