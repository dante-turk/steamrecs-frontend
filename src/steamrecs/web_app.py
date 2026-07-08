from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from steamrecs.recommend import get_game_names, recommend_for_user


DEFAULT_ARTIFACT = Path("artifacts/itemknn.joblib")


HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SteamRecs</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #101114;
      --panel: #191b20;
      --panel-2: #21242b;
      --line: #343842;
      --text: #f2f4f8;
      --muted: #a6adbb;
      --accent: #58c7f3;
      --good: #8ad66d;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    main {
      width: min(1120px, calc(100% - 32px));
      margin: 0 auto;
      padding: 28px 0 48px;
    }
    header {
      display: flex;
      align-items: end;
      justify-content: space-between;
      gap: 20px;
      margin-bottom: 22px;
      border-bottom: 1px solid var(--line);
      padding-bottom: 18px;
    }
    h1 {
      margin: 0;
      font-size: 28px;
      font-weight: 750;
      letter-spacing: 0;
    }
    .subtitle {
      color: var(--muted);
      margin-top: 6px;
      font-size: 14px;
    }
    .status {
      color: var(--good);
      font-size: 13px;
      white-space: nowrap;
    }
    .layout {
      display: grid;
      grid-template-columns: 360px 1fr;
      gap: 18px;
      align-items: start;
    }
    section, form {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
    }
    form {
      padding: 16px;
      display: grid;
      gap: 14px;
    }
    label {
      display: grid;
      gap: 7px;
      color: var(--muted);
      font-size: 13px;
    }
    input, select, button {
      width: 100%;
      border-radius: 6px;
      border: 1px solid var(--line);
      background: #111318;
      color: var(--text);
      padding: 10px 11px;
      font: inherit;
    }
    button {
      cursor: pointer;
      background: var(--accent);
      color: #061118;
      border: 0;
      font-weight: 700;
    }
    button:disabled {
      opacity: 0.6;
      cursor: wait;
    }
    .hint {
      font-size: 12px;
      line-height: 1.45;
      color: var(--muted);
    }
    .results {
      padding: 0;
      overflow: hidden;
    }
    .results-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 14px 16px;
      border-bottom: 1px solid var(--line);
      background: var(--panel-2);
    }
    .results-head h2 {
      margin: 0;
      font-size: 16px;
    }
    .meta {
      color: var(--muted);
      font-size: 12px;
    }
    .list {
      display: grid;
    }
    .empty {
      padding: 28px 16px;
      color: var(--muted);
      line-height: 1.5;
    }
    .rec {
      display: grid;
      gap: 8px;
      padding: 14px 16px;
      border-bottom: 1px solid var(--line);
    }
    .rec:last-child { border-bottom: 0; }
    .rec-main {
      display: grid;
      grid-template-columns: 34px 1fr auto;
      gap: 12px;
      align-items: baseline;
    }
    .rank {
      color: var(--muted);
      font-variant-numeric: tabular-nums;
    }
    .title {
      font-weight: 700;
      overflow-wrap: anywhere;
    }
    .score {
      color: var(--muted);
      font-size: 12px;
      font-variant-numeric: tabular-nums;
    }
    .why {
      margin-left: 46px;
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .chip {
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 5px 8px;
      font-size: 12px;
      color: var(--muted);
      background: #121419;
      max-width: 100%;
      overflow-wrap: anywhere;
    }
    .error {
      padding: 14px 16px;
      color: #ffb4a8;
      border-bottom: 1px solid var(--line);
      background: #2b1919;
    }
    @media (max-width: 820px) {
      header { display: block; }
      .status { margin-top: 10px; }
      .layout { grid-template-columns: 1fr; }
      .rec-main { grid-template-columns: 28px 1fr; }
      .score { grid-column: 2; }
      .why { margin-left: 40px; }
    }
  </style>
</head>
<body>
  <main>
    <header>
      <div>
        <h1>SteamRecs</h1>
        <div class="subtitle">Network-trained recommendations from crawled Steam playtime data.</div>
      </div>
      <div class="status">local model loaded</div>
    </header>
    <div class="layout">
      <form id="form">
        <label>
          SteamID64
          <input id="steamid" placeholder="76561198121222250" autocomplete="off">
        </label>
        <label>
          Manual game app IDs
          <input id="games" placeholder="730,252950,1172470,1145360">
        </label>
        <label>
          Result count
          <select id="limit">
            <option>10</option>
            <option selected>20</option>
            <option>30</option>
          </select>
        </label>
        <button id="submit" type="submit">Recommend</button>
        <div class="hint">
          Use either a public SteamID64 or a comma-separated list of Steam app IDs. Manual app IDs are the best way to demo cold-start recommendations.
        </div>
      </form>
      <section class="results">
        <div class="results-head">
          <h2>Recommendations</h2>
          <div id="meta" class="meta"></div>
        </div>
        <div id="message" class="empty">Enter a SteamID64 or a few app IDs to generate recommendations.</div>
        <div id="list" class="list"></div>
      </section>
    </div>
  </main>
  <script>
    const form = document.getElementById("form");
    const steamid = document.getElementById("steamid");
    const games = document.getElementById("games");
    const limit = document.getElementById("limit");
    const submit = document.getElementById("submit");
    const list = document.getElementById("list");
    const message = document.getElementById("message");
    const meta = document.getElementById("meta");

    function clear() {
      list.innerHTML = "";
      message.textContent = "";
      message.className = "empty";
      meta.textContent = "";
    }

    function showError(text) {
      list.innerHTML = "";
      message.textContent = text;
      message.className = "error";
    }

    function render(data) {
      clear();
      meta.textContent = `${data.source} · ${data.matched_games}/${data.total_games} matched games`;
      if (!data.recommendations.length) {
        message.textContent = "No recommendations returned.";
        return;
      }
      message.textContent = "";
      data.recommendations.forEach((rec, index) => {
        const row = document.createElement("article");
        row.className = "rec";
        const why = rec.contributions.map(c =>
          `<span class="chip">because of ${c.name} · sim ${c.similarity.toFixed(3)}</span>`
        ).join("");
        row.innerHTML = `
          <div class="rec-main">
            <div class="rank">${index + 1}</div>
            <div class="title">${rec.name}</div>
            <div class="score">${rec.score.toFixed(3)}</div>
          </div>
          <div class="why">${why}</div>
        `;
        list.appendChild(row);
      });
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      clear();
      submit.disabled = true;
      submit.textContent = "Working...";
      try {
        const params = new URLSearchParams();
        if (steamid.value.trim()) params.set("steamid", steamid.value.trim());
        if (games.value.trim()) params.set("games", games.value.trim());
        params.set("limit", limit.value);
        const response = await fetch(`/api/recommend?${params}`);
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Request failed");
        render(data);
      } catch (error) {
        showError(error.message);
      } finally {
        submit.disabled = false;
        submit.textContent = "Recommend";
      }
    });
  </script>
</body>
</html>
"""


def recommendation_payload(query: dict[str, list[str]]) -> dict:
    steamid = query.get("steamid", [""])[0].strip() or None
    games = query.get("games", [""])[0].strip()
    limit = int(query.get("limit", ["20"])[0])
    manual_appids = [int(value.strip()) for value in games.split(",") if value.strip()] if games else None

    result = recommend_for_user(
        DEFAULT_ARTIFACT,
        steamid,
        limit,
        explain_top_n=3,
        manual_appids=manual_appids,
    )
    appids = [recommendation.appid for recommendation in result.recommendations]
    appids.extend(
        contribution.appid
        for recommendation in result.recommendations
        for contribution in recommendation.contributions
    )
    names = get_game_names(appids)
    return {
        "source": result.source,
        "matched_games": result.matched_games,
        "total_games": result.total_games,
        "recommendations": [
            {
                "appid": recommendation.appid,
                "name": names.get(recommendation.appid, "Unknown"),
                "score": recommendation.score,
                "contributions": [
                    {
                        "appid": contribution.appid,
                        "name": names.get(contribution.appid, "Unknown"),
                        "score": contribution.score,
                        "similarity": contribution.similarity,
                    }
                    for contribution in recommendation.contributions
                ],
            }
            for recommendation in result.recommendations
        ],
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.respond(HTTPStatus.OK, HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if parsed.path == "/api/recommend":
            try:
                payload = recommendation_payload(parse_qs(parsed.query))
                self.respond_json(HTTPStatus.OK, payload)
            except Exception as exc:
                self.respond_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        self.respond_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def log_message(self, format: str, *args: object) -> None:
        print(f"{self.address_string()} - {format % args}")

    def respond_json(self, status: HTTPStatus, payload: dict) -> None:
        self.respond(status, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

    def respond(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the local SteamRecs web app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"SteamRecs web app running at http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
