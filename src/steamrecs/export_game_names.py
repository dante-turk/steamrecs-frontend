from __future__ import annotations

import argparse
import json
from pathlib import Path

from steamrecs.db import connect


def export_game_names(output: Path) -> None:
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT appid, name
            FROM games
            WHERE name IS NOT NULL
            ORDER BY appid
            """
        ).fetchall()

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({str(row["appid"]): row["name"] for row in rows}, indent=2),
        encoding="utf-8",
    )
    print(f"exported {len(rows)} game names to {output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export game names for Vercel/runtime lookups.")
    parser.add_argument("--output", default="artifacts/game_names.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_game_names(Path(args.output))


if __name__ == "__main__":
    main()
