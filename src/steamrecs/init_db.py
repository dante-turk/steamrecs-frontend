from __future__ import annotations

import argparse
from pathlib import Path

import psycopg

from steamrecs.config import get_settings


def default_migration_path() -> Path:
    return Path(__file__).resolve().parents[2] / "migrations" / "001_init.sql"


def init_db(migration_path: Path) -> None:
    sql = migration_path.read_text(encoding="utf-8")
    settings = get_settings()
    with psycopg.connect(settings.database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Initialize the SteamRecs PostgreSQL schema.")
    parser.add_argument(
        "--migration",
        default=str(default_migration_path()),
        help="Path to the SQL migration file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    migration_path = Path(args.migration)
    init_db(migration_path)
    print(f"initialized database with {migration_path}")


if __name__ == "__main__":
    main()
