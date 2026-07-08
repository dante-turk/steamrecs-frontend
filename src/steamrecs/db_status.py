from __future__ import annotations

from steamrecs.db import connect


TABLES = [
    "crawl_seeds",
    "users",
    "games",
    "user_games",
    "crawl_targets",
    "friendships",
]


def main() -> None:
    with connect() as conn:
        for table in TABLES:
            row = conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
            print(f"{table}: {row['n']}")


if __name__ == "__main__":
    main()
