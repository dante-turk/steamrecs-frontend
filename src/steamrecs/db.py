from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Sequence

import psycopg
from psycopg.rows import dict_row

from steamrecs.config import get_settings


@contextmanager
def connect() -> Iterator[psycopg.Connection]:
    conn = psycopg.connect(get_settings().database_url, row_factory=dict_row)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def upsert_seed(conn: psycopg.Connection, seed_steamid: str, label: str | None = None) -> None:
    conn.execute(
        """
        INSERT INTO crawl_seeds (seed_steamid, label)
        VALUES (%s, %s)
        ON CONFLICT (seed_steamid) DO UPDATE SET
            label = COALESCE(EXCLUDED.label, crawl_seeds.label)
        """,
        (seed_steamid, label),
    )


def upsert_user(
    conn: psycopg.Connection,
    steamid: str,
    *,
    depth: int | None = None,
    is_public: bool | None = None,
    persona_name: str | None = None,
    profile_url: str | None = None,
    avatar_url: str | None = None,
    visibility_state: int | None = None,
    fetched: bool = False,
) -> None:
    conn.execute(
        """
        INSERT INTO users (
            steamid, persona_name, profile_url, avatar_url, visibility_state,
            is_public, min_depth, last_fetched_at
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, CASE WHEN %s THEN now() ELSE NULL END)
        ON CONFLICT (steamid) DO UPDATE SET
            persona_name = COALESCE(EXCLUDED.persona_name, users.persona_name),
            profile_url = COALESCE(EXCLUDED.profile_url, users.profile_url),
            avatar_url = COALESCE(EXCLUDED.avatar_url, users.avatar_url),
            visibility_state = COALESCE(EXCLUDED.visibility_state, users.visibility_state),
            is_public = COALESCE(EXCLUDED.is_public, users.is_public),
            min_depth = LEAST(COALESCE(users.min_depth, EXCLUDED.min_depth), COALESCE(EXCLUDED.min_depth, users.min_depth)),
            last_seen_at = now(),
            last_fetched_at = CASE WHEN %s THEN now() ELSE users.last_fetched_at END
        """,
        (
            steamid,
            persona_name,
            profile_url,
            avatar_url,
            visibility_state,
            is_public,
            depth,
            fetched,
            fetched,
        ),
    )


def enqueue_user(
    conn: psycopg.Connection,
    *,
    seed_steamid: str,
    steamid: str,
    depth: int,
    discovered_from: str | None,
) -> None:
    upsert_user(conn, steamid, depth=depth)
    conn.execute(
        """
        INSERT INTO crawl_targets (seed_steamid, steamid, depth, discovered_from)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (seed_steamid, steamid) DO UPDATE SET
            depth = LEAST(crawl_targets.depth, EXCLUDED.depth),
            discovered_from = COALESCE(crawl_targets.discovered_from, EXCLUDED.discovered_from),
            status = CASE
                WHEN crawl_targets.status IN ('error', 'skipped') THEN 'pending'
                ELSE crawl_targets.status
            END
        """,
        (seed_steamid, steamid, depth, discovered_from),
    )


def claim_next_target(conn: psycopg.Connection, seed_steamid: str) -> dict | None:
    row = conn.execute(
        """
        UPDATE crawl_targets
        SET status = 'fetching', attempts = attempts + 1
        WHERE (seed_steamid, steamid) = (
            SELECT seed_steamid, steamid
            FROM crawl_targets
            WHERE seed_steamid = %s AND status = 'pending'
            ORDER BY depth ASC, enqueued_at ASC
            LIMIT 1
            FOR UPDATE SKIP LOCKED
        )
        RETURNING seed_steamid, steamid, depth, attempts
        """,
        (seed_steamid,),
    ).fetchone()
    return dict(row) if row else None


def fetched_targets_before_depth(conn: psycopg.Connection, seed_steamid: str, max_depth: int, limit: int | None) -> list[dict]:
    sql = """
        SELECT steamid, depth
        FROM crawl_targets
        WHERE seed_steamid = %s
          AND status = 'fetched'
          AND depth < %s
        ORDER BY depth ASC, fetched_at ASC NULLS LAST, steamid ASC
    """
    params: list[object] = [seed_steamid, max_depth]
    if limit is not None:
        sql += " LIMIT %s"
        params.append(limit)
    rows = conn.execute(sql, params).fetchall()
    return [dict(row) for row in rows]


def get_known_depth(conn: psycopg.Connection, steamid: str) -> int:
    row = conn.execute(
        """
        SELECT COALESCE(
            (SELECT MIN(depth) FROM crawl_targets WHERE steamid = %s),
            (SELECT min_depth FROM users WHERE steamid = %s),
            0
        ) AS depth
        """,
        (steamid, steamid),
    ).fetchone()
    return int(row["depth"] or 0)


def mark_target(conn: psycopg.Connection, seed_steamid: str, steamid: str, status: str, error: str | None = None) -> None:
    conn.execute(
        """
        UPDATE crawl_targets
        SET status = %s, last_error = %s, fetched_at = CASE WHEN %s IN ('fetched', 'private', 'skipped') THEN now() ELSE fetched_at END
        WHERE seed_steamid = %s AND steamid = %s
        """,
        (status, error, status, seed_steamid, steamid),
    )


def upsert_game(conn: psycopg.Connection, appid: int, name: str | None) -> None:
    conn.execute(
        """
        INSERT INTO games (appid, name)
        VALUES (%s, %s)
        ON CONFLICT (appid) DO UPDATE SET
            name = COALESCE(EXCLUDED.name, games.name),
            last_seen_at = now()
        """,
        (appid, name),
    )


def upsert_user_game(
    conn: psycopg.Connection,
    steamid: str,
    appid: int,
    playtime_forever_minutes: int,
    playtime_2weeks_minutes: int,
) -> None:
    conn.execute(
        """
        INSERT INTO user_games (
            steamid, appid, playtime_forever_minutes,
            playtime_2weeks_minutes, last_updated_at
        )
        VALUES (%s, %s, %s, %s, now())
        ON CONFLICT (steamid, appid) DO UPDATE SET
            playtime_forever_minutes = EXCLUDED.playtime_forever_minutes,
            playtime_2weeks_minutes = EXCLUDED.playtime_2weeks_minutes,
            last_updated_at = now()
        """,
        (steamid, appid, playtime_forever_minutes, playtime_2weeks_minutes),
    )


def upsert_friendships(conn: psycopg.Connection, rows: Sequence[tuple[str, str, str, int, int, int | None]]) -> None:
    if not rows:
        return
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO friendships (
                source_steamid, target_steamid, seed_steamid,
                source_depth, target_depth, friend_since
            )
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (source_steamid, target_steamid, seed_steamid) DO UPDATE SET
                source_depth = LEAST(friendships.source_depth, EXCLUDED.source_depth),
                target_depth = LEAST(friendships.target_depth, EXCLUDED.target_depth),
                friend_since = COALESCE(EXCLUDED.friend_since, friendships.friend_since)
            """,
            rows,
        )
