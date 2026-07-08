from __future__ import annotations

import argparse
import random
import time
from collections.abc import Iterable
from typing import Any

from requests import RequestException

from steamrecs import db
from steamrecs.steam_api import SteamClient, SteamPrivacyError, is_public_summary


def chunks(values: list[str], size: int) -> Iterable[list[str]]:
    for i in range(0, len(values), size):
        yield values[i : i + size]


class SteamCrawler:
    def __init__(
        self,
        *,
        seed_steamid: str,
        max_depth: int,
        friend_sample_size: int,
        min_games_required: int,
        min_playtime_minutes: int,
        sleep_seconds: float,
    ) -> None:
        self.seed_steamid = seed_steamid
        self.max_depth = max_depth
        self.friend_sample_size = friend_sample_size
        self.min_games_required = min_games_required
        self.min_playtime_minutes = min_playtime_minutes
        self.sleep_seconds = sleep_seconds
        self.client = SteamClient()

    def bootstrap(self) -> None:
        with db.connect() as conn:
            db.upsert_seed(conn, self.seed_steamid)
            db.enqueue_user(
                conn,
                seed_steamid=self.seed_steamid,
                steamid=self.seed_steamid,
                depth=0,
                discovered_from=None,
            )

    def run(
        self,
        limit: int | None = None,
        expand_existing_seed: bool = False,
        expand_existing_frontier: bool = False,
        frontier_limit: int | None = None,
    ) -> None:
        self.bootstrap()
        if expand_existing_seed and self.max_depth > 0:
            print(f"expanding already-fetched seed friends steamid={self.seed_steamid}")
            self.expand_friends(self.seed_steamid, 0)
        if expand_existing_frontier and self.max_depth > 0:
            self.expand_frontier(limit=frontier_limit)

        crawled = 0
        while limit is None or crawled < limit:
            with db.connect() as conn:
                target = db.claim_next_target(conn, self.seed_steamid)
            if target is None:
                print("crawl queue empty")
                return

            steamid = target["steamid"]
            depth = int(target["depth"])
            try:
                self.crawl_one(steamid, depth)
                crawled += 1
                print(f"fetched steamid={steamid} depth={depth} total={crawled}")
            except RequestException as exc:
                with db.connect() as conn:
                    db.mark_target(conn, self.seed_steamid, steamid, "error", str(exc)[:500])
                print(f"request error steamid={steamid}: {exc}")
            time.sleep(self.sleep_seconds)

    def expand_frontier(self, limit: int | None = None) -> None:
        with db.connect() as conn:
            targets = db.fetched_targets_before_depth(conn, self.seed_steamid, self.max_depth, limit)

        print(f"expanding already-fetched frontier users={len(targets)} max_depth={self.max_depth}")
        for idx, target in enumerate(targets, start=1):
            steamid = str(target["steamid"])
            depth = int(target["depth"])
            self.expand_friends(steamid, depth)
            print(f"expanded frontier steamid={steamid} depth={depth} total={idx}")
            time.sleep(self.sleep_seconds)

    def crawl_one(self, steamid: str, depth: int) -> None:
        summary = self._summary_by_id([steamid]).get(steamid, {})
        is_public = is_public_summary(summary) if summary else None

        try:
            owned_games = self.client.get_owned_games(steamid)
        except SteamPrivacyError as exc:
            with db.connect() as conn:
                db.upsert_user(conn, steamid, depth=depth, is_public=False, fetched=True)
                db.mark_target(conn, self.seed_steamid, steamid, "private", str(exc)[:500])
            return

        played_games = [
            game
            for game in owned_games
            if int(game.get("playtime_forever", 0) or 0) >= self.min_playtime_minutes
        ]

        with db.connect() as conn:
            db.upsert_user(
                conn,
                steamid,
                depth=depth,
                is_public=is_public,
                persona_name=summary.get("personaname"),
                profile_url=summary.get("profileurl"),
                avatar_url=summary.get("avatarfull") or summary.get("avatarmedium") or summary.get("avatar"),
                visibility_state=summary.get("communityvisibilitystate"),
                fetched=True,
            )
            if len(played_games) >= self.min_games_required:
                for game in played_games:
                    appid = int(game["appid"])
                    db.upsert_game(conn, appid, game.get("name"))
                    db.upsert_user_game(
                        conn,
                        steamid,
                        appid,
                        int(game.get("playtime_forever", 0) or 0),
                        int(game.get("playtime_2weeks", 0) or 0),
                    )
            db.mark_target(conn, self.seed_steamid, steamid, "fetched")

        if depth < self.max_depth:
            self.expand_friends(steamid, depth)

    def expand_friends(self, steamid: str, depth: int) -> None:
        try:
            friends = self.client.get_friend_ids(steamid)
        except SteamPrivacyError:
            return

        if not friends:
            return

        sampled = random.sample(friends, min(self.friend_sample_size, len(friends)))
        friend_ids = [str(friend["steamid"]) for friend in sampled]
        public_summaries = self._summary_by_id(friend_ids)

        with db.connect() as conn:
            friendship_rows = []
            for friend in sampled:
                friend_id = str(friend["steamid"])
                friend_depth = depth + 1
                summary = public_summaries.get(friend_id, {})
                is_public = is_public_summary(summary) if summary else None

                db.upsert_user(
                    conn,
                    friend_id,
                    depth=friend_depth,
                    is_public=is_public,
                    persona_name=summary.get("personaname"),
                    profile_url=summary.get("profileurl"),
                    avatar_url=summary.get("avatarfull") or summary.get("avatarmedium") or summary.get("avatar"),
                    visibility_state=summary.get("communityvisibilitystate"),
                )
                friendship_rows.append(
                    (
                        steamid,
                        friend_id,
                        self.seed_steamid,
                        depth,
                        friend_depth,
                        friend.get("friend_since"),
                    )
                )
                if is_public:
                    db.enqueue_user(
                        conn,
                        seed_steamid=self.seed_steamid,
                        steamid=friend_id,
                        depth=friend_depth,
                        discovered_from=steamid,
                    )
            db.upsert_friendships(conn, friendship_rows)

    def _summary_by_id(self, steamids: list[str]) -> dict[str, dict]:
        summaries: dict[str, dict] = {}
        for chunk in chunks(steamids, 100):
            for player in self.client.get_player_summaries(chunk):
                summaries[str(player["steamid"])] = player
        return summaries


def preview_games(games: list[dict[str, Any]], limit: int = 10) -> list[str]:
    played = sorted(
        games,
        key=lambda game: int(game.get("playtime_forever", 0) or 0),
        reverse=True,
    )
    lines = []
    for game in played[:limit]:
        minutes = int(game.get("playtime_forever", 0) or 0)
        lines.append(f"- {game.get('name', 'Unknown')} ({minutes / 60:.1f} hours)")
    return lines


def dry_run(seed_steamid: str, friend_sample_size: int) -> None:
    client = SteamClient()
    try:
        summaries = client.get_player_summaries([seed_steamid])
    except RequestException as exc:
        raise SystemExit(f"Steam API request failed: {exc.__class__.__name__}") from exc

    summary = summaries[0] if summaries else {}
    print(f"steamid: {seed_steamid}")
    print(f"name: {summary.get('personaname', 'Unknown')}")
    print(f"public profile: {is_public_summary(summary) if summary else 'unknown'}")

    try:
        games = client.get_owned_games(seed_steamid)
        print(f"owned games returned: {len(games)}")
        print("top played games:")
        for line in preview_games(games):
            print(line)
    except SteamPrivacyError:
        print("owned games: private or unavailable")

    try:
        friends = client.get_friend_ids(seed_steamid)
        print(f"friends returned: {len(friends)}")
        sampled = random.sample(friends, min(friend_sample_size, len(friends)))
        for friend in sampled[:10]:
            print(f"- friend steamid={friend.get('steamid')} since={friend.get('friend_since')}")
    except SteamPrivacyError:
        print("friends: private or unavailable")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Crawl Steam friend networks into PostgreSQL.")
    parser.add_argument("--seed", required=True, help="Seed SteamID64.")
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--friend-sample-size", type=int, default=50)
    parser.add_argument("--min-games-required", type=int, default=5)
    parser.add_argument("--min-playtime-minutes", type=int, default=120)
    parser.add_argument("--sleep-seconds", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=None, help="Optional max users to fetch this run.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Test Steam API access for the seed user without writing to PostgreSQL.",
    )
    parser.add_argument(
        "--expand-existing-seed",
        action="store_true",
        help="Enqueue friends from the seed even if the seed was already fetched in an earlier run.",
    )
    parser.add_argument(
        "--expand-existing-frontier",
        action="store_true",
        help="Enqueue friends from already-fetched users below max depth.",
    )
    parser.add_argument(
        "--frontier-limit",
        type=int,
        default=None,
        help="Optional max already-fetched users to expand before fetching pending users.",
    )
    parser.add_argument(
        "--fetch-user",
        help="Fetch one SteamID immediately and store it, using known depth if available.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dry_run:
        dry_run(args.seed, args.friend_sample_size)
        return

    crawler = SteamCrawler(
        seed_steamid=args.seed,
        max_depth=args.max_depth,
        friend_sample_size=args.friend_sample_size,
        min_games_required=args.min_games_required,
        min_playtime_minutes=args.min_playtime_minutes,
        sleep_seconds=args.sleep_seconds,
    )
    if args.fetch_user:
        with db.connect() as conn:
            depth = db.get_known_depth(conn, args.fetch_user)
            db.upsert_seed(conn, args.seed)
            db.enqueue_user(
                conn,
                seed_steamid=args.seed,
                steamid=args.fetch_user,
                depth=depth,
                discovered_from=None,
            )
        crawler.crawl_one(args.fetch_user, depth)
        print(f"fetched steamid={args.fetch_user} depth={depth}")
        return

    crawler.run(
        limit=args.limit,
        expand_existing_seed=args.expand_existing_seed,
        expand_existing_frontier=args.expand_existing_frontier,
        frontier_limit=args.frontier_limit,
    )


if __name__ == "__main__":
    main()
