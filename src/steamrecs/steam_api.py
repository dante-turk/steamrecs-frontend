from __future__ import annotations

from typing import Any

import requests

from steamrecs.config import get_settings


BASE_URL = "https://api.steampowered.com"


class SteamPrivacyError(Exception):
    """Steam returned a privacy/permission response for this resource."""


class SteamClient:
    def __init__(self) -> None:
        self.api_key = get_settings(require_database_url=False, require_steam_key=True).steam_api_key
        self.session = requests.Session()

    def _get(self, path: str, params: dict[str, Any], timeout: int = 30) -> dict[str, Any]:
        response = self.session.get(
            f"{BASE_URL}{path}",
            params={"key": self.api_key, **params},
            timeout=timeout,
        )
        if response.status_code in {401, 403}:
            raise SteamPrivacyError(response.text)
        response.raise_for_status()
        return response.json()

    def get_player_summaries(self, steamids: list[str]) -> list[dict[str, Any]]:
        players: list[dict[str, Any]] = []
        for i in range(0, len(steamids), 100):
            chunk = steamids[i : i + 100]
            payload = self._get(
                "/ISteamUser/GetPlayerSummaries/v0002/",
                {"steamids": ",".join(chunk)},
                timeout=20,
            )
            players.extend(payload.get("response", {}).get("players", []))
        return players

    def get_friend_ids(self, steamid: str) -> list[dict[str, Any]]:
        payload = self._get(
            "/ISteamUser/GetFriendList/v0001/",
            {"steamid": steamid, "relationship": "friend"},
            timeout=20,
        )
        return payload.get("friendslist", {}).get("friends", [])

    def get_owned_games(self, steamid: str) -> list[dict[str, Any]]:
        payload = self._get(
            "/IPlayerService/GetOwnedGames/v0001/",
            {
                "steamid": steamid,
                "include_appinfo": 1,
                "include_played_free_games": 1,
            },
            timeout=30,
        )
        return payload.get("response", {}).get("games", []) or []


def is_public_summary(player: dict[str, Any]) -> bool:
    return int(player.get("communityvisibilitystate", 1) or 1) == 3
