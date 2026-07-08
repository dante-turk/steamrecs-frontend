from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    database_url: str
    steam_api_key: str | None


def get_settings(*, require_database_url: bool = True, require_steam_key: bool = False) -> Settings:
    database_url = os.environ.get("DATABASE_URL", "")
    steam_api_key = os.environ.get("STEAM_API_KEY")

    if require_database_url and not database_url:
        raise RuntimeError("Set DATABASE_URL in the environment or .env")
    if require_steam_key and not steam_api_key:
        raise RuntimeError("Set STEAM_API_KEY in the environment or .env")

    return Settings(database_url=database_url, steam_api_key=steam_api_key)
