CREATE TABLE IF NOT EXISTS crawl_seeds (
    seed_steamid TEXT PRIMARY KEY,
    label TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS users (
    steamid TEXT PRIMARY KEY,
    persona_name TEXT,
    profile_url TEXT,
    avatar_url TEXT,
    visibility_state INTEGER,
    is_public BOOLEAN,
    min_depth INTEGER,
    first_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_fetched_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS games (
    appid INTEGER PRIMARY KEY,
    name TEXT,
    last_seen_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS user_games (
    steamid TEXT NOT NULL REFERENCES users(steamid) ON DELETE CASCADE,
    appid INTEGER NOT NULL REFERENCES games(appid) ON DELETE CASCADE,
    playtime_forever_minutes INTEGER NOT NULL DEFAULT 0,
    playtime_2weeks_minutes INTEGER NOT NULL DEFAULT 0,
    first_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (steamid, appid)
);

CREATE TABLE IF NOT EXISTS friendships (
    source_steamid TEXT NOT NULL REFERENCES users(steamid) ON DELETE CASCADE,
    target_steamid TEXT NOT NULL REFERENCES users(steamid) ON DELETE CASCADE,
    seed_steamid TEXT NOT NULL REFERENCES crawl_seeds(seed_steamid) ON DELETE CASCADE,
    source_depth INTEGER NOT NULL,
    target_depth INTEGER NOT NULL,
    friend_since BIGINT,
    discovered_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (source_steamid, target_steamid, seed_steamid)
);

CREATE TABLE IF NOT EXISTS crawl_targets (
    seed_steamid TEXT NOT NULL REFERENCES crawl_seeds(seed_steamid) ON DELETE CASCADE,
    steamid TEXT NOT NULL REFERENCES users(steamid) ON DELETE CASCADE,
    depth INTEGER NOT NULL,
    discovered_from TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    enqueued_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    fetched_at TIMESTAMPTZ,
    PRIMARY KEY (seed_steamid, steamid),
    CHECK (status IN ('pending', 'fetching', 'fetched', 'private', 'skipped', 'error'))
);

CREATE INDEX IF NOT EXISTS idx_crawl_targets_work
    ON crawl_targets (seed_steamid, status, depth, enqueued_at);

CREATE INDEX IF NOT EXISTS idx_user_games_appid
    ON user_games (appid);

CREATE INDEX IF NOT EXISTS idx_friendships_target
    ON friendships (target_steamid);

CREATE OR REPLACE VIEW training_interactions AS
SELECT
    ug.steamid,
    ug.appid,
    ug.playtime_forever_minutes,
    ug.playtime_2weeks_minutes,
    COALESCE(u.min_depth, 99) AS depth,
    POWER(0.85::DOUBLE PRECISION, COALESCE(u.min_depth, 99)) AS depth_weight,
    LN(1 + (ug.playtime_forever_minutes::DOUBLE PRECISION / 60.0))
      + (0.50 * LN(1 + (ug.playtime_2weeks_minutes::DOUBLE PRECISION / 60.0))) AS playtime_weight
FROM user_games ug
JOIN users u ON u.steamid = ug.steamid
WHERE ug.playtime_forever_minutes > 0;
