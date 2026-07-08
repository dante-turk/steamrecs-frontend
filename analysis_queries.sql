-- Crawl progress by seed.
SELECT seed_steamid, status, COUNT(*) AS users
FROM crawl_targets
GROUP BY seed_steamid, status
ORDER BY seed_steamid, status;

-- Depth distribution for useful public users.
SELECT u.min_depth, COUNT(*) AS users, COUNT(ug.appid) AS user_game_rows
FROM users u
LEFT JOIN user_games ug ON ug.steamid = u.steamid
GROUP BY u.min_depth
ORDER BY u.min_depth;

-- Games that are disproportionately common near the seed.
SELECT g.appid, g.name, COUNT(*) AS players, AVG(u.min_depth) AS avg_depth
FROM user_games ug
JOIN users u ON u.steamid = ug.steamid
JOIN games g ON g.appid = ug.appid
WHERE u.min_depth <= 2
GROUP BY g.appid, g.name
HAVING COUNT(*) >= 3
ORDER BY players DESC, avg_depth ASC
LIMIT 50;

-- Friend edges that bridge many discovered users.
SELECT source_steamid, COUNT(*) AS public_targets
FROM friendships f
JOIN users u ON u.steamid = f.target_steamid
WHERE u.is_public
GROUP BY source_steamid
ORDER BY public_targets DESC
LIMIT 25;
