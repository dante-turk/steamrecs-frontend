# SteamRecs Restart

Fresh PostgreSQL-first Steam recommendation project.

## Model choice

Start with an item-item k-nearest-neighbors recommender over weighted playtime:

- Base signal: `log1p(playtime_forever_hours)` with an optional recent-play boost.
- Network signal: multiply each user-game interaction by a friend-depth decay from the seed user.
- Model: sparse cosine item-item KNN using `scikit-learn`, saved with `joblib`.

Why this first: it avoids the `implicit` package, trains quickly on modest hardware, is easy to debug on a Raspberry Pi, and produces useful explanations such as "recommended because it is similar to games you played."

Later, the same SQL tables can support deeper models such as LightFM, PyTorch matrix factorization, graph embeddings, or sequence models.

## What Else The Data Can Do

- Find taste clusters around friend-network depth.
- Compare your library against nearby users to find missing games.
- Measure which friends are strong recommendation signals.
- Build game-to-game similarity pages.
- Track underplayed games you already own.
- Detect genre/store-tag pockets once Steam app metadata is added.
- Produce social graph metrics: bridge users, dense communities, and crawl coverage.

## Setup

### Crawler-only first run

For the first test, you only need a Steam API key. PostgreSQL can wait.

1. Copy `.env.example` to `.env` and set only `STEAM_API_KEY`.

```env
STEAM_API_KEY=your_real_steam_api_key
```

2. Install dependencies:

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -e .
```

3. Smoke-test the crawler without writing to a database:

```powershell
.\venv\Scripts\python.exe -m steamrecs.crawler --seed 76561198121222250 --dry-run --friend-sample-size 5
```

If that prints the profile, owned-game count, top played games, and friend count, the Steam API part is working.

### PostgreSQL crawler storage

1. Create a PostgreSQL database.
2. Fill in `DATABASE_URL` in `.env`.
3. Install dependencies:

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -e .
```

4. Initialize the schema:

```powershell
python -m steamrecs.init_db
```

5. Crawl from a seed SteamID64:

```powershell
python -m steamrecs.crawler --seed 76561198121222250 --max-depth 4 --friend-sample-size 50
```

6. Train the first model:

```powershell
python -m steamrecs.train_itemknn --output artifacts/itemknn.joblib
```

## Raspberry Pi Notes

Use PostgreSQL locally on the Pi, run the crawler as a `systemd` service or cron job, and retrain nightly. The KNN artifact is just a file, so an API can load it at startup without a GPU or a heavy native recommender library.
