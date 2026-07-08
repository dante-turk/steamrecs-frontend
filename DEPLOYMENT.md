# Deployment Plan

The current project has two pieces:

1. A Python recommender/crawler that needs PostgreSQL, a trained artifact, and Steam API access.
2. A small local web UI in `steamrecs.web_app`.

Vercel can replace the old public site, but the current Python `http.server` app should not be deployed to Vercel as-is because Vercel is designed for static frontends and serverless functions, not a long-running Python process with local model files.

## Recommended Architecture

Use Vercel for the frontend and host the Python recommender API separately.

Good backend options:

- Raspberry Pi, exposed safely through Cloudflare Tunnel
- Render
- Railway
- Fly.io
- A small VPS

Frontend:

- Vercel hosts the web UI.
- The UI calls `https://your-api-domain/recommend`.

Backend:

- Python service loads `artifacts/itemknn.joblib`.
- Python service connects to PostgreSQL.
- Python service optionally calls the Steam Web API for cold-start public Steam users.

## Why Not Put Everything On Vercel?

The crawler and recommender are stateful Python workloads:

- the crawler needs long-running jobs
- the model artifact is generated locally and can change
- PostgreSQL should not be local to Vercel
- scikit-learn/SciPy dependencies are heavier than a typical Vercel frontend

Vercel can still be the public website, but the recommender backend should live somewhere designed for Python services.

## Replacement Flow

1. Push this repo to GitHub, or push a frontend-only repo to the GitHub repo currently connected to Vercel.
2. Deploy the Python recommender API somewhere reachable from the internet.
3. Add the API URL to Vercel as an environment variable, for example:

```text
NEXT_PUBLIC_API_BASE_URL=https://steamrecs-api.example.com
```

4. Replace the old Vercel frontend with the new frontend.
5. Keep crawler/model training on your local machine or Raspberry Pi.

## Minimal Public Demo

The quickest impressive demo is:

- Vercel page with manual app ID input
- backend endpoint for cold-start recommendations from `--games`
- optional SteamID input for public Steam profiles
- result cards with game names, scores, and explanation chips

That does not require visitors to be in your crawled network.
