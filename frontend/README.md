# ZentroMart storefront

This directory contains the Next.js storefront UI. It calls the separate FastAPI backend in the repository root for catalog, chat, and voice features. See the [root README](../README.md) for the full architecture, data limitations, setup, and deployment guidance.

## Run locally

Requirements: Node.js 20.9 or later and npm.

```bash
npm ci
npm run dev
```

The storefront defaults to `http://localhost:8000` for its API. To use another backend during local development, set `NEXT_PUBLIC_API_BASE_URL` in `frontend/.env.local`.

## Deploy the frontend

Deploy this directory as the Vercel project root and set `NEXT_PUBLIC_API_BASE_URL` to the public base URL of the deployed FastAPI service before building. Configure the API's `FRONTEND_ORIGINS` with the deployed storefront origin. Keep Gemini and Gnani credentials on the backend; never put them in `NEXT_PUBLIC_*` variables.
