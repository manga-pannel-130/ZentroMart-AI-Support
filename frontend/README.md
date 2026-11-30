# ZentroMart storefront

This directory contains the Next.js storefront UI. It calls the separate FastAPI backend in the repository root for catalog, chat, and voice features. See the [root README](../README.md) for the full architecture, data limitations, setup, and deployment guidance.

## Run locally

Requirements: Node.js 20.9 or later and npm.

```bash
npm ci
npm run dev
```

Local development defaults to `http://localhost:8000`; production defaults to the deployed Render API. Set `NEXT_PUBLIC_API_BASE_URL` to override the API URL. Because this public variable is embedded at build time, rebuild the storefront after changing it.

## Deploy

The root [`render.yaml`](../render.yaml) deploys this frontend and the FastAPI backend as separate Render web services. Set `NEXT_PUBLIC_API_BASE_URL` to the API service's public URL and configure the API's `FRONTEND_ORIGINS` with this storefront's public origin. See the [root README](../README.md#deploy-on-render) for Blueprint setup, environment variables, and deployment limitations.
