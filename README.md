# ZentroMart

ZentroMart is a dark, responsive shopping assistant designed to keep shopping intentional. It opens to a blank chat, returns catalog matches only after a product or product type is named, and avoids unrelated recommendations and add-ons. The fictional CSV catalog contains 250 listings across 50 product types, with five distinct brand/model options per type. There is no database, account system, real payment processing, or fulfillment.

## Current architecture

The current project is a Next.js storefront paired with a Python FastAPI service:

- `frontend/` contains the storefront, product catalog UI, chat, voice controls, cart, wishlist, and simulated checkout.
- `src/api.py` serves the catalog, chat, health, and voice endpoints. The API loads the bundled demo dataset by default.
- `src/zentro_agent.py` routes questions through local product/policy retrieval and the configured text model. Gemini is preferred when `LLM_PROVIDER=auto` and `GEMINI_API_KEY` is set; Groq and a local Qwen model are alternatives.
- `demo_data/` contains fictional catalog, order, customer, and policy data.
- `src/app.py`, `run.py`, and the evaluation scripts are the retained Streamlit capstone demo and batch tools; they are separate from the storefront API.

The API keeps up to 500 chat sessions in process memory for up to one hour. Sessions disappear on restart and are not shared across multiple API instances. Retrieval uses BM25 by default on the Render free service; Gemini still handles intent understanding and writes each response. Set `RETRIEVAL_MODE=hybrid` on a host with enough memory to also use the local sentence-transformer model. This is a demo, not a production customer-support or commerce system.

## What it includes

- Text chat, one-turn voice dictation, or hands-free voice conversation that listens, replies aloud, and listens again
- Product matches from the static catalog, including stated budget limits; ask to see all products to browse the full catalog
- Product details, wishlist, cart, and simulated checkout with local order receipts
- Gemini for intent understanding and grounded response generation, plus optional Gnani speech-to-text and text-to-speech; browser speech remains available as a fallback
- FastAPI endpoints backed by the included fictional data and the existing Python support agent

The chat API keeps short-lived conversation state in process memory. Products are read from a static CSV; there is no database. Each ordinary chat turn is interpreted by the configured LLM, routed to the catalog or support knowledge base, then phrased by the LLM using retrieved facts. Order verification and escalation actions remain local safeguards. Hands-free voice chat is turn-based, not a simultaneous interruptible audio stream. Product-family images are bundled locally in `frontend/public/products/`; the added photo sources and license details are in `image-credits.csv` in that directory.

## Run locally

Requirements: Python 3.10–3.12 (3.11 recommended), Node.js 20.9 or later, and npm.

Install the Python dependencies from the repository root:

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For Gemini, create a key in [Google AI Studio](https://aistudio.google.com/apikey). Copy `.env.example` to `.env`; keys stay on the backend and must never be placed in a `NEXT_PUBLIC_*` variable or committed. The Gemini free tier may use prompts and responses to improve Google products, so use only fictional/demo data with it.

- Set `GNANI_STT_API_KEY` for recorded voice dictation and `GNANI_TTS_API_KEY` for spoken replies. `GNANI_API_KEY` can be used as a shared fallback.
- Set `GEMINI_API_KEY` for Gemini text handling. With `LLM_PROVIDER=auto`, Gemini is selected when its key is present, followed by Groq, then local Qwen; set `LLM_PROVIDER=gemini` to require Gemini explicitly. `GEMINI_MODEL` optionally selects a model (default `gemini-3.5-flash-lite`). Every ordinary turn uses the LLM for intent understanding and again for the final grounded reply. Catalog, order, and policy facts still come from local data/tools; the model cannot add products or policies to those sources.
- Groq remains an optional text provider: set `GROQ_API_KEY` and `LLM_PROVIDER=groq` (or use `auto` when no Gemini key is set). `GROQ_MODEL` defaults to `openai/gpt-oss-20b`. Provider errors are not silently replaced with another LLM.
- Gnani is used only for speech-to-text and text-to-speech. Use `GNANI_STT_API_KEY` for transcription and `GNANI_TTS_API_KEY` for spoken replies; `GNANI_API_KEY` can be a shared fallback when the key has both permissions.
- Voice chat uses browser speech recognition for live, turn-based input. When Gnani STT is configured, the composer microphone records a dictation clip and sends it to the API for transcription. Gnani TTS is used for spoken replies when configured; browser speech is the fallback. The **Read aloud** control shows a stop state during playback and reports Gnani/browser playback failures below the chat.

In one terminal, start the API:

```bash
uvicorn src.api:app --reload --host 127.0.0.1 --port 8000
```

In another terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open <http://localhost:3000>. The API is available at <http://localhost:8000>; its interactive documentation is at <http://localhost:8000/docs>.

The default catalog and fictional policies load from `demo_data/`. To use another compatible dataset, set `ZENTROMART_DATA_DIR` to its root before starting the API. For example:

```bash
export ZENTROMART_DATA_DIR="/path/to/dataset"
```

Set `FRONTEND_ORIGINS` in `.env` to a comma-separated list of the frontend origins allowed to call the API. To point the frontend at a different API, copy `frontend/.env.local.example` to `frontend/.env.local` and set `NEXT_PUBLIC_API_BASE_URL`.

Microphone features require browser support and permission. After adding or changing a key, restart the API and reload the page. `/api/health` reports configured keys and the selected LLM provider, but key presence does not verify that a key is valid or authorized.

## Deploy on Render

The root `render.yaml` defines two Render web services: the FastAPI backend and the Next.js storefront. To deploy them together:

1. Push the repository to GitHub and select **New > Blueprint** in the Render Dashboard. Connect this repository and the `main` branch.
2. Provide `GEMINI_API_KEY` as a secret. The Blueprint sets `FRONTEND_ORIGINS` and `NEXT_PUBLIC_API_BASE_URL` to the public URLs for the named Render services; these are not secret values.
3. If you rename either service or attach a custom domain, update the corresponding URL in `render.yaml` and sync the Blueprint. The frontend API URL is embedded at build time, and the API CORS origin must exactly match the storefront origin.
4. Optionally add `GNANI_API_KEY`, or the service-specific `GNANI_STT_API_KEY` and `GNANI_TTS_API_KEY`, to the API service for voice features.

The Blueprint pins the API to Python 3.11.11, uses the repository's `requirements.txt`, configures `/api/health` as its health check, and explicitly sets **both services to Render's `free` plan**. No paid compute plan is selected. Free web services sleep after 15 minutes without traffic and can take about a minute to wake; their filesystem is ephemeral. Each free instance has 512 MB RAM, so this API uses BM25 retrieval instead of loading PyTorch and a sentence-transformer model. Gemini still handles each chat response. Review Render's current free-tier limits before deploying.

The Blueprint deploys the frontend and API on Render. You can also deploy `frontend/` to Vercel and host the API separately, using the same `NEXT_PUBLIC_API_BASE_URL` and `FRONTEND_ORIGINS` settings. Keep all provider keys on the API host, never in `NEXT_PUBLIC_*` variables.

The API stores chat sessions in process memory, so a restart clears them and multiple instances do not share them. Before using real customers or scaling beyond a demo, move session state to shared persistent storage and replace the simulated order verification, checkout, and fulfillment flows with production-grade systems.

## Checks

```bash
python -m unittest discover -s tests -v
cd frontend
npm run lint
npx next typegen
npx tsc --noEmit
npm run build
```

## Existing capstone tools

The repository also retains the original Streamlit capstone demo (`src/app.py`), batch voice runner (`run.py`), and dataset evaluation scripts. These are separate from the storefront. They may require the full course dataset, which is not included; see their script options and the relevant data instructions before running them.

All included products, policies, and order examples are fictional. Do not use this demo to handle real customers or payments. The supplied order verification and support tools are simulations, not production security systems.
