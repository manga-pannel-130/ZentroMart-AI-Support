"""FastAPI storefront and support API for the fictional ZentroMart demo."""
from __future__ import annotations

import csv
import logging
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
load_dotenv(ROOT / ".env", override=False)

from data_paths import resolve_data_root  # noqa: E402

try:
    DATA_ROOT = resolve_data_root()
except FileNotFoundError:
    if os.getenv("ZENTROMART_DATA_DIR"):
        raise
    DATA_ROOT = resolve_data_root(ROOT / "demo_data")
os.environ["ZENTROMART_DATA_DIR"] = str(DATA_ROOT)

from zentro_agent import (  # noqa: E402
    GeminiGenerator,
    GroqGenerator,
    HybridRetriever,
    LocalGenerator,
    ZentroSupportAgent,
    extract_order_id,
    escalation_reason,
    is_proof,
    load_sections,
    redact_sensitive_text,
)

LOGGER = logging.getLogger(__name__)
MAX_AUDIO_BYTES = 8 * 1024 * 1024
MAX_CHAT_PRODUCTS = 40
SESSION_LIMIT = 500
SESSION_TTL_SECONDS = 60 * 60
SEARCH_STOP_WORDS = {
    "a", "an", "and", "all", "any", "available", "best", "below", "buy", "can", "different", "do", "find", "for",
    "get", "have", "i", "in", "is", "less", "looking", "me", "more", "of", "or",
    "list", "please", "product", "products", "recommend", "rs", "rupees", "show", "some",
    "the", "than", "to", "under", "up", "want", "what", "within", "with", "work",
    "office", "home", "daily", "everyday", "travel", "reading", "using", "wireless",
    "bluetooth", "portable", "compact", "lightweight", "insulated", "rechargeable",
}
SEARCH_SYNONYMS = {
    "backpack": "daypack",
    "bag": "daypack",
    "cup": "mug",
    "cups": "mug",
    "earbud": "headphones",
    "earbuds": "headphones",
    "earphone": "headphones",
    "earphones": "headphones",
    "flask": "bottle",
    "headset": "headphones",
    "headsets": "headphones",
    "shoe": "sneakers",
    "shoes": "sneakers",
    "trainers": "sneakers",
}
CATEGORY_IMAGES = {
    "electronics": "https://images.unsplash.com/photo-1498049794561-7780e7231661?w=900&auto=format&fit=crop&q=85",
    "fashion": "https://images.unsplash.com/photo-1483985988355-763728e1935b?w=900&auto=format&fit=crop&q=85",
    "home_kitchen": "https://images.unsplash.com/photo-1600210492486-724fe5c67fb0?w=900&auto=format&fit=crop&q=85",
    "fitness": "https://images.unsplash.com/photo-1517836357463-d25dfeac3438?w=900&auto=format&fit=crop&q=85",
}

app = FastAPI(title="ZentroMart Store API", version="1.0.0")
origins = [origin.strip() for origin in os.getenv(
    "FRONTEND_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
).split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ChatRequest(BaseModel):
    conversation_id: str = Field(min_length=8, max_length=64)
    message: str = Field(min_length=1, max_length=1500)


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    language: str = Field(default="auto", max_length=16)


@dataclass
class ChatSession:
    state: dict = field(default_factory=dict)
    history: list[dict[str, str]] = field(default_factory=list)
    updated_at: float = field(default_factory=time.monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock)


_sessions: OrderedDict[str, ChatSession] = OrderedDict()
_sessions_lock = threading.Lock()
_agent: ZentroSupportAgent | None = None
_agent_lock = threading.Lock()


def _read_catalog() -> list[dict]:
    path = DATA_ROOT / "data" / "products.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    products = []
    for row in rows:
        try:
            price = int(row.get("price_inr") or 0)
        except ValueError:
            continue
        if not row.get("sku") or not row.get("title") or price < 1:
            continue
        try:
            discount = max(0, min(80, int(row.get("discount_percent") or 0)))
        except ValueError:
            discount = 0
        try:
            rating = max(0.0, min(5.0, float(row.get("rating") or 4.4)))
        except ValueError:
            rating = 4.4
        try:
            reviews = max(0, int(row.get("reviews") or 0))
        except ValueError:
            reviews = 0
        try:
            stock = max(0, int(row.get("stock") or 10))
        except ValueError:
            stock = 10
        category = row.get("category") or row.get("return_category", "other")
        products.append({
            "sku": row["sku"],
            "title": row["title"],
            "brand": row.get("brand") or "ZentroMart",
            "category": category,
            "category_label": row.get("category_label") or category.replace("_", " ").title(),
            "return_category": row.get("return_category") or category,
            "price": price,
            "original_price": round(price / (1 - discount / 100)) if discount else price,
            "discount_percent": discount,
            "rating": rating,
            "reviews": reviews,
            "badge": row.get("badge") or "",
            "stock": stock,
            "description": row.get("description") or "",
            "image_url": row.get("image_url") or CATEGORY_IMAGES.get(
                row.get("return_category", "").casefold(), CATEGORY_IMAGES["home_kitchen"]
            ),
            "fulfilled_by": row.get("fulfilled_by") or "ZentroMart",
            "assured": (row.get("assured") or "true").casefold() == "true",
            "warranty_months": int(row.get("warranty_months") or 0),
        })
    return products


def _query_products(query: str, products: list[dict]) -> list[dict]:
    tokens = {
        token for token in re.findall(r"[a-z0-9]+", query.casefold())
        if len(token) > 1 and token not in SEARCH_STOP_WORDS
    }
    tokens.update(SEARCH_SYNONYMS[token] for token in tuple(tokens) if token in SEARCH_SYNONYMS)
    catalog_words = {
        token
        for product in products
        for token in re.findall(
            r"[a-z0-9]+",
            " ".join(str(product.get(key, "")) for key in ("sku", "title", "brand", "category_label", "description")).casefold(),
        )
    }
    tokens.update(token[:-1] for token in tuple(tokens)
                  if token.endswith("s") and token[:-1] in catalog_words)
    if not tokens:
        return []
    ranked = []
    for product in products:
        title_tokens = set(re.findall(
            r"[a-z0-9]+",
            " ".join(str(product.get(key, "")) for key in ("sku", "title", "brand", "category_label")).casefold(),
        ))
        description_tokens = set(re.findall(r"[a-z0-9]+", str(product.get("description", "")).casefold()))
        title_tokens.update(SEARCH_SYNONYMS[token] for token in tuple(title_tokens) if token in SEARCH_SYNONYMS)
        description_tokens.update(
            SEARCH_SYNONYMS[token] for token in tuple(description_tokens) if token in SEARCH_SYNONYMS
        )
        title_matches = tokens & title_tokens
        description_matches = tokens & description_tokens
        if title_matches:
            matched = title_matches | description_matches
        elif len(description_matches) >= 2 or (len(tokens) == 1 and description_matches):
            matched = description_matches
        else:
            continue
        ranked.append((
            len(matched) / len(tokens),
            len(title_matches),
            float(product.get("rating", 0)),
            product,
        ))
    ranked.sort(key=lambda result: (result[0], result[1], result[2]), reverse=True)
    return [result[3] for result in ranked]


def _price_limit(message: str) -> int | None:
    match = re.search(
        r"\b(?:under|below|less than|up to|upto|no more than|not over|at most|max(?:imum)?|within|budget(?: of)?)\s*(?:₹|rs\.?\s*)?([\d,]+)\b",
        message.casefold(),
    )
    return int(match.group(1).replace(",", "")) if match else None


def _catalog_summary(catalog: list[dict]) -> str:
    counts: dict[str, int] = {}
    for product in catalog:
        label = str(product.get("category_label") or "Other")
        counts[label] = counts.get(label, 0) + 1
    groups = ", ".join(f"{name} ({count})" for name, count in sorted(counts.items()))
    return f"{len(catalog)} listings across {len(counts)} product groups: {groups}."


def _requested_category(message: str, catalog: list[dict]) -> str | None:
    ignored = {
        "a", "all", "available", "can", "different", "find", "in", "list", "me",
        "only", "please", "product", "products", "show", "the", "to", "you",
    }
    words = [
        word for word in re.findall(r"[a-z0-9]+", message.casefold())
        if word not in ignored
    ]
    for label in sorted(
        {str(item.get("category_label", "")) for item in catalog if item.get("category_label")},
        key=len,
        reverse=True,
    ):
        category_words = re.findall(r"[a-z0-9]+", label.casefold())
        if words == category_words:
            return label
    return None


def _explicit_full_catalog_request(message: str) -> bool:
    normalized = " ".join(re.findall(r"[a-z0-9]+", message.casefold()))
    return bool(
        re.search(r"\b(?:all|every)\s+(?:available\s+)?products\b", normalized)
        or re.search(r"\b(?:full|entire|complete|whole)\s+(?:product\s+)?catalog\b", normalized)
        or re.search(r"\b(?:show|list|browse|see)\s+(?:me\s+)?everything\b", normalized)
        or re.search(r"\b(?:browse|show|view)\s+(?:the\s+)?catalog\b", normalized)
    )


def _get_session(conversation_id: str) -> ChatSession:
    try:
        normalized_id = str(UUID(conversation_id))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid conversation ID.") from exc
    now = time.monotonic()
    with _sessions_lock:
        expired = [
            session_id for session_id, session in _sessions.items()
            if now - session.updated_at > SESSION_TTL_SECONDS
        ]
        for session_id in expired:
            _sessions.pop(session_id, None)
        session = _sessions.pop(normalized_id, None) or ChatSession()
        session.updated_at = now
        _sessions[normalized_id] = session
        while len(_sessions) > SESSION_LIMIT:
            _sessions.popitem(last=False)
        return session


def _get_agent() -> ZentroSupportAgent:
    global _agent
    if _agent is not None:
        return _agent
    with _agent_lock:
        if _agent is not None:
            return _agent
        provider = _llm_provider()
        if provider == "local":
            model = LocalGenerator(os.getenv("LLM_MODEL_ID"))
        elif provider == "gemini":
            api_key = os.getenv("GEMINI_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError("Set GEMINI_API_KEY to enable Gemini.")
            model = GeminiGenerator(api_key, os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))
        elif provider == "groq":
            api_key = os.getenv("GROQ_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError("Set GROQ_API_KEY to enable Groq.")
            model = GroqGenerator(api_key, os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"))
        else:
            raise RuntimeError(
                "LLM_PROVIDER must be 'auto', 'local', 'gemini', or 'groq'. "
                "Put your provider secret in its *_API_KEY variable, not LLM_PROVIDER."
            )
        retrieval_mode = _retrieval_mode()
        if retrieval_mode == "hybrid":
            from sentence_transformers import SentenceTransformer

            embedder_id = os.getenv("EMBED_MODEL_ID", "intfloat/multilingual-e5-small")
            embedder = SentenceTransformer(embedder_id, device="cpu")
        elif retrieval_mode == "bm25":
            embedder = None
        else:
            raise RuntimeError("RETRIEVAL_MODE must be 'hybrid' or 'bm25'.")
        retriever = HybridRetriever(load_sections(), embedder, top_k=6)
        _agent = ZentroSupportAgent(retriever, model)
        return _agent


def _retrieval_mode() -> str:
    return os.getenv("RETRIEVAL_MODE", "bm25").strip().casefold()


def _llm_provider() -> str:
    provider = os.getenv("LLM_PROVIDER", "auto").strip().casefold()
    if provider == "auto":
        if os.getenv("GEMINI_API_KEY", "").strip():
            return "gemini"
        if os.getenv("GROQ_API_KEY", "").strip():
            return "groq"
        return "local"
    return provider if provider in {"local", "gemini", "groq"} else "invalid"


def _gnani_key(service: str) -> str | None:
    return os.getenv(f"GNANI_{service}_API_KEY") or os.getenv("GNANI_API_KEY")


@app.get("/api/health")
def health() -> dict[str, str | bool]:
    tts_enabled = bool(_gnani_key("TTS"))
    provider = _llm_provider()
    return {
        "status": "ok",
        "mode": "fictional-demo" if DATA_ROOT == ROOT / "demo_data" else "dataset",
        "llm_provider": provider,
        "retrieval_mode": _retrieval_mode(),
        "gemini_llm_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "gemini_model": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite") if provider == "gemini" else "",
        "groq_llm_configured": bool(os.getenv("GROQ_API_KEY", "").strip()),
        "groq_model": os.getenv("GROQ_MODEL", "openai/gpt-oss-20b") if provider == "groq" else "",
        "gnani_stt_enabled": bool(_gnani_key("STT")),
        "gnani_tts_enabled": tts_enabled,
        "gnani_voice_enabled": tts_enabled,
    }


@app.get("/api/products")
def get_products(
    q: str = Query(default="", max_length=120),
    category: str = Query(default="all", max_length=60),
    sort: str = Query(default="featured", pattern="^(featured|price_asc|price_desc|rating)$"),
) -> dict:
    catalog = _read_catalog()
    filtered = catalog
    if category.casefold() != "all":
        filtered = [item for item in filtered if item["category_label"].casefold() == category.casefold()]
    if q.strip():
        terms = set(re.findall(r"[a-z0-9]+", q.casefold()))
        filtered = [
            item for item in filtered
            if terms.intersection(set(re.findall(
                r"[a-z0-9]+",
                " ".join(str(item.get(key, "")) for key in
                         ("sku", "title", "brand", "category_label", "description")).casefold(),
            )))
        ]
    if sort == "price_asc":
        filtered.sort(key=lambda item: item["price"])
    elif sort == "price_desc":
        filtered.sort(key=lambda item: item["price"], reverse=True)
    elif sort == "rating":
        filtered.sort(key=lambda item: item["rating"], reverse=True)
    categories = sorted({item["category_label"] for item in catalog})
    return {"products": filtered, "categories": categories, "total": len(filtered)}


@app.get("/api/products/{sku}")
def get_product(sku: str) -> dict:
    product = next((item for item in _read_catalog() if item["sku"].casefold() == sku.casefold()), None)
    if product is None:
        raise HTTPException(status_code=404, detail="Product not found.")
    return product


@app.post("/api/chat")
def chat(request: ChatRequest) -> dict:
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Message cannot be blank.")
    session = _get_session(request.conversation_id)
    sensitive_or_urgent = (
        session.state.get("pending_order_id")
        or extract_order_id(message)
        or escalation_reason(message)
    )
    with session.lock:
        safe_history = list(session.history[-8:])
        if session.state.get("pending_order_id") and is_proof(message):
            history_message = "[verification value provided]"
        else:
            history_message = redact_sensitive_text(message)
        try:
            agent = _get_agent()
            intent = None
            product_results = None
            catalog_summary = ""
            category_browse_note = ""
            if not sensitive_or_urgent:
                intent = agent.understand(message, safe_history)
                if intent["intent"] in {"catalog_overview", "catalog_browse"}:
                    catalog = _read_catalog()
                    requested_category = (
                        _requested_category(message, catalog)
                        if intent["intent"] == "catalog_browse"
                        else None
                    )
                    if requested_category:
                        matching_category = [
                            item for item in catalog
                            if item["category_label"].casefold() == requested_category.casefold()
                        ]
                        price_limit = _price_limit(message)
                        if price_limit is not None:
                            matching_category = [
                                item for item in matching_category if item["price"] <= price_limit
                            ]
                        product_results = matching_category[:MAX_CHAT_PRODUCTS]
                        intent = {
                            "intent": "product_search",
                            "search_query": requested_category,
                            "resolved_query": "",
                        }
                        catalog_summary = f"{len(matching_category)} {requested_category} listings."
                        if len(matching_category) > MAX_CHAT_PRODUCTS:
                            category_browse_note = (
                                f"Showing the first {MAX_CHAT_PRODUCTS} of {len(matching_category)} "
                                f"{requested_category} listings. Name a product type to narrow the results."
                            )
                    elif (
                        intent["intent"] == "catalog_browse"
                        and not _explicit_full_catalog_request(message)
                    ):
                        search_query = message
                        intent = {
                            "intent": "product_search",
                            "search_query": search_query,
                            "resolved_query": "",
                        }
                        product_results = _query_products(search_query, catalog)
                        price_limit = _price_limit(message)
                        if price_limit is not None:
                            product_results = [
                                item for item in product_results if item["price"] <= price_limit
                            ]
                    else:
                        catalog_summary = _catalog_summary(catalog)
                        if intent["intent"] == "catalog_browse":
                            product_results = catalog[:MAX_CHAT_PRODUCTS]
                            if len(catalog) > MAX_CHAT_PRODUCTS:
                                category_browse_note = (
                                    f"Showing the first {MAX_CHAT_PRODUCTS} of {len(catalog)} catalog listings. "
                                    "Search for a product type to narrow the results."
                                )
                elif intent["intent"] == "product_search":
                    catalog = _read_catalog()
                    requested_category = _requested_category(intent["search_query"], catalog)
                    if requested_category:
                        matching_category = [
                            item for item in catalog
                            if item["category_label"].casefold() == requested_category.casefold()
                        ]
                        price_limit = _price_limit(message)
                        if price_limit is not None:
                            matching_category = [
                                item for item in matching_category if item["price"] <= price_limit
                            ]
                        product_results = matching_category[:MAX_CHAT_PRODUCTS]
                        if len(matching_category) > MAX_CHAT_PRODUCTS:
                            category_browse_note = (
                                f"Showing the first {MAX_CHAT_PRODUCTS} of {len(matching_category)} "
                                f"{requested_category} listings. Name a product type to narrow the results."
                            )
                    else:
                        product_results = _query_products(intent["search_query"], catalog)
                    price_limit = _price_limit(message)
                    if price_limit is not None:
                        product_results = [
                            item for item in product_results if item["price"] <= price_limit
                        ]
            result = agent.respond(
                message,
                session.state,
                conversation_history=safe_history,
                intent=intent,
                product_results=product_results,
                catalog_summary=catalog_summary,
            )
            if category_browse_note:
                result["text"] = f"{result['text'].rstrip()}\n\n{category_browse_note}"
        except Exception as exc:
            LOGGER.exception("Support agent could not answer a chat request")
            if _llm_provider() == "groq":
                text = (
                    "The Groq language model is unavailable. Check GROQ_API_KEY, GROQ_MODEL access, "
                    "and your quota, then try again."
                )
            elif _llm_provider() == "gemini":
                text = (
                    "The Gemini language model is unavailable. Check GEMINI_API_KEY, GEMINI_MODEL access, "
                    "and your quota, then try again."
                )
            else:
                text = (
                    "I’m having trouble preparing a reply right now. Please try again in a moment."
                )
            return {
                "text": text,
                "decision": "temporarily_unavailable",
                "evidence": [],
                "products": [],
                "error": type(exc).__name__,
            }
        session.state = result.get("state", session.state)
        session.history.extend([
            {"role": "user", "content": history_message[:700]},
            {"role": "assistant", "content": result["text"][:700]},
        ])
        del session.history[:-8]
        return {
            "text": result["text"],
            "decision": result.get("decision", "answer"),
            "evidence": result.get("evidence", []),
            "products": result.get("products", []),
        }


@app.post("/api/voice/transcribe")
async def transcribe_voice(
    audio: UploadFile = File(...),
    language: str = Query(default="en-IN", max_length=8),
) -> dict:
    from gnani_voice import STT_LANGUAGES, transcribe_recording

    if language not in STT_LANGUAGES.values():
        raise HTTPException(status_code=422, detail="Unsupported transcription language.")
    api_key = _gnani_key("STT")
    if not api_key:
        raise HTTPException(status_code=503, detail="Gnani voice is not configured.")
    audio_bytes = await audio.read(MAX_AUDIO_BYTES + 1)
    if not audio_bytes or len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio must be present and smaller than 8 MB.")
    try:
        transcript, details = await run_in_threadpool(
            transcribe_recording, audio_bytes, language, api_key
        )
    except Exception as exc:
        LOGGER.exception("Voice transcription failed")
        raise HTTPException(status_code=502, detail="Voice transcription failed.") from exc
    return {"transcript": transcript, "segments": details}


@app.post("/api/voice/synthesize")
def synthesize_voice(request: SpeechRequest) -> Response:
    from gnani_voice import STT_LANGUAGES, synthesize_reply

    supported = {"auto", "hi-en", *STT_LANGUAGES.values()}
    if request.language not in supported:
        raise HTTPException(status_code=422, detail="Unsupported speech language.")
    api_key = _gnani_key("TTS")
    if not api_key:
        raise HTTPException(status_code=503, detail="Gnani voice is not configured.")
    try:
        audio = synthesize_reply(request.text, language=request.language, api_key=api_key)
    except Exception as exc:
        LOGGER.exception("Voice synthesis failed")
        raise HTTPException(
            status_code=502,
            detail="Gnani text-to-speech failed. Check TTS key access, model/voice settings, and quota.",
        ) from exc
    if not audio:
        raise HTTPException(status_code=502, detail="Gnani returned an empty audio file.")
    return Response(content=audio, media_type="audio/wav")
