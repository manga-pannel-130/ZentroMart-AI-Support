from __future__ import annotations

import csv
import json
import re
import sys
import unittest
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError
from uuid import uuid4
from unittest.mock import patch

from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.api import (  # noqa: E402
    ChatRequest,
    SpeechRequest,
    _get_agent,
    _llm_provider,
    _query_products,
    _retrieval_mode,
    chat,
    health,
    synthesize_voice,
)
from zentro_agent import (  # noqa: E402
    GeminiGenerator,
    GroqGenerator,
    HybridRetriever,
    Section,
    ZentroSupportAgent,
    redact_sensitive_text,
)


class _EmptyRetriever:
    sections: list = []
    source_sections: list = []

    def search(self, query: str, **kwargs: object) -> list:
        return []

    def confident(self, query: str, results: list) -> bool:
        return False


class _TestGenerator:
    def __init__(self) -> None:
        self.understood: list[str] = []
        self.generated: list[str] = []

    def understand(self, message: str, history: list[dict[str, str]] | None = None) -> dict[str, str]:
        self.understood.append(message)
        lower = message.casefold()
        if "all products" in lower or "full catalog" in lower:
            return {"intent": "catalog_browse", "search_query": "", "resolved_query": ""}
        if "list fashion" in lower:
            return {"intent": "catalog_browse", "search_query": "", "resolved_query": ""}
        if "pants" in lower or "snowboard" in lower:
            return {"intent": "catalog_browse", "search_query": "", "resolved_query": ""}
        if "don't know what to buy" in lower:
            return {"intent": "shopping_undecided", "search_query": "", "resolved_query": ""}
        if "keyboard" in lower or "keybo" in lower:
            return {"intent": "product_search", "search_query": "mechanical keyboard", "resolved_query": ""}
        if "telescope" in lower:
            return {"intent": "product_search", "search_query": "telescope", "resolved_query": ""}
        if "headphone" in lower:
            return {"intent": "product_search", "search_query": "wireless headphones", "resolved_query": ""}
        if "policy" in lower or "refund" in lower:
            return {"intent": "policy", "search_query": "", "resolved_query": message}
        return {"intent": "general_support", "search_query": "", "resolved_query": message}

    def generate(self, system: str, user: str, max_new_tokens: int = 220) -> str:
        self.generated.append(user)
        if "The customer has not decided what to buy" in user:
            return "Come back when you’ve decided on a product; I won’t suggest anything yet."
        if "no exact matching listing" in user:
            if "under ₹1000" in user.casefold():
                return "I couldn't find a match within ₹1,000, so I won't show more expensive alternatives."
            return "I couldn't find an exact match, and I won't suggest alternatives."
        if "catalog results supplied are displayed" in user.casefold():
            return "The full catalog is displayed below. [products.csv]"
        matches = re.findall(r"\[products\.csv:([A-Z]{3}-\d{4})\]", user)
        if matches:
            return f"I found the matching listings. [products.csv:{matches[0]}]"
        return "Could you rephrase your question?"


class StoreSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = patch.dict(
            "os.environ",
            {"LLM_PROVIDER": "local", "GROQ_API_KEY": ""},
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _chat(self, message: str) -> tuple[dict, _TestGenerator]:
        generator = _TestGenerator()
        with patch("src.api.DATA_ROOT", ROOT / "demo_data"), patch(
            "zentro_agent.DATA_ROOT", ROOT / "demo_data"
        ):
            agent = ZentroSupportAgent(_EmptyRetriever(), generator)  # type: ignore[arg-type]
            with patch("src.api._get_agent", return_value=agent):
                response = chat(ChatRequest(
                    conversation_id=str(uuid4()),
                    message=message,
                ))
        return response, generator

    def test_explicit_product_request_returns_matching_catalog_items(self) -> None:
        response, generator = self._chat("Find mechanical keyboard")

        self.assertEqual(response["decision"], "product_search")
        self.assertEqual(len(response["products"]), 5)
        self.assertIn("ELE-0003", [item["sku"] for item in response["products"]])
        self.assertEqual(len({item["brand"] for item in response["products"]}), 5)
        self.assertEqual(generator.understood, ["Find mechanical keyboard"])
        self.assertEqual(len(generator.generated), 1)

    def test_search_returns_every_matching_catalog_item(self) -> None:
        catalog = [
            {
                "sku": "ELE-0001",
                "title": "Wireless headphones",
                "brand": "SoundNest",
                "category_label": "Electronics",
                "description": "Over-ear headphones",
                "rating": 4.7,
            },
            {
                "sku": "ELE-0002",
                "title": "Bluetooth headset",
                "brand": "Northstar",
                "category_label": "Electronics",
                "description": "Wireless headphones for calls",
                "rating": 4.4,
            },
            {
                "sku": "FIT-0001",
                "title": "Yoga mat",
                "brand": "Grounded",
                "category_label": "Fitness",
                "description": "Non-slip exercise mat",
                "rating": 4.8,
            },
        ]

        results = _query_products("wireless headphones", catalog)

        self.assertEqual({item["sku"] for item in results}, {"ELE-0001", "ELE-0002"})

    def test_plural_product_type_matches_singular_catalog_titles(self) -> None:
        catalog = [{
            "sku": "ELE-0001",
            "title": "Mechanical keyboard",
            "brand": "Key Works",
            "category_label": "Electronics",
            "description": "Mechanical keyboard with quiet switches",
            "rating": 4.7,
        }]

        results = _query_products("list all different keyboards available", catalog)

        self.assertEqual([item["sku"] for item in results], ["ELE-0001"])

    def test_category_browse_returns_only_requested_category_and_explains_limit(self) -> None:
        response, _ = self._chat("List fashion")

        self.assertEqual(response["decision"], "product_search")
        self.assertEqual(len(response["products"]), 40)
        self.assertTrue(all(item["category_label"] == "Fashion" for item in response["products"]))
        self.assertIn("first 40 of 50 Fashion listings", response["text"])

    def test_misrouted_product_search_only_returns_matching_products(self) -> None:
        catalog = [
            {
                "sku": "FAS-0001",
                "title": "Cotton pants",
                "brand": "Thread Co",
                "category_label": "Fashion",
                "description": "Blue cotton pants",
                "rating": 4.5,
                "price": 1200,
            },
            {
                "sku": "ELE-0001",
                "title": "Wireless headphones",
                "brand": "SoundNest",
                "category_label": "Electronics",
                "description": "Noise cancelling headphones",
                "rating": 4.8,
                "price": 2000,
            },
        ]
        with patch("src.api._read_catalog", return_value=catalog):
            response, _ = self._chat("List only pants")

        self.assertEqual(response["decision"], "product_search")
        self.assertEqual([item["title"] for item in response["products"]], ["Cotton pants"])

    def test_misrouted_unavailable_product_does_not_browse_catalog(self) -> None:
        response, _ = self._chat("List only snowboards")

        self.assertEqual(response["decision"], "no_catalog_match")
        self.assertEqual(response["products"], [])
        self.assertIn("couldn't find an exact match", response["text"].casefold())

    def test_llm_prompt_redaction_preserves_price_and_masks_verification_data(self) -> None:
        redacted = redact_sensitive_text(
            "Find headphones under ₹1,000; order 12345678; delivery pincode 110001."
        )

        self.assertIn("₹1,000", redacted)
        self.assertIn("[order omitted]", redacted)
        self.assertIn("[verification value omitted]", redacted)

    def test_explicit_catalog_browse_returns_all_items_with_images(self) -> None:
        response, generator = self._chat("List all products along with images")

        self.assertEqual(response["decision"], "catalog_browse")
        self.assertEqual(len(response["products"]), 40)
        self.assertIn("first 40 of 250 catalog listings", response["text"])
        self.assertEqual(generator.understood, ["List all products along with images"])
        self.assertEqual(len(generator.generated), 1)
        for item in response["products"]:
            self.assertTrue(item["image_url"].startswith("/products/"))
            self.assertTrue((ROOT / "frontend" / "public" / item["image_url"].lstrip("/")).is_file())

    def test_catalog_has_five_distinct_models_per_product_type(self) -> None:
        with (ROOT / "demo_data" / "data" / "products.csv").open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            products = list(csv.DictReader(stream))
        families: dict[str, list[dict[str, str]]] = {}
        for product in products:
            families.setdefault(product["product_type"], []).append(product)

        self.assertEqual(len(products), 250)
        self.assertEqual(len(families), 50)
        for family in families.values():
            self.assertEqual(len(family), 5)
            self.assertEqual(len({product["brand"] for product in family}), 5)
            self.assertEqual(len({product["model"] for product in family}), 5)
            self.assertEqual(len({product["image_url"] for product in family}), 1)

    def test_gemini_generator_uses_generate_content_endpoint_and_key_header(self) -> None:
        class FakeResponse:
            def __enter__(self) -> "FakeResponse":
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def read(self) -> bytes:
                return b'{"candidates":[{"content":{"parts":[{"text":"A natural reply."}]}}]}'

        with patch("zentro_agent.urlopen", return_value=FakeResponse()) as urlopen:
            result = GeminiGenerator("test-key", "gemini-test").generate("system prompt", "user question")

        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        headers = {key.casefold(): value for key, value in request.header_items()}
        self.assertEqual(result, "A natural reply.")
        self.assertEqual(
            request.full_url,
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent",
        )
        self.assertEqual(headers["x-goog-api-key"], "test-key")
        self.assertEqual(payload["systemInstruction"]["parts"][0]["text"], "system prompt")
        self.assertEqual(payload["contents"][0]["parts"][0]["text"], "user question")

    def test_gemini_intent_understanding_uses_structured_json(self) -> None:
        class FakeResponse:
            def __enter__(self) -> "FakeResponse":
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def read(self) -> bytes:
                return (
                    b'{"candidates":[{"content":{"parts":[{"text":'
                    b'"{\\"intent\\":\\"product_search\\",\\"search_query\\":\\"mechanical keyboard\\",'
                    b'\\"resolved_query\\":\\"\\"}"}]}}]}'
                )

        with patch("zentro_agent.urlopen", return_value=FakeResponse()) as urlopen:
            intent = GeminiGenerator("test-key").understand(
                "ello can you list keyboads", [{"role": "user", "content": "I want keyboards"}]
            )

        payload = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual(intent, {
            "intent": "product_search",
            "search_query": "mechanical keyboard",
            "resolved_query": "",
        })
        self.assertEqual(payload["generationConfig"]["responseMimeType"], "application/json")
        self.assertEqual(payload["generationConfig"]["responseSchema"]["required"],
                         ["intent", "search_query", "resolved_query"])

    def test_groq_generator_uses_configured_key_model_and_chat_completion(self) -> None:
        class FakeResponse:
            def __enter__(self) -> "FakeResponse":
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def read(self) -> bytes:
                return b'{"choices":[{"message":{"content":"A warmer reply."}}]}'

        with patch("zentro_agent.urlopen", return_value=FakeResponse()) as urlopen:
            result = GroqGenerator("test-key", "test-model").generate("system prompt", "user question")

        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(result, "A warmer reply.")
        self.assertEqual(request.full_url, "https://api.groq.com/openai/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        self.assertEqual(payload["model"], "test-model")
        self.assertEqual(payload["messages"][0]["role"], "system")

    def test_groq_http_error_preserves_provider_reason_without_key(self) -> None:
        body = b'{"error":{"code":"model_access_denied","message":"Model requires Enterprise access."}}'
        failure = HTTPError(
            "https://api.groq.com/openai/v1/chat/completions",
            403,
            "Forbidden",
            hdrs=None,
            fp=BytesIO(body),
        )
        with patch("zentro_agent.urlopen", side_effect=failure):
            with self.assertRaises(RuntimeError) as raised:
                GroqGenerator("test-key").generate("system prompt", "user question")

        self.assertIn("HTTP 403", str(raised.exception))
        self.assertIn("model_access_denied", str(raised.exception))
        self.assertIn("Enterprise access", str(raised.exception))
        self.assertNotIn("test-key", str(raised.exception))

    def test_llm_interprets_typo_before_searching_catalog(self) -> None:
        response, generator = self._chat("ello can you list all digfferennt keyboads avaikable?")

        self.assertEqual(response["decision"], "product_search")
        self.assertTrue(response["products"])
        self.assertTrue(all("keyboard" in item["title"].casefold() for item in response["products"]))
        self.assertEqual(generator.understood, ["ello can you list all digfferennt keyboads avaikable?"])
        self.assertEqual(len(generator.generated), 1)

    def test_policy_faq_is_classified_and_composed_by_the_llm(self) -> None:
        response, generator = self._chat("Explain return policy")

        self.assertEqual(response["decision"], "answer")
        self.assertEqual(generator.understood, ["Explain return policy"])
        self.assertEqual(len(generator.generated), 1)

    def test_auto_provider_selects_groq_when_key_is_configured(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "LLM_PROVIDER": "auto",
                "GROQ_API_KEY": "test-key",
                "GROQ_MODEL": "openai/gpt-oss-20b",
            },
            clear=True,
        ):
            self.assertEqual(_llm_provider(), "groq")
            self.assertEqual(health()["groq_model"], "openai/gpt-oss-20b")

    def test_auto_provider_prefers_gemini_when_key_is_configured(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "LLM_PROVIDER": "auto",
                "GEMINI_API_KEY": "test-key",
                "GEMINI_MODEL": "gemini-test",
                "GROQ_API_KEY": "groq-key",
            },
            clear=True,
        ):
            self.assertEqual(_llm_provider(), "gemini")
            self.assertEqual(health()["gemini_model"], "gemini-test")

        with patch.dict("os.environ", {"LLM_PROVIDER": "auto"}, clear=True):
            self.assertEqual(_llm_provider(), "local")

    def test_api_defaults_to_bm25_retrieval(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(_retrieval_mode(), "bm25")

    def test_bm25_retrieval_builds_gemini_agent_without_embedding_model(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "LLM_PROVIDER": "gemini",
                "GEMINI_API_KEY": "test-key",
                "RETRIEVAL_MODE": "bm25",
            },
            clear=True,
        ), patch("src.api._agent", None), patch("src.api.GeminiGenerator") as generator, patch(
            "src.api.HybridRetriever"
        ) as retriever, patch("src.api.load_sections", return_value=[]), patch(
            "src.api.ZentroSupportAgent"
        ) as agent:
            _get_agent()

        generator.assert_called_once_with("test-key", "gemini-3.5-flash-lite")
        retriever.assert_called_once_with([], None, top_k=6)
        agent.assert_called_once_with(retriever.return_value, generator.return_value)

    def test_bm25_retriever_finds_matching_sections_without_an_embedder(self) -> None:
        sections = [
            Section("RET-1", "Return policy", "Return a product within thirty days.",
                    "POL-RET", "policy", "current", "", "en"),
            Section("DEL-1", "Shipping", "Orders ship within three business days.",
                    "POL-DEL", "policy", "current", "", "en"),
        ]
        retriever = HybridRetriever(sections, None, top_k=1)

        results = retriever.search("return product")

        self.assertEqual([item["section_id"] for item in results], ["RET-1"])
        self.assertGreater(results[0]["bm25_score"], 0)
        self.assertTrue(retriever.confident("return product", results))

    def test_invalid_provider_is_sanitized_in_health_status(self) -> None:
        with patch.dict("os.environ", {"LLM_PROVIDER": "test-secret-value"}, clear=True):
            status = health()

        self.assertEqual(status["llm_provider"], "invalid")
        self.assertNotIn("test-secret-value", repr(status))

    def test_speech_endpoint_returns_wav_audio(self) -> None:
        with patch.dict("os.environ", {"GNANI_TTS_API_KEY": "test-key"}, clear=True), patch(
            "gnani_voice.synthesize_reply", return_value=b"wav-data"
        ) as synthesize:
            response = synthesize_voice(SpeechRequest(text="Hello"))

        self.assertEqual(response.media_type, "audio/wav")
        self.assertEqual(response.body, b"wav-data")
        synthesize.assert_called_once_with("Hello", language="auto", api_key="test-key")

    def test_speech_endpoint_rejects_empty_audio(self) -> None:
        with patch.dict("os.environ", {"GNANI_TTS_API_KEY": "test-key"}, clear=True), patch(
            "gnani_voice.synthesize_reply", return_value=b""
        ):
            with self.assertRaises(HTTPException) as raised:
                synthesize_voice(SpeechRequest(text="Hello"))

        self.assertEqual(raised.exception.status_code, 502)
        self.assertIn("empty audio", raised.exception.detail)

    def test_unmatched_support_query_does_not_offer_human_handoff(self) -> None:
        class UnusedGenerator(_TestGenerator):
            def understand(self, message: str, history: list[dict[str, str]] | None = None) -> dict[str, str]:
                return {"intent": "general_support", "search_query": "", "resolved_query": message}

        with patch("zentro_agent.DATA_ROOT", ROOT / "demo_data"):
            generator = UnusedGenerator()
            agent = ZentroSupportAgent(_EmptyRetriever(), generator)  # type: ignore[arg-type]
            result = agent.respond("qzxvzz unusual mystery")

        self.assertNotIn("human", result["text"].casefold())
        self.assertIn("rephrase", result["text"].casefold())
        self.assertEqual(len(generator.generated), 1)

    def test_undecided_shopping_request_does_not_trigger_recommendations(self) -> None:
        response, _ = self._chat("I don't know what to buy")

        self.assertEqual(response["decision"], "no_unsolicited_recommendations")
        self.assertEqual(response["products"], [])
        self.assertIn("Come back when you’ve decided", response["text"])

    def test_unmatched_product_search_does_not_offer_alternatives(self) -> None:
        response, _ = self._chat("Find me a telescope")

        self.assertEqual(response["decision"], "no_catalog_match")
        self.assertEqual(response["products"], [])
        self.assertIn("suggest alternatives", response["text"])

    def test_budget_hides_items_that_exceed_the_requested_limit(self) -> None:
        response, _ = self._chat("Find wireless headphones under ₹1000")

        self.assertEqual(response["decision"], "no_catalog_match")
        self.assertEqual(response["products"], [])
        self.assertIn("within ₹1,000", response["text"])


if __name__ == "__main__":
    unittest.main()
