from collections import deque
import asyncio
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.testclient import TestClient
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from app.api import routes
from app.api.routes import _is_exhausted_openai_quota
from app.core.config import get_settings
from app.rag import workflow
from app.rag.state import EvidenceGrade, RouteDecision
from app.rag import vectorstore
from app.rag.vectorstore import get_embedding_dimension


class FakeStructuredOutput:
    def __init__(self, owner, schema):
        self.owner = owner
        self.schema = schema

    def invoke(self, prompt):
        _ = prompt
        queue = self.owner.routes if self.schema is RouteDecision else self.owner.grades
        return queue.popleft()


class FakeLLM:
    def __init__(self, routes=(), grades=(), responses=()):
        self.routes = deque(routes)
        self.grades = deque(grades)
        self.responses = deque(responses)

    def with_structured_output(self, schema, method=None):
        if method != "json_mode":
            raise AssertionError(f"Unexpected structured-output method: {method}")
        return FakeStructuredOutput(self, schema)

    def invoke(self, prompt):
        _ = prompt
        return SimpleNamespace(content=self.responses.popleft())


class FakeRetriever:
    def __init__(self, documents_by_call):
        self.documents_by_call = deque(documents_by_call)

    def invoke(self, query):
        _ = query
        return self.documents_by_call.popleft()


class FakeWebSearch:
    def invoke(self, request):
        _ = request
        return {
            "answer": "Vendor guidance",
            "results": [
                {
                    "title": "Vendor support",
                    "url": "https://vendor.example/support",
                    "content": "Relevant support steps",
                }
            ],
        }


class RagWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.document = Document(
            page_content="Connect to the VPN using the company client.",
            metadata={"source": "service_desk.md"},
        )

    def test_direct_route_does_not_retrieve_documents(self):
        fake_llm = FakeLLM(
            routes=[RouteDecision(route="direct")],
            responses=["Hello! How can I help?"],
        )
        with patch.object(workflow, "llm", return_value=fake_llm), patch.object(
            workflow, "get_retriever", side_effect=AssertionError("unexpected retrieval")
        ):
            result = workflow.ask("Hello")

        self.assertEqual(result["source_used"], "direct")
        self.assertEqual(result["answer"], "Hello! How can I help?")

    def test_good_private_evidence_generates_private_answer_and_citation(self):
        fake_llm = FakeLLM(
            routes=[RouteDecision(route="kb")],
            grades=[EvidenceGrade(grade="good")],
            responses=["Use the company VPN client."],
        )
        retriever = FakeRetriever([[self.document]])
        with patch.object(workflow, "llm", return_value=fake_llm), patch.object(
            workflow, "get_retriever", return_value=retriever
        ):
            result = workflow.ask("How do I connect to the VPN?")

        self.assertEqual(result["source_used"], "private_kb")
        self.assertEqual(result["citations"][0]["title"], "service_desk.md")
        self.assertIn("KB evidence grade → GOOD", result["trace"])

    def test_attachment_answers_from_request_scoped_chunks_without_kb_or_web(self):
        fake_llm = FakeLLM(
            grades=[EvidenceGrade(grade="good")],
            responses=["Use the company VPN client, according to the attached file."],
        )
        attachment_retriever = FakeRetriever([[self.document]])
        attachment_store = SimpleNamespace(
            as_retriever=lambda **kwargs: attachment_retriever
        )
        with (
            patch.object(workflow, "llm", return_value=fake_llm),
            patch.object(
                workflow.InMemoryVectorStore,
                "from_documents",
                return_value=attachment_store,
            ),
            patch.object(workflow, "get_embeddings", return_value=object()),
            patch.object(
                workflow,
                "get_retriever",
                side_effect=AssertionError("attachment should not query shared KB"),
            ),
            patch.object(
                workflow,
                "web_search_tool",
                side_effect=AssertionError("attachment should not use external search"),
            ),
        ):
            result = workflow.ask(
                "What does this document say about VPN?",
                attached_docs=[self.document],
            )

        self.assertEqual(result["source_used"], "attachment")
        self.assertEqual(result["citations"][0]["type"], "attachment")
        self.assertEqual(result["citations"][0]["title"], "service_desk.md")
        self.assertIn("Attachment retrieval → 1 chunks", result["trace"])

    def test_weak_attachment_evidence_does_not_fall_back_to_web(self):
        fake_llm = FakeLLM(grades=[EvidenceGrade(grade="weak")])
        attachment_store = SimpleNamespace(
            as_retriever=lambda **kwargs: FakeRetriever([[self.document]])
        )
        with (
            patch.object(workflow, "llm", return_value=fake_llm),
            patch.object(
                workflow.InMemoryVectorStore,
                "from_documents",
                return_value=attachment_store,
            ),
            patch.object(workflow, "get_embeddings", return_value=object()),
            patch.object(
                workflow,
                "web_search_tool",
                side_effect=AssertionError("attachment should not use external search"),
            ),
        ):
            result = workflow.ask("Unanswerable question", attached_docs=[self.document])

        self.assertEqual(result["source_used"], "insufficient_evidence")
        self.assertIn("attached document", result["answer"])

    def test_weak_private_evidence_uses_web_results_and_citations(self):
        fake_llm = FakeLLM(
            routes=[RouteDecision(route="kb")],
            grades=[
                EvidenceGrade(grade="weak"),
                EvidenceGrade(grade="good"),
            ],
            responses=["Follow the vendor support steps."],
        )
        retriever = FakeRetriever([[]])
        with patch.object(workflow, "llm", return_value=fake_llm), patch.object(
            workflow, "get_retriever", return_value=retriever
        ), patch.object(workflow, "web_search_tool", return_value=FakeWebSearch()):
            result = workflow.ask("How do I resolve this vendor issue?")

        self.assertEqual(result["source_used"], "web_search")
        self.assertEqual(result["citations"][0]["url"], "https://vendor.example/support")
        self.assertIn("Web fallback → Tavily search", result["trace"])

    def test_weak_web_evidence_rewrites_query_and_retries_private_kb(self):
        fake_llm = FakeLLM(
            routes=[RouteDecision(route="kb")],
            grades=[
                EvidenceGrade(grade="weak"),
                EvidenceGrade(grade="weak"),
                EvidenceGrade(grade="good"),
            ],
            responses=["rewritten VPN query", "Use the company VPN client."],
        )
        retriever = FakeRetriever([[], [self.document]])
        with (
            patch.object(workflow, "llm", return_value=fake_llm),
            patch.object(workflow, "get_retriever", return_value=retriever),
            patch.object(workflow, "web_search_tool", return_value=FakeWebSearch()),
            patch.object(workflow.settings, "max_retries", 1),
        ):
            result = workflow.ask("VPN issue")

        self.assertEqual(result["retry_count"], 1)
        self.assertEqual(result["source_used"], "private_kb")
        self.assertTrue(any("Query rewrite" in entry for entry in result["trace"]))

    def test_retry_limit_stops_on_insufficient_evidence(self):
        fake_llm = FakeLLM(
            routes=[RouteDecision(route="kb")],
            grades=[
                EvidenceGrade(grade="weak"),
                EvidenceGrade(grade="weak"),
                EvidenceGrade(grade="weak"),
                EvidenceGrade(grade="weak"),
            ],
            responses=["rewritten query"],
        )
        retriever = FakeRetriever([[], []])
        with (
            patch.object(workflow, "llm", return_value=fake_llm),
            patch.object(workflow, "get_retriever", return_value=retriever),
            patch.object(workflow, "web_search_tool", return_value=FakeWebSearch()),
            patch.object(workflow.settings, "max_retries", 1),
        ):
            result = workflow.ask("Unclear support question")

        self.assertEqual(result["retry_count"], 1)
        self.assertEqual(result["source_used"], "insufficient_evidence")
        self.assertIn("Stopped → insufficient reliable evidence", result["trace"])

    def test_chat_question_is_trimmed_and_blank_input_is_rejected(self):
        self.assertEqual(routes.ChatRequest(question="  hello  ").question, "hello")
        with self.assertRaises(ValidationError):
            routes.ChatRequest(question="   ")

    def test_exhausted_openai_credits_are_distinguished_from_rate_limits(self):
        class ApiError(Exception):
            status_code = 429
            body = {"error": {"code": "credit_balance_exhausted"}}

        class RateLimitError(Exception):
            status_code = 429
            body = {"error": {"code": "rate_limit_exceeded"}}

        self.assertTrue(_is_exhausted_openai_quota(ApiError()))
        self.assertFalse(_is_exhausted_openai_quota(RateLimitError()))

    def test_default_embedding_dimension_matches_local_minilm(self):
        self.assertEqual(
            get_embedding_dimension("sentence-transformers/all-MiniLM-L6-v2"),
            384,
        )

    def test_local_minilm_uses_fastembed_and_returns_langchain_vectors(self):
        class FakeVector:
            def tolist(self):
                return [0.1, 0.2, 0.3]

        class FakeFastEmbed:
            def __init__(self, model_name, threads):
                self.model_name = model_name
                self.threads = threads

            def embed(self, texts):
                return iter(FakeVector() for _ in texts)

            def query_embed(self, text):
                _ = text
                return iter([FakeVector()])

        original_embeddings = vectorstore._embeddings
        try:
            vectorstore._embeddings = None
            with patch.object(vectorstore, "TextEmbedding", FakeFastEmbed):
                embeddings = vectorstore.get_embeddings()

            self.assertEqual(
                embeddings._model.model_name,
                "sentence-transformers/all-MiniLM-L6-v2",
            )
            self.assertEqual(embeddings._model.threads, 1)
            self.assertEqual(embeddings.embed_documents(["VPN"]), [[0.1, 0.2, 0.3]])
            self.assertEqual(embeddings.embed_query("VPN"), [0.1, 0.2, 0.3])
        finally:
            vectorstore._embeddings = original_embeddings

    def test_groq_is_preferred_and_openai_remains_a_fallback(self):
        settings = get_settings()
        original_groq_key = settings.groq_api_key
        original_openai_key = settings.openai_api_key
        original_llm = workflow._llm
        try:
            settings.groq_api_key = "offline-test-groq-key"
            settings.openai_api_key = "offline-test-openai-key"
            workflow._llm = None
            self.assertIsInstance(workflow.llm(), ChatGroq)

            settings.groq_api_key = ""
            workflow._llm = None
            self.assertIsInstance(workflow.llm(), ChatOpenAI)
        finally:
            settings.groq_api_key = original_groq_key
            settings.openai_api_key = original_openai_key
            workflow._llm = original_llm

    def test_tavily_wrapper_receives_configured_key(self):
        settings = get_settings()
        original_key = settings.tavily_api_key
        original_tool = workflow._web_search
        try:
            settings.tavily_api_key = "offline-test-tavily-key"
            workflow._web_search = None
            tool = workflow.web_search_tool()
            self.assertEqual(
                tool.api_wrapper.tavily_api_key.get_secret_value(),
                "offline-test-tavily-key",
            )
        finally:
            settings.tavily_api_key = original_key
            workflow._web_search = original_tool

    def test_ingestion_is_disabled_for_missing_or_placeholder_admin_keys(self):
        upload = UploadFile(filename="policy.txt", file=BytesIO(b"policy"))
        for configured_key in ("", "change-me", "replace_with_a_long_random_secret"):
            with self.subTest(configured_key="not configured securely"):
                with patch.object(routes.settings, "admin_api_key", configured_key):
                    with self.assertRaises(HTTPException) as raised:
                        asyncio.run(routes.ingest(file=upload, x_admin_key=""))

                self.assertEqual(raised.exception.status_code, 503)
                self.assertIn("ADMIN_API_KEY", raised.exception.detail)

    def test_ingestion_with_a_strong_key_uses_the_indexing_pipeline(self):
        with TemporaryDirectory() as upload_dir:
            upload = UploadFile(filename="policy.txt", file=BytesIO(b"policy"))
            with (
                patch.object(routes.settings, "admin_api_key", "k" * 40),
                patch.object(routes.settings, "upload_dir", upload_dir),
                patch.object(routes, "load_file", return_value=[self.document]),
                patch.object(routes, "chunk_documents", return_value=[self.document]),
                patch.object(routes, "add_documents", return_value=["vector-id"]),
            ):
                result = asyncio.run(
                    routes.ingest(file=upload, x_admin_key="k" * 40)
                )
            file_was_saved = Path(upload_dir, "policy.txt").is_file()

        self.assertEqual(result["chunks"], 1)
        self.assertEqual(result["ids_created"], 1)
        self.assertTrue(file_was_saved)

    def test_chat_attachment_uses_file_as_ephemeral_context(self):
        upload = UploadFile(filename="policy.txt", file=BytesIO(b"policy"))
        loaded_paths = []
        parsed_document = Document(
            page_content="Use the company VPN client.",
            metadata={"source": "temporary-path"},
        )
        chat_result = {
            "answer": "Use the company VPN client.",
            "source_used": "attachment",
            "trace": [],
            "citations": [],
            "current_query": "VPN setup",
        }
        def load_attachment(path):
            loaded_paths.append(Path(path))
            return [parsed_document]

        with (
            patch.object(routes, "load_file", side_effect=load_attachment),
            patch.object(routes, "chunk_documents", side_effect=lambda docs: list(docs)),
            patch.object(routes, "ask", return_value=chat_result) as ask,
            patch.object(routes, "write_audit"),
            patch.object(
                routes,
                "add_documents",
                side_effect=AssertionError("chat attachments must not enter shared KB"),
            ),
        ):
            result = asyncio.run(
                routes.chat_with_attachment(
                    question="  VPN setup  ",
                    file=upload,
                )
            )

        self.assertEqual(result["source_used"], "attachment")
        self.assertEqual(ask.call_args.kwargs["attached_docs"][0].metadata["source"], "policy.txt")
        self.assertFalse(loaded_paths[0].exists())

    def test_chat_attachment_endpoint_accepts_multipart_request(self):
        test_app = FastAPI()
        test_app.include_router(routes.router)
        document = Document(
            page_content="Reset instructions",
            metadata={"source": "temporary-path"},
        )
        response_data = {
            "answer": "Follow the attached reset instructions.",
            "source_used": "attachment",
            "trace": [],
            "citations": [],
            "current_query": "Summarize this",
        }
        with (
            patch.object(routes, "load_file", return_value=[document]),
            patch.object(routes, "chunk_documents", side_effect=lambda docs: list(docs)),
            patch.object(routes, "ask", return_value=response_data),
            patch.object(routes, "write_audit"),
        ):
            response = TestClient(test_app).post(
                "/api/chat/attachment",
                data={"question": "Summarize this"},
                files={"file": ("reset.txt", b"Reset instructions", "text/plain")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["source_used"], "attachment")

    def test_chat_attachment_rejects_unsupported_and_oversized_files(self):
        unsupported = UploadFile(filename="image.png", file=BytesIO(b"image"))
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(
                routes.chat_with_attachment(
                    question="What is in this file?",
                    file=unsupported,
                )
            )
        self.assertEqual(raised.exception.status_code, 400)

        oversized = UploadFile(filename="policy.txt", file=BytesIO(b"12345"))
        with patch.object(routes, "MAX_CHAT_ATTACHMENT_BYTES", 4):
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(
                    routes.chat_with_attachment(
                        question="What is in this file?",
                        file=oversized,
                    )
                )
        self.assertEqual(raised.exception.status_code, 413)


if __name__ == "__main__":
    unittest.main()
