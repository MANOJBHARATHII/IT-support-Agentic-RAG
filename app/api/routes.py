from pathlib import Path
from tempfile import TemporaryDirectory
import secrets
from fastapi import APIRouter, UploadFile, File, HTTPException, Header, Form
from pydantic import BaseModel, Field, field_validator
from langchain_core.documents import Document
from app.core.config import get_settings
from app.rag.workflow import ask
from app.rag.vectorstore import add_documents 
from app.services.ingestion import load_file, chunk_documents, SUPPORTED
from app.services.audit import write_audit

router = APIRouter(prefix="/api")
settings = get_settings()
_INSECURE_ADMIN_KEYS = {
    "change-me",
    "change-me-in-production",
    "your-secure-key",
    "replace_with_a_long_random_secret",
}
MAX_CHAT_ATTACHMENT_BYTES = 10 * 1024 * 1024

class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=3000)

    @field_validator("question", mode="before")
    @classmethod
    def strip_question(cls, value):
        return value.strip() if isinstance(value, str) else value


def _is_exhausted_openai_quota(exc: Exception) -> bool:
    if getattr(exc, "status_code", None) != 429:
        return False

    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        error = body.get("error", body)
        if isinstance(error, dict) and error.get("code") in {
            "insufficient_quota",
            "credit_balance_exhausted",
        }:
            return True

    message = str(exc).lower()
    return "insufficient_quota" in message or "credit_balance_exhausted" in message


@router.get("/health")
def health():
    return {"status": "ok", "service": settings.app_name}


@router.post("/chat")
def chat(payload: ChatRequest):
    return _answer_chat(payload)


@router.post("/chat/attachment")
async def chat_with_attachment(
    question: str = Form(...),
    file: UploadFile = File(...),
):
    question = question.strip()
    if not 2 <= len(question) <= 3000:
        raise HTTPException(
            status_code=422,
            detail="Question must contain 2 to 3000 characters.",
        )
    payload = ChatRequest(question=question)
    filename = Path((file.filename or "").replace("\\", "/")).name
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(
            status_code=400,
            detail=f"Supported: {', '.join(sorted(SUPPORTED))}",
        )

    try:
        content = await file.read(MAX_CHAT_ATTACHMENT_BYTES + 1)
    finally:
        await file.close()
    if len(content) > MAX_CHAT_ATTACHMENT_BYTES:
        raise HTTPException(status_code=413, detail="Attachment exceeds the 10 MB limit.")

    with TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / f"attachment{suffix}"
        path.write_bytes(content)
        docs = load_file(path)

    if not any(document.page_content.strip() for document in docs):
        raise HTTPException(status_code=400, detail="The attachment contains no readable text.")

    for document in docs:
        document.metadata["source"] = filename
    chunks = chunk_documents(docs)
    if not chunks:
        raise HTTPException(status_code=400, detail="The attachment contains no readable text.")
    return _answer_chat(payload, attached_docs=chunks)


def _answer_chat(
    payload: ChatRequest,
    attached_docs: list[Document] | None = None,
):
    try:
        result = ask(payload.question, attached_docs=attached_docs)
        write_audit(payload.question, result["source_used"], result.get("trace", []))

        return {
            "answer": result["answer"],
            "source_used": result["source_used"],
            "trace": result.get("trace", []),
            "citations": result.get("citations", []),
            "rewritten_query": result.get("current_query", payload.question),

        }

    except Exception as exc:
        if _is_exhausted_openai_quota(exc):
            raise HTTPException(
                status_code=503,
                detail=(
                    "OpenAI API credits are exhausted. Configure GROQ_API_KEY for chat, "
                    "or use sentence-transformers/all-MiniLM-L6-v2 embeddings with a "
                    "matching 384-dimension Pinecone index. Restart after changing .env."
                ),
            ) from exc
        raise HTTPException(status_code=500, detail=str(exc)) from exc



@router.post("/ingest")
async def ingest(file: UploadFile = File(...), x_admin_key: str = Header(default="")):
    configured_admin_key = settings.admin_api_key.strip()
    if (
        len(configured_admin_key) < 32
        or configured_admin_key.lower() in _INSECURE_ADMIN_KEYS
    ):
        raise HTTPException(
            status_code=503,
            detail=(
                "Document ingestion is disabled until ADMIN_API_KEY is set to a "
                "non-placeholder secret of at least 32 characters."
            ),
        )
    if not secrets.compare_digest(x_admin_key, configured_admin_key):
        raise HTTPException(status_code=401, detail="Invalid admin key")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(status_code=400, detail=f"Supported: {', '.join(sorted(SUPPORTED))}")
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / Path(file.filename).name
    dest.write_bytes(await file.read())
    docs = load_file(dest)
    chunks = chunk_documents(docs)
    ids = add_documents(chunks)
    return {"message": "Document indexed", "file": dest.name, "chunks": len(chunks), "ids_created": len(ids)}