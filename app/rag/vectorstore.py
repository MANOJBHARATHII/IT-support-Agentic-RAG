import time
from fastembed import TextEmbedding
from pinecone import Pinecone, ServerlessSpec
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from app.core.config import get_settings

settings = get_settings()

_embeddings = None
_vectorstore = None


class _FastEmbedEmbeddings(Embeddings):
    def __init__(self, model_name: str):
        self._model = TextEmbedding(model_name=model_name, threads=1)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(self._model.query_embed(text)).tolist()


#Dimentions
EMBEDDING_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
    "all-minilm-l6-v2": 384,
}
#D-Embeddings
def get_embedding_dimension(model_name: str | None = None) -> int:
    name = model_name or settings.embedding_model
    if not name:
        raise RuntimeError("Embedding model is not configured")

    normalized = name.lower()
    if normalized in EMBEDDING_DIMENSIONS:
        return EMBEDDING_DIMENSIONS[normalized]
    if "text-embedding-3-small" in normalized:
        return 1536
    if "text-embedding-3-large" in normalized:
        return 3072
    if "text-embedding-ada-002" in normalized:
        return 1536
    if "all-minilm" in normalized:
        return 384

    raise ValueError(
        f"Unsupported embedding model '{model_name or settings.embedding_model}' for Pinecone. "
        "Add the matching dimension to EMBEDDING_DIMENSIONS."
    )
#Embedding
def get_embeddings():
    global _embeddings
    if _embeddings is None:
        model_name = settings.embedding_model
        normalized = model_name.lower()
        if normalized in {
            "text-embedding-3-small",
            "text-embedding-3-large",
            "text-embedding-ada-002",
        }:
            if not settings.openai_api_key:
                raise RuntimeError("OPENAI_API_KEY is missing")
            _embeddings = OpenAIEmbeddings(
                model=model_name,
                api_key=settings.openai_api_key,
            )
        elif "all-minilm" in normalized:
            _embeddings = _FastEmbedEmbeddings(model_name=model_name)
        else:
            raise ValueError(f"Unsupported embedding model: {model_name}")
    return _embeddings
#Pinecone-setup
def ensure_index():
    if not settings.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is missing")

    desired_dimension = get_embedding_dimension()
    pc = Pinecone(api_key=settings.pinecone_api_key)
    names = pc.list_indexes().names()

    if settings.pinecone_index_name in names:
        index_info = pc.describe_index(settings.pinecone_index_name)
        current_dimension = getattr(index_info, "dimension", None)
        if current_dimension is None and isinstance(index_info, dict):
            current_dimension = index_info.get("dimension")

        if current_dimension is not None and current_dimension != desired_dimension:
            raise ValueError(
                f"Pinecone index '{settings.pinecone_index_name}' has dimension "
                f"{current_dimension}, but embedding model '{settings.embedding_model}' "
                f"requires {desired_dimension}. Configure an index with the matching "
                "dimension; the existing index was not changed."
            )

    if settings.pinecone_index_name not in names:
        pc.create_index(
            name=settings.pinecone_index_name,
            dimension=desired_dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(settings.pinecone_index_name).status["ready"]:
            time.sleep(1)

    return pc.Index(settings.pinecone_index_name)
#Vector-Store
def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        index = ensure_index()
        _vectorstore = PineconeVectorStore(
            index=index,
            embedding=get_embeddings(),
            namespace=settings.pinecone_namespace,
        )
    return _vectorstore

#Retriever
def get_retriever():
    return get_vectorstore().as_retriever(search_kwargs={"k": settings.top_k})

#In future add any New-Document
def add_documents(chunks):
    store = get_vectorstore()
    return store.add_documents(chunks)