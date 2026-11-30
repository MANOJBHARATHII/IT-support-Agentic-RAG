from app.services.injestion import load_file, chunk_documents
from pathlib import Path
from app.rag.vectorstore import add_documents
project_dir = Path(__file__).resolve().parent
docs = load_file(project_dir / "data" / "sample_kb" / "company_handbook.md")
chunks = chunk_documents(docs)

add_documents(chunks)