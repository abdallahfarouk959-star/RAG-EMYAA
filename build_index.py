import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "data" / "clorectal cancer pdf.pdf"
VECTORSTORE_PATH = BASE_DIR / "vectorstore"
METADATA_PATH = BASE_DIR / "metadata.json"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def clean_text(text: str) -> str:
    if not text:
        return ""

    replacements = {
        "\u00ad": "",
        "ﬁ": "fi",
        "ﬂ": "fl",
        "ﬀ": "ff",
        "ﬃ": "ffi",
        "ﬄ": "ffl",
        "￾": "",
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s+\d+\s*$", "", text)

    return text.strip()


HEADER_PATTERNS = [
    r"Current Oncology Reports \(2025\) 27:1115.?1130",
    r"Current Oncology Reports \(2025\)",
]

FOOTER_PATTERNS = [
    r"\b1\s*3\s*$",
    r"\b\d{4}\s*$",
]


def remove_headers_footers(text: str) -> str:
    for pattern in HEADER_PATTERNS:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)

    for pattern in FOOTER_PATTERNS:
        text = re.sub(pattern, "", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def build_index():
    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"PDF not found: {PDF_PATH}\n"
            "Put your source PDF inside the data/ folder."
        )

    print(f"Loading PDF: {PDF_PATH}")

    loader = PyPDFLoader(str(PDF_PATH))
    pages = loader.load()

    clean_pages = []

    for page in pages:
        cleaned = clean_text(page.page_content)

        if not cleaned:
            continue

        metadata = dict(page.metadata)
        page_number = metadata.get("page")

        if page_number is not None:
            metadata["page_number"] = page_number + 1

        metadata["source"] = PDF_PATH.name

        clean_pages.append(
            Document(
                page_content=cleaned,
                metadata=metadata,
            )
        )

    for doc in clean_pages:
        doc.page_content = remove_headers_footers(doc.page_content)

    clean_pages = [
        doc for doc in clean_pages
        if len(doc.page_content.strip()) >= 100
    ]

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        length_function=len,
        separators=[
            "\n\n",
            "\n",
            ". ",
            "? ",
            "! ",
            "; ",
            ", ",
            " ",
            "",
        ],
    )

    chunks = text_splitter.split_documents(clean_pages)

    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
        chunk.metadata["source"] = PDF_PATH.name

        if "page_number" not in chunk.metadata:
            chunk.metadata["page_number"] = (
                chunk.metadata.get("page", 0) + 1
            )

    unique_chunks = []
    seen = set()

    for chunk in chunks:
        normalized = re.sub(
            r"\s+",
            " ",
            chunk.page_content.lower(),
        ).strip()

        if normalized in seen:
            continue

        seen.add(normalized)
        unique_chunks.append(chunk)

    chunks = unique_chunks

    print(f"Pages: {len(pages)}")
    print(f"Usable pages: {len(clean_pages)}")
    print(f"Unique chunks: {len(chunks)}")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings,
    )

    VECTORSTORE_PATH.mkdir(exist_ok=True)

    vectorstore.save_local(str(VECTORSTORE_PATH))

    metadata = {
        "source_pdf": PDF_PATH.name,
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": 900,
        "chunk_overlap": 150,
        "num_chunks": len(chunks),
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"Vectorstore saved to: {VECTORSTORE_PATH}")
    print(f"Metadata saved to: {METADATA_PATH}")


if __name__ == "__main__":
    build_index()
