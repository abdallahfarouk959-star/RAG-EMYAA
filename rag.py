import json
import os
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from google import genai


BASE_DIR = Path(__file__).resolve().parent
VECTORSTORE_PATH = BASE_DIR / "vectorstore"
METADATA_PATH = BASE_DIR / "metadata.json"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_NAME = "gemini-3.6-flash"

SYSTEM_INSTRUCTION = """
You are a retrieval-augmented question answering assistant.

Your answers must be based ONLY on the provided context.

Rules:

1. Do not use outside knowledge.
2. Do not invent facts.
3. If the answer is not supported by the context, say:
   "I don't know based on the provided document."
4. Answer clearly and directly.
5. When possible, mention the page number supporting the answer.
6. Distinguish between facts stated in the document and your own reasoning.
7. Do not make medical recommendations beyond what the document states.
8. Preserve medical terminology accurately.
"""


@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@st.cache_resource
def get_vectorstore():
    embeddings = get_embeddings()

    if not VECTORSTORE_PATH.exists():
        raise FileNotFoundError(
            f"Vectorstore not found at: {VECTORSTORE_PATH}. "
            "Run build_index.py before starting Streamlit."
        )

    return FAISS.load_local(
        str(VECTORSTORE_PATH),
        embeddings,
        allow_dangerous_deserialization=True,
    )


@st.cache_resource
def get_client():
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Add it to Streamlit Secrets "
            "or set it as an environment variable."
        )

    return genai.Client(api_key=api_key)


def get_retriever(k: int = 5):
    vectorstore = get_vectorstore()

    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": max(20, k * 4),
            "lambda_mult": 0.7,
        },
    )


def build_context(documents: List[Document]) -> str:
    context_parts = []

    for i, doc in enumerate(documents):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page_number", "Unknown")

        context_parts.append(
            f"""
SOURCE {i + 1}
File: {source}
Page: {page}

{doc.page_content}
"""
        )

    return "\n\n".join(context_parts)


def ask_gemini(question: str, context: str) -> str:
    client = get_client()

    prompt = f"""
{SYSTEM_INSTRUCTION}

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
    )

    if not response.text:
        return "I don't know based on the provided document."

    return response.text


def rag_query(question: str, k: int = 5) -> Dict[str, Any]:
    retriever = get_retriever(k)
    documents = retriever.invoke(question)

    if not documents:
        return {
            "answer": "I don't know based on the provided document.",
            "sources": [],
        }

    context = build_context(documents)
    answer = ask_gemini(question, context)

    sources = [
        {
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page_number", "Unknown"),
            "chunk_id": doc.metadata.get("chunk_id", "Unknown"),
        }
        for doc in documents
    ]

    return {
        "answer": answer,
        "sources": sources,
    }
