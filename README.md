# Colorectal Cancer RAG — Streamlit

A Streamlit deployment of the RAG pipeline from the original Colab notebook.

## 1. Install

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Then:

```bash
pip install -r requirements.txt
```

## 2. Add the PDF

Put the source PDF here:

```text
data/clorectal cancer pdf.pdf
```

## 3. Create the FAISS index

Run once:

```bash
python build_index.py
```

This creates:

```text
vectorstore/
metadata.json
```

## 4. Add Gemini API key

For local development, create:

```text
.streamlit/secrets.toml
```

with:

```toml
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
```

Do not commit this file.

## 5. Run Streamlit

```bash
streamlit run app.py
```

## 6. Streamlit Cloud deployment

Push the project to GitHub, then create a Streamlit app using `app.py`.

In Streamlit Cloud, add the secret:

```toml
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
```

### Important

The FAISS vectorstore is expected to already exist in the repository. If it is not committed, the app will show an error telling you to run `build_index.py`.

The application uses the same core RAG choices as the original notebook:
- `all-MiniLM-L6-v2` embeddings
- FAISS
- MMR retrieval
- `k=5` by default
- `fetch_k=20`
- `lambda_mult=0.7`
- Gemini for answer generation
