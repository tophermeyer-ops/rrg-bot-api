import os, io, re
from typing import List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import psycopg
from google.cloud import storage, secretmanager
from PyPDF2 import PdfReader
import requests

PROJECT_ID = os.environ.get("PROJECT_ID")
REGION     = os.environ.get("REGION", "us-central1")
BUCKET     = os.environ.get("BUCKET")
INSTANCE   = os.environ.get("INSTANCE")
DB_NAME    = os.environ.get("DB_NAME", "botdb")
DB_USER    = os.environ.get("DB_USER", "botuser")
EMB_MODEL  = os.environ.get("EMB_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "gpt-4o-mini")

DB_HOST = f"/cloudsql/{PROJECT_ID}:{REGION}:{INSTANCE}"

def access_secret(name: str) -> str:
    client = secretmanager.SecretManagerServiceClient()
    path = client.secret_version_path(PROJECT_ID, name, "latest")
    return client.access_secret_version(request={"name": path}).payload.data.decode("utf-8")

OPENAI_API_KEY = None

def openai_embed(texts: List[str]) -> List[List[float]]:
    global OPENAI_API_KEY
    if OPENAI_API_KEY is None:
        OPENAI_API_KEY = access_secret("OPENAI_API_KEY")
    r = requests.post(
        "https://api.openai.com/v1/embeddings",
        headers={"Authorization": "Bearer " + OPENAI_API_KEY},
        json={"model": EMB_MODEL, "input": texts},
        timeout=60
    )
    r.raise_for_status()
    return [d["embedding"] for d in r.json()["data"]]

def openai_chat(prompt: str) -> str:
    global OPENAI_API_KEY
    if OPENAI_API_KEY is None:
        OPENAI_API_KEY = access_secret("OPENAI_API_KEY")
    r = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": "Bearer " + OPENAI_API_KEY},
        json={
            "model": CHAT_MODEL,
            "messages": [
                {"role": "system", "content": "Answer using only the provided context. If missing, say you don't know."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.2
        },
        timeout=90
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

def chunk_text(text: str) -> List[str]:
    paras = re.split(r"\n\s*\n", text)
    chunks, cur = [], ""
    for p in paras:
        if len(cur) + len(p) < 1500:
            cur += ("\n\n" if cur else "") + p
        else:
            if cur: chunks.append(cur)
            cur = p
    if cur: chunks.append(cur)
    return chunks

def extract_text_from_pdf(blob_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(blob_bytes))
    return "\n".join(page.extract_text() or "" for page in reader.pages)

def get_db():
    db_pass = access_secret("DB_PASS")
    return psycopg.connect(dbname=DB_NAME, user=DB_USER, password=db_pass, host=DB_HOST)

app = FastAPI()

class QueryRequest(BaseModel):
    question: str
    k: int = 6

@app.get("/")
def health():
    return {"ok": True, "service": "rrg-bot"}

@app.post("/ingest")
def ingest():
    if not BUCKET:
        raise HTTPException(500, "BUCKET env var missing")

    storage_client = storage.Client()
    blobs = storage_client.list_blobs(BUCKET, prefix="incoming/")

    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS documents (
      id BIGSERIAL PRIMARY KEY,
      path TEXT NOT NULL,
      chunk_index INT NOT NULL,
      content TEXT NOT NULL,
      embedding vector(1536)
    );
    """)

    for blob in blobs:
        if blob.name.endswith("/"):
            continue
        data = blob.download_as_bytes()
        path = blob.name
        if path.lower().endswith(".pdf"):
            text = extract_text_from_pdf(data)
        elif path.lower().endswith((".txt", ".md")):
            text = data.decode("utf-8", errors="ignore")
        else:
            continue

        chunks = chunk_text(text)
        if not chunks:
            continue

        cur.execute("DELETE FROM documents WHERE path=%s;", (path,))
        vecs = []
        for i in range(0, len(chunks), 32):
            vecs += openai_embed(chunks[i:i+32])

        for idx, (content, emb) in enumerate(zip(chunks, vecs)):
            cur.execute(
                "INSERT INTO documents (path, chunk_index, content, embedding) VALUES (%s,%s,%s,%s);",
                (path, idx, content, emb)
            )

    conn.commit()
    cur.close()
    conn.close()
    return {"status": "ok"}

@app.post("/query")
def query(req: QueryRequest):
    emb = openai_embed([req.question])[0]
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
      SELECT content, path
      FROM documents
      ORDER BY embedding <-> %s
      LIMIT %s;
    """, (emb, req.k))
    rows = cur.fetchall()
    cur.close()
    conn.close()

    if not rows:
        return {"answer": "I don't have relevant context yet. Try ingesting documents."}

    context = "\n\n---\n\n".join([r[0][:1500] for r in rows])
    prompt = (
      "Answer the user's question using ONLY the context below.\n\n"
      f"CONTEXT:\n{context}\n\nQUESTION: {req.question}"
    )
    return {"answer": openai_chat(prompt), "sources": list({r[1] for r in rows})}
