"""Slim search API for the portfolio demo: keyword search next to hybrid search, on TREC-COVID.

Same method and the same package as search-api/, cut down to fit a 512 MB free server:
- keyword search: hybrid-retrieval's own BM25 and inverted index, unchanged;
- query embeddings: the same model (BAAI/bge-small-en-v1.5) run with ONNX Runtime instead of PyTorch;
- document embeddings: the ones hybrid-retrieval computed, stored as 8-bit numbers, with a
  64-number version used to shortlist documents before exact scoring;
- only titles and links are kept in memory, not the full text of every paper;
- term counts in the index are stored as one byte each.
"""

from __future__ import annotations

import mmap
import os
import re
import time
import unicodedata
from collections import defaultdict, deque
from pathlib import Path
from urllib.parse import quote_plus

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from hybrid_retrieval.data import Dataset
from hybrid_retrieval.experiment import FUSION_VARIANT
from hybrid_retrieval.lexical import BM25, InvertedIndex
from hybrid_retrieval.search import Searcher
from hybrid_retrieval.text import VARIANTS
from tokenizers import Tokenizer

DATA_DIR = Path(os.environ.get("DATA_DIR", Path(__file__).parent / "data"))
ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
PER_MINUTE = 30
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge's query instruction


class OnnxDense:
    """Dense retrieval: cosine similarity between the query and every document embedding."""

    def __init__(
        self,
        model_dir: Path,
        embeddings: np.ndarray,
        coarse: np.ndarray,
        projection: np.ndarray,
        shortlist: int = 5_000,
    ):
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.enable_cpu_mem_arena = False  # keep memory flat between requests
        self.session = ort.InferenceSession(
            str(model_dir / "onnx" / "model_quantized.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.inputs = {i.name for i in self.session.get_inputs()}
        self.embeddings, self.coarse, self.projection = embeddings, coarse, projection
        self.shortlist = shortlist

    def encode(self, query: str) -> np.ndarray:
        enc = self.tokenizer.encode(QUERY_PREFIX + query)  # queries are capped at 200 characters, far below the model's 512 tokens
        feed = {
            "input_ids": np.array([enc.ids], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
            "token_type_ids": np.array([enc.type_ids], dtype=np.int64),
        }
        hidden = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
        cls = hidden[0, 0].astype(np.float32)  # bge pools the [CLS] token
        return cls / np.linalg.norm(cls)

    def scores(self, query: str) -> np.ndarray:
        """Two steps, because the free server has very little CPU: a cheap pass over all
        documents with 64-number versions of the embeddings picks a shortlist, then the
        shortlist is scored with the full embeddings. Documents outside it score -inf."""
        q = self.encode(query)
        rough = self.coarse @ (q @ self.projection)
        short = np.argpartition(-rough, self.shortlist)[: self.shortlist]
        out = np.full(len(self.embeddings), -np.inf, dtype=np.float64)
        out[short] = self.embeddings[short].astype(np.float32) @ q
        return out


class Lines:
    """A read-only list of strings kept as one block of bytes (one line per item).
    171,000 separate Python strings would cost several times more memory."""

    def __init__(self, path: Path):
        # Memory-mapped: only the few titles a search returns are ever read into memory.
        with path.open("rb") as f:
            self.blob = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        ends = np.flatnonzero(np.frombuffer(self.blob, dtype=np.uint8) == 10).astype(np.uint32)
        self.starts = np.concatenate(([0], ends[:-1] + 1)).astype(np.uint32)
        self.ends = ends

    def __len__(self) -> int:
        return len(self.ends)

    def __getitem__(self, i: int) -> str:
        return self.blob[self.starts[i] : self.ends[i]].decode("utf-8")

    def __iter__(self):
        return (self[i] for i in range(len(self)))


class Empty:
    """Stands in for the papers' full text, which this server does not keep."""

    def __getitem__(self, i: int) -> str:
        return ""


class RowIds:
    """Document ids for the search code: simply the row number as text. The real
    ids are not shown anywhere, and a dictionary of 171,000 of them costs 20 MB."""

    def __init__(self, n: int):
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> str:
        return str(int(i))


class RowOf:
    def __getitem__(self, doc_id: str) -> int:
        return int(doc_id)

    def __contains__(self, doc_id: str) -> bool:
        return doc_id.isdigit()


class SlimDataset(Dataset):
    def __post_init__(self) -> None:
        self.position = RowOf()


URLS = Lines(DATA_DIR / "urls.txt")
TITLES = Lines(DATA_DIR / "titles.txt")
ds = SlimDataset("trec-covid", RowIds(len(TITLES)), TITLES, Empty(), {}, {})
analyzer = VARIANTS[FUSION_VARIANT]
bm25 = BM25(InvertedIndex.load(DATA_DIR / "index" / FUSION_VARIANT), analyzer)
dense = OnnxDense(
    DATA_DIR / "model",
    np.load(DATA_DIR / "embeddings.int8.npy"),
    np.load(DATA_DIR / "embeddings.pca64.npy"),
    np.load(DATA_DIR / "projection.npy"),
)
keyword_search = Searcher(ds, bm25)
hybrid_search = Searcher(ds, bm25, dense)

app = FastAPI(title="Hybrid search demo", docs_url=None, redoc_url=None)
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET"])

_hits: dict[str, deque[float]] = defaultdict(deque)


def _rate_limit(ip: str) -> None:
    now = time.monotonic()
    recent = _hits[ip]
    while recent and now - recent[0] > 60:
        recent.popleft()
    if len(recent) >= PER_MINUTE:
        raise HTTPException(429, "Too many searches. Try again in a minute.")
    recent.append(now)
    if len(_hits) > 5000:  # do not let the table of visitors grow without bound
        _hits.clear()


def title_key(title: str) -> str:
    """Titles that differ only in case, punctuation or dash style count as the same paper."""
    return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKC", title).lower())


def _top(searcher: Searcher, query: str, k: int) -> list[dict[str, str]]:
    """Top k hits. The corpus holds the same paper more than once (preprint and
    published version), so repeated titles are shown only once."""
    seen: set[str] = set()
    out: list[dict[str, str]] = []
    for h in searcher.search(query, k * 4):
        key = title_key(h.title)
        if not key or key in seen:
            continue
        seen.add(key)
        url = URLS[ds.position[h.doc_id]] or "https://scholar.google.com/scholar?q=" + quote_plus(h.title)
        out.append({"t": h.title, "u": url})
        if len(out) == k:
            break
    return out


@app.get("/")
def health() -> dict[str, object]:
    return {"ok": True, "dataset": ds.name, "documents": len(ds)}


@app.get("/search")
async def search(
    request: Request,
    q: str = Query(min_length=3, max_length=200),
    k: int = Query(3, ge=1, le=5),
) -> dict[str, object]:
    # async on purpose: searches run one at a time on a single thread, which keeps memory flat.
    forwarded = request.headers.get("x-forwarded-for", "")
    _rate_limit(forwarded.split(",")[0].strip() or (request.client.host if request.client else "?"))
    return {"q": q, "keyword": _top(keyword_search, q, k), "hybrid": _top(hybrid_search, q, k)}
