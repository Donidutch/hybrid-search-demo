# Hybrid search demo: search API

The live search behind the demo on my portfolio: keyword search (BM25) next to hybrid search
(BM25 + embeddings, fused) over the 171,332 papers of TREC-COVID.

The search method and code come from [hybrid-retrieval](https://github.com/Donidutch/hybrid-retrieval).
This server is that package cut down to fit a free 512 MB host (about 380 MB under load):

- keyword search and fusion: the package's own code, unchanged;
- query embeddings: the same model, `BAAI/bge-small-en-v1.5`, run with ONNX Runtime instead of PyTorch;
- document embeddings: computed by the package, stored as 8-bit numbers;
- only titles and links are kept, not each paper's full text.

`GET /search?q=what are the best masks` returns the top results from both searches.

## Run

```bash
pip install -r requirements.txt
uvicorn app:app --port 7860
```
