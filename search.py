import json, sys
import numpy as np
from sentence_transformers import SentenceTransformer

question = sys.argv[1]
print("问题:", question, flush=True)

rows = [json.loads(l) for l in open("chunks.jsonl", encoding="utf-8")]
vectors = np.load("vectors.npy")
assert len(rows) == len(vectors), "请重新运行 embed.py"

model = SentenceTransformer("BAAI/bge-m3")
scores = vectors @ model.encode(question, normalize_embeddings=True)

for rank, i in enumerate(np.argsort(-scores)[:5], 1):
    print(f"\n#{rank} score={scores[i]:.3f} [{rows[i]['type']}]")
    print(rows[i]["content"][:300])
