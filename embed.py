# 把 chunks.jsonl 转成向量，保存为 vectors.npy（chunk 变了就重新运行）
import json
import numpy as np
from sentence_transformers import SentenceTransformer

rows = [json.loads(l) for l in open("chunks.jsonl", encoding="utf-8")]

model = SentenceTransformer("BAAI/bge-m3")
vectors = model.encode(
    [r["content"] for r in rows],
    batch_size=8,
    normalize_embeddings=True,  # 归一化后，点积 = cosine
    show_progress_bar=True,
)
np.save("vectors.npy", vectors)
print("完成:", vectors.shape)
