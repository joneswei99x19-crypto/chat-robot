# 检索评估：正确的条文有没有进前 K 名
# 用法: uv run python eval.py
import json, re
import numpy as np
from sentence_transformers import SentenceTransformer

K = 5


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def rule_number(chunk):
    """如果是条文，返回条号；否则返回 None。只看第一行。"""
    if chunk["type"] != "rule":
        return None
    first_line = chunk["content"].split("\n")[0]
    m = re.search(r"> Article (\d+)\b", first_line)
    return int(m.group(1)) if m else None


def find_rank(top_chunks, article):
    """正确条文排第几？没找到返回 None。"""
    for rank, chunk in enumerate(top_chunks, 1):
        if rule_number(chunk) == article:
            return rank
    return None


def main():
    # 1. 读数据
    chunks = load_jsonl("chunks.jsonl")
    vectors = np.load("vectors.npy")
    assert len(chunks) == len(vectors), "请重新运行 embed.py"
    questions = load_jsonl("questions.jsonl")
    model = SentenceTransformer("BAAI/bge-m3")

    # 2. 一题一题检索
    hits = 0
    for item in questions:
        q_vector = model.encode(item["q"], normalize_embeddings=True)
        scores = vectors @ q_vector
        top = [chunks[i] for i in np.argsort(-scores)[:K]]
        rank = find_rank(top, item["article"])
        if rank:
            hits += 1
            print(f"✓ 第{rank}名  {item['q']}")
        else:
            print(f"✗ 未命中  {item['q']}（应为 Article {item['article']}）")

    # 3. 汇总
    print(f"\n前 {K} 命中率: {hits}/{len(questions)} = {hits / len(questions):.0%}")


if __name__ == "__main__":
    main()
