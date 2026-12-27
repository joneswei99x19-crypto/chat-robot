# RAG 核心逻辑：检索 + 生成（页面和命令行都可以调用）
import json, os
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

SYSTEM = """You answer questions about the company's Rules of Employment.
- Use only the provided sources. If they do not contain the answer, say you don't know.
- [rule] is the rule itself; [commentary] only explains it. If they differ, point it out and follow the rule.
- Cite the Article number for each claim.
- If the answer depends on facts the user did not give (weekly hours, length of service, etc.), state the conditions or ask.
- Reply in the language of the question."""


class Rag:
    def __init__(self):
        load_dotenv()
        key = os.getenv("DEEPSEEK_API_KEY")
        if not key:
            raise RuntimeError("没有找到 DEEPSEEK_API_KEY，请检查 .env 文件")
        self.client = OpenAI(api_key=key, base_url="https://api.deepseek.com")
        with open("chunks.jsonl", encoding="utf-8") as f:
            self.rows = [json.loads(l) for l in f]
        self.vectors = np.load("vectors.npy")
        assert len(self.rows) == len(self.vectors), "请重新运行 embed.py"
        self.model = SentenceTransformer("BAAI/bge-m3")

    def rewrite(self, question):
        """把口语或其他语言的问题改写成正式的英文检索语句。"""
        resp = self.client.chat.completions.create(
            model="deepseek-flash",
            messages=[
                {
                    "role": "system",
                    "content": "Rewrite the question as a formal English search query for a "
                    "company's Rules of Employment. Keep all facts. Output only the query.",
                },
                {"role": "user", "content": question},
            ],
        )
        return resp.choices[0].message.content.strip()

    def retrieve(self, question, k=5, use_rewrite=False):
        """检索前 k 个 chunk。页面和评估都走这里。"""
        query = question
        if use_rewrite:
            query = question + "\n" + self.rewrite(question)  # 保留原问题，防止改写跑偏
        scores = self.vectors @ self.model.encode(query, normalize_embeddings=True)
        return [self.rows[i] for i in np.argsort(-scores)[:k]]

    def ask(self, question, history=()):
        # 追问（如“每周 20 小时”）要带上前一个问题一起检索
        previous = [m["content"] for m in history if m["role"] == "user"][-1:]
        top = self.retrieve("\n".join(previous + [question]))
        sources = "\n\n".join(
            f'<source type="{r["type"]}">\n{r["content"]}\n</source>' for r in top
        )
        past = [{"role": m["role"], "content": m["content"]} for m in history[-6:]]
        resp = self.client.chat.completions.create(
            model="deepseek-flash",
            messages=[
                {"role": "system", "content": SYSTEM},
                *past,
                {"role": "user", "content": f"{sources}\n\nQuestion: {question}"},
            ],
        )
        return resp.choices[0].message.content, top
