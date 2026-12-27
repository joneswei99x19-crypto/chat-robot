# chat-robot

A RAG practice project: a Q&A bot over the Model Rules of Employment (English version) published by Japan's Ministry of Health, Labour and Welfare (MHLW).

## Status

- [✅] Convert Word to Markdown
- [✅] Split into chunks
- [✅] Embeddings and retrieval
- [✅] Answer generation
- [✅] Evaluation

## Setup

Requires [uv](https://docs.astral.sh/uv/).

Download the English Word file from the
[MHLW page](https://www.mhlw.go.jp/stf/seisakunitsuite/bunya/koyou_roudou/roudoukijun/zigyonushi/model/index.html)
and save it as `rules.docx`, then run:

```bash
uv sync
uv run markitdown rules.docx -o rules.md
uv run python split.py
uv run python check.py
```

## Notes

The Article 23 leave tables are transcribed by hand in `split.py`.
If the source document changes, check those numbers.
