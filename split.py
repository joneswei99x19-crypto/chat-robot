# pip install langchain-text-splitters tiktoken
import re, json
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

text = open("rules.md", encoding="utf-8").read()

# ---- 1. Article 23 的天数表：改写成能单独看懂的句子（手工校对）----
keys = [
    "6 months",
    "1.5 years",
    "2.5 years",
    "3.5 years",
    "4.5 years",
    "5.5 years",
    "6.5+ years",
]


def row(label, days):
    return f"{label}: " + ", ".join(
        f"after {k} of service = {d} days" for k, d in zip(keys, days)
    )


table1 = (
    "\n" + row("Annual leave, regular workers", [10, 11, 12, 14, 16, 18, 20]) + "\n"
)

head = "Annual leave, under 30 hours/week and "
table2 = (
    "\n"
    + "\n".join(
        [
            row(head + "4 days/week (169-216 days/year)", [7, 8, 9, 10, 12, 13, 15]),
            row(head + "3 days/week (121-168 days/year)", [5, 6, 6, 8, 9, 10, 11]),
            row(head + "2 days/week (73-120 days/year)", [3, 4, 4, 5, 6, 6, 7]),
            row(head + "1 day/week (48-72 days/year)", [1, 2, 2, 2, 3, 3, 3]),
        ]
    )
    + "\n"
)


# ---- 2. 把方框里的条文拆成标题 + 正文 ----
def unbox(m):
    title, number, body = m.groups()
    body = re.sub(r"</?u>", "", body)
    if number == "23":
        tables = iter([table1, table2])
        body = re.sub(r"\|[ \t]+\|.*?\|(?=\s+[23]\. )", lambda _: next(tables), body)
        body = re.sub(r"[ \t]+(?=\d\. [A-Z])", "\n", body)
    body = re.sub(r"\s+(?=\(\d+\)|\([a-z]\))", "\n", body)
    return f"### Article {number} {title} [rule]\n{body}"


# 外层表头允许任意多列；标题的括号和加粗都可有可无
pattern = (
    r"^\|(?:[ \t]*\|)+\n\|(?:[ \t]*---[ \t]*\|)+\n"
    r"\|[ \t]*(?:\*\*)?\(?((?:(?!\*\*|\|).)+?)\)?(?:\*\*)?"
    r"[ \t]*\*\*Article\s*(\d+)\*\*[ \t]*(.*?)[ \t]*\|[ \t]*$"
)
# 先用严格规则（标题带加粗括号），剩下的再用上面的宽松规则
strict = (
    r"^\|(?:[ \t]*\|)+\n\|(?:[ \t]*---[ \t]*\|)+\n"
    r"\|[ \t]*\*\*\((.+?)\)\*\*\s*\*\*Article\s*(\d+)\*\*[ \t]*(.*?)[ \t]*\|[ \t]*$"
)
text, n1 = re.subn(strict, unbox, text, flags=re.M)
text, n2 = re.subn(pattern, unbox, text, flags=re.M)
count = n1 + n2
print("拆开的方框:", count)

# ---- 3. 按标题切 ----
sections = MarkdownHeaderTextSplitter(
    [("#", "h1"), ("##", "h2"), ("###", "h3")]
).split_text(text)

splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=500, chunk_overlap=75, separators=["\n\n", "\n", ". ", " ", ""]
)
# 条文尽量保持完整，用更大的上限
rule_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=1500, chunk_overlap=100, separators=["\n\n", "\n", ". ", " ", ""]
)

# ---- 4. 解说按编号切，超长的再细切，保存 ----
total = 0
with open("chunks.jsonl", "w", encoding="utf-8") as f:
    for s in sections:
        path = " > ".join(s.metadata.values())
        kind = (
            "commentary"
            if "[Article" in path
            else "rule"
            if "[rule]" in path
            else "other"
        )
        parts = [s.page_content]
        if kind == "commentary":
            parts = re.split(r"\n(?=\s*\d+\.\s)", s.page_content)
        for part in parts:
            sp = rule_splitter if kind == "rule" else splitter
            for piece in sp.split_text(part):
                row_data = {"type": kind, "content": f"{path}\n{piece}"}
                f.write(json.dumps(row_data, ensure_ascii=False) + "\n")
                total += 1
print("chunk 总数:", total)
