import re, json
from collections import Counter

rows = [json.loads(l) for l in open("chunks.jsonl", encoding="utf-8")]
print("总数:", len(rows))
print("类型:", Counter(r["type"] for r in rows))

# 找出哪些编号的条文缺失
nums = set()
for r in rows:
    if r["type"] == "rule":
        m = re.search(r"> Article (\d+) ", r["content"].split("\n")[0])
        if m:
            nums.add(int(m.group(1)))
if nums:
    print("最大条号:", max(nums))
    print("缺少的条号:", sorted(set(range(1, max(nums) + 1)) - nums))

# 查看年假相关的两条
for r in rows:
    head = r["content"].split("\n")[0]
    if r["type"] == "rule" and re.search(r"Article (23|24) ", head):
        print("\n-----\n" + r["content"])
