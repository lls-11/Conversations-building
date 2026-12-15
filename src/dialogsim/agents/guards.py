"""确定性护栏：不靠 LLM 自觉，直接在代码里检查几类最容易暴露的破绽。

1. 口头禅/套话超量：同一个说法在自己的话轮里反复出现（「哦对了」「这个我听到了」）。
2. 引用对方没说过的话：咨询师用引号复述了来访者从未说出口的内容（全知破绽）。
3. 极短话轮写长了：规划要「嗯」，模型写了三行。
"""
from __future__ import annotations

import re
from collections import Counter

# 两边各自最容易被模型用成"签名"的说法。只用于计数，不是禁用词表：用得少是正常的，用得多才拦。
CLIENT_TICS = ["哦对了", "对了", "哈哈", "说不上来", "有点那个", "反正就是", "怎么说呢", "我是不是", "跑题", "想太多", "想多了",
               "就那样", "矫情", "好的好的", "你别当真", "随口", "也没啥用", "也没什么用"]
COUNSELOR_TICS = ["嗯嗯", "我听到了", "我听见了", "是这样啊", "我明白", "先搁这儿", "没别的意思", "你刚才说", "听起来",
                  "不着急", "我在听", "这个我", "不用道歉", "没关系"]

_CLAUSE_SPLIT = re.compile(r"[，,。！!？?；;…\n～~、\s]+")
_QUOTE = re.compile(r"[「“\"『]([^」”\"』]{3,30})[」”\"』]")
_PUNCT = re.compile(r"[\s，,。！!？?；;：:…、～~「」“”\"『』（）()\[\]【】·—-]+")


def _norm(s: str) -> str:
    return _PUNCT.sub("", s)


def overused(texts: list[str], lexicon: list[str], *, min_count: int = 3, ratio: float = 0.25, limit: int = 6) -> list[str]:
    """返回在自己的话轮里用得太多的说法：词表里的 + 整句原样重复的短句。"""
    n = len(texts)
    if n < 3:
        return []
    out: list[str] = []
    for w in lexicon:
        c = sum(1 for t in texts if w in t)
        if c >= min_count and c / n >= ratio:
            out.append(w)
    clauses = Counter()
    for t in texts:
        for cl in set(c for c in _CLAUSE_SPLIT.split(t) if 3 <= len(c) <= 10):
            clauses[cl] += 1
    for cl, c in clauses.most_common():
        if c < min_count:
            break
        if not any(cl in w or w in cl for w in out):
            out.append(cl)
    # 短的被长的包含时保留短的（"对了" 和 "哦对了" 只留一个更通用的）
    out = [w for w in out if not any(o != w and o in w for o in out)]
    return out[:limit]


def unsupported_quotes(text: str, other_texts: list[str], *, coverage: float = 0.7) -> list[str]:
    """找出用引号括起来、但对方从没说过的内容。按字二元组覆盖率模糊匹配，允许改几个字。"""
    pool = _norm("".join(other_texts))
    grams = {pool[i:i + 2] for i in range(len(pool) - 1)}
    bad = []
    for q in _QUOTE.findall(text):
        nq = _norm(q)
        if len(nq) < 3 or nq in pool:
            continue
        qg = [nq[i:i + 2] for i in range(len(nq) - 1)]
        if not qg or sum(g in grams for g in qg) / len(qg) < coverage:
            bad.append(q)
    return bad


_SENT_END = re.compile(r"(?<=[。！!？?…\n])")


def clamp_minimal(text: str, target: int, *, slack: int = 12) -> str:
    """目标是极短（≤5 字）时，模型写长了就只留第一小句；第一小句本身也长，就原样返回交给上层决定。"""
    if target > 5 or len(text) <= target + slack:
        return text
    first = next((s.strip() for s in _SENT_END.split(text) if s.strip()), text)
    return first if len(first) <= target + slack else text


def message_count(rng, target: int) -> int:
    """文字聊天里这一轮发几条消息：多数是一条，话多时才连发。"""
    if target <= 15:
        return 1
    r = rng.random()
    cap = 1 + target // 25
    n = 1 if r < 0.5 else 2 if r < 0.78 else 3 if r < 0.92 else 4
    return max(1, min(n, cap))
