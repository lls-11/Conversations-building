"""确定性护栏：不靠 LLM 自觉，直接在代码里检查几类最容易暴露的破绽。

1. 口头禅/套话超量：同一个说法在自己的话轮里反复出现（「哦对了」「这个我听到了」）。
2. 引用对方没说过的话：咨询师用引号复述了来访者从未说出口的内容（全知破绽）。
3. 极短话轮写长了：规划要「嗯」，模型写了三行。
"""
from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache

# 两边各自最容易被模型用成"签名"的说法。只用于计数，不是禁用词表：用得少是正常的，用得多才拦。
CLIENT_TICS = ["哦对了", "对了", "哈哈", "说不上来", "有点那个", "反正就是", "怎么说呢", "我是不是", "跑题", "想太多", "想多了",
               "就那样", "矫情", "好的好的", "你别当真", "随口", "也没啥用", "也没什么用",
               "也不是", "倒也没有", "倒也不是", "倒说不上", "奇不奇怪", "会不会很奇怪", "也还好", "不好意思", "抱歉"]
COUNSELOR_TICS = ["嗯嗯", "我听到了", "我听见了", "是这样啊", "我明白", "先搁这儿", "没别的意思", "你刚才说", "听起来",
                  "不着急", "我在听", "这个我", "不用道歉", "没关系", "挺常见", "很常见", "很多人都", "有点别扭", "有点为难",
                  "我听到的是", "我注意到", "我想确认一下"]

_CLAUSE_SPLIT = re.compile(r"[，,。！!？?；;…\n～~、\s]+")
_QUOTE = re.compile(r"[「“\"『]([^」”\"』]{3,30})[」”\"』]")
_PUNCT_KEEP = re.compile(r"[\s「」“”\"『』]")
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


_SENT_END = re.compile(r"(?<=[，,。！!？?…\n])")


def clamp_minimal(text: str, target: int, *, slack: int = 4) -> str:
    """目标是极短（≤5 字）时，模型写长了就只留第一小句；第一小句本身也长，就原样返回交给上层决定。"""
    if target > 5 or len(text) <= target + slack:
        return text
    first = next((s.strip() for s in _SENT_END.split(text) if s.strip()), text)
    first = first.rstrip("，,")
    return first if len(first) <= target + slack else text


def _bigrams(s: str) -> set[str]:
    s = _norm(s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def overlap(a: str, b: str) -> float:
    """a 的字二元组有多少比例出现在 b 里。"""
    ga = _bigrams(a)
    return len(ga & _bigrams(b)) / len(ga) if ga else 0.0


def _longest_common(a: str, b: str) -> str:
    a, b = _norm(a), _norm(b)
    best = ""
    for i in range(len(a)):
        for j in range(i + len(best) + 1, len(a) + 1):
            if a[i:j] in b:
                best = a[i:j]
            else:
                break
    return best


def revision_problem(turns: list, idx: int, new: str) -> str | None:
    """修订是否破坏了上下文。返回问题描述；没问题返回 None。turns 里的 idx 从 1 开始。"""
    i = idx - 1
    old, me = turns[i].text, turns[i].speaker
    prev = turns[i - 1] if i > 0 else None
    nxt = turns[i + 1] if i + 1 < len(turns) else None
    for nb in (prev, nxt):
        if nb is not None and overlap(new, nb.text) >= 0.6 and overlap(old, nb.text) < 0.6:
            return f"改成了几乎照抄第 {nb.idx} 轮"
    if nxt is not None:
        common = _longest_common(new, nxt.text)
        if len(common) >= 6 and common not in _norm(old):
            return f"提前用了下一句才出现的「{common}」"
        if me == "client" and nxt.speaker == "counselor":
            prior = [t.text for t in turns[:i] if t.speaker == "client"]
            before = set(unsupported_quotes(nxt.text, prior + [old]))
            after = set(unsupported_quotes(nxt.text, prior + [new]))
            if after - before:
                return f"下一句引用的「{'」「'.join(after - before)}」被改没了"
    return None


def message_count(rng, target: int, speaker: str = "client") -> int:
    """文字聊天里这一轮发几条消息：多数是一条，话多时才连发。咨询师很少拆成多条。"""
    if target <= 15:
        return 1
    if speaker == "counselor":
        return 2 if target > 40 and rng.random() < 0.2 else 1
    r = rng.random()
    cap = 1 + target // 25
    n = 1 if r < 0.5 else 2 if r < 0.78 else 3 if r < 0.92 else 4
    return max(1, min(n, cap))


# ---------------------------------------------------------------- 候选打分（best-of-N）
# 每句话生成多个候选，按下面的扣分挑破绽最少的那个。挑选发生在下一句生成之前，所以不会像事后修订那样让后文接不上。
INSIGHT = re.compile(r"意识到|原来我|我发现我|我才明白|我明白了|才发现|可能是因为我?小时候|跟.{0,10}有关系?|所以我才|一直以来我|"
                     r"这就是为什么|模式|根源|内在|原生家庭|童年|创伤|安全感|被看见|边界感")
# 来访者点评咨询师的说话方式：偶尔一次很真实；v4 四个案例里都出现、202 里连着 7 轮，像作者借来访者之口"自证真实"
META_COMMENT = re.compile(
    r"这么问|一条一条|一条条|套路|模板|培训|念稿|背稿|背书|对每个(打进来|来)的|跟机器|像机器|你们都这么|又来了|"
    r"(光|就|只)嗯|嗯一声|你又是|你又问|你叹(口)?气|你这个(叹气|嗯)|给我总结|在分析我|把我归到|你这么一说我|"
    r"是不是(你们)?都这么|这话(你)?说了好几遍|你刚才那句[话]?是啥意思|"
    r"我(晓得|知道)你(在|是)(干|做|想|要)|你(怎么|咋)(一下|突然|又)?(就)?跳到|你还是不放心|你别紧张|你是不是想问|"
    r"你们(是不是)?都(要|会)问")
# 来访者一被反映就否认的固定句式（Claude 评审：几乎每次反映都被「也不是X / X倒也没有」顶回来）
DENIAL = re.compile(r"^(嗯+[，,…。]*)?(也不是|倒也(不是|没有|说不上)|.{1,6}倒(也)?(没有|说不上|不至于))")
# 咨询师把一串东西并排念回去（判别器：「分手、空、吃饭吃一半没胃口、晚上想吃甜食」、「三年级皮带、楼道，妈端饭……」）
_ENUM_ITEM = re.compile(r"[^，,。！？、；…\s]{1,8}(?=[、，,；])")
# 咨询师把对方的话说成是自己说的（v4：「好像刚才我说了句『你问嘛』」）
_SELF_QUOTE = re.compile(r"我(刚才|刚刚|前面|之前)?(说了?句?|讲了?句?|问了?句?)[「“\"『]([^」”\"』]{2,20})[」”\"』]")
COUNSELOR_SOUNDS = re.compile(r"\[(叹气|哭|抽泣|苦笑|冷笑)\]")


def enumeration_items(text: str) -> int:
    """一句话里并排列了几项短东西。用「、」连的直接算，用逗号隔开的短片段连着三个以上也算。"""
    if text.count("、") >= 2:
        return text.count("、") + 1
    runs, best = 0, 0
    for part in re.split(r"[，,；]", text):
        p = part.strip(" 嗯…")
        if 1 <= len(p) <= 7:
            runs += 1
            best = max(best, runs)
        else:
            runs = 0
    return best


def misattributed_quote(text: str, own_prev: list[str], other_prev: list[str]) -> str | None:
    for m in _SELF_QUOTE.finditer(text):
        q = _norm(m.group(3))
        if q and q not in _norm("".join(own_prev)) and q in _norm("".join(other_prev)):
            return m.group(3)
    return None


def repeated_phrases(texts: list[str], *, n: int = 6, min_turns: int = 2, limit: int = 4) -> list[str]:
    """在自己好几轮里原样出现过的 n 字短语（「不晓得从哪儿起头」说了四遍）。去掉互相重叠的，只留代表。"""
    seen: Counter = Counter()
    for t in texts:
        s = _norm(t)
        seen.update({s[i:i + n] for i in range(len(s) - n + 1)})
    out: list[str] = []
    for g, c in sorted(seen.items(), key=lambda x: (-x[1], x[0])):   # 排序确定，不受哈希顺序影响
        if c < min_turns or len(out) >= limit:
            break
        if any(len(set(g) & set(o)) >= n - 2 for o in out):
            continue
        out.append(g)
    return out
POSITIVE_REFRAME = re.compile(r"说出来就好|说出来(本身)?就(是|很|已经)|不算没用|很勇敢|你已经很(棒|不容易|努力)|你做得很好|"
                              r"给自己一点时间|一步一步来|慢慢会好|会好起来|你并不孤单|谢谢你(愿意)?(说|分享|告诉)")
NORMALIZE = re.compile(r"挺正常|很正常|不奇怪|没关系|不矫情|不丢人|可以理解|很多人都|挺多人|好多人|大家都|谁都会|不算(啥|什么)|不傻|不怪你")


@lru_cache(maxsize=1)
def _tell_patterns() -> dict[str, list[re.Pattern]]:
    from ..critique.stats import load_tells
    out: dict[str, list[re.Pattern]] = {"client": [], "counselor": []}
    for t in load_tells():
        for p in t.get("patterns") or []:
            spk = t.get("speaker", "both")
            for side in ("client", "counselor"):
                if spk in ("both", side):
                    out[side].append(re.compile(p))
    return out


def n_questions(text: str) -> int:
    return text.count("？") + text.count("?")


def ends_with_question(text: str) -> bool:
    t = text.strip()
    return t.endswith(("？", "?")) or bool(re.search(r"[吗呢]$", t))


def penalty(text: str, *, speaker: str, target: int, own_prev: list[str], other_prev: list[str],
            avoid: list[str], no_question: bool = False) -> tuple[float, list[str]]:
    """一句候选话的扣分（越低越好）和原因。全部是确定性检查。"""
    why: list[str] = []
    score = 0.0
    n = len(_norm(text)) or 1
    dev = abs(math.log((n + 1) / (max(target, 1) + 1)))
    score += dev
    if target <= 5 and n > 12:
        score += 3
        why.append("该极短却写长了")
    for w in avoid:
        if w in text:
            score += 2
            why.append(f"用了已超量的「{w}」")
    if len(_norm(text)) > 6 and any(overlap(text, p) >= 0.7 for p in own_prev if len(p) > 6):
        score += 3
        why.append("和自己前面的话几乎一样")
    # 原样重复自己说过的 7 字以上片段（「不收费、不记名」三轮同文复读）。只看整段文字，不受顿号切分影响
    s = _norm(text)
    prev = _norm("".join(own_prev))
    rep, i = [], 0
    while i + 7 <= len(s):
        if s[i:i + 7] in prev:
            j = i + 7
            while j < len(s) and s[i:j + 1] in prev:
                j += 1
            rep.append(s[i:j])
            i = j
        else:
            i += 1
    if rep:
        score += 2 * min(len(rep), 3)
        why.append(f"原样重复了自己说过的「{rep[0]}」")
    hits = sum(1 for p in _tell_patterns()[speaker] if p.search(text))
    if hits:
        score += 3 * hits
        why.append(f"命中 AI 腔正则 {hits} 处")
    if speaker == "client":
        if INSIGHT.search(text):
            score += 4
            why.append("来访者在做心理学式的自我分析")
        k = sum(1 for p in own_prev if DENIAL.search(p))
        if DENIAL.search(text) and k >= 2:
            score += 1.5 * (k - 1)
            why.append(f"又一次「也不是……」式否认（已 {k} 次）")
        if META_COMMENT.search(text):
            k = sum(1 for p in own_prev if META_COMMENT.search(p))
            score += 0.5 if k == 0 else 4
            why.append("点评咨询师的说话方式" + ("（又一次）" if k else ""))
    else:
        bad = unsupported_quotes(text, other_prev)
        if bad:
            score += 6 * len(bad)
            why.append(f"引用了对方没说过的「{'」「'.join(bad)}」")
        last_other = other_prev[-1] if other_prev else ""
        if len(_norm(text)) > 10 and overlap(text, last_other) >= 0.75:
            score += 3
            why.append("整句照搬对方刚说的话")
        elif len(_longest_common(text, last_other)) >= 12:   # Claude 评审：咨询师把对方上一条几乎原样打一遍
            score += 3
            why.append("大段照搬对方刚说的话")
        k = enumeration_items(text)
        if k >= 3:
            score += 1.5 * (k - 2)
            why.append(f"并排罗列了 {k} 项")
        mis = misattributed_quote(text, own_prev, other_prev)
        if mis:
            score += 6
            why.append(f"把对方说的「{mis}」安成了自己说的")
        if COUNSELOR_SOUNDS.search(text):
            score += 3
            why.append("咨询师叹气/哭")
        if NORMALIZE.search(text) and any(NORMALIZE.search(p) for p in own_prev):
            score += 2
            why.append("又一次「很多人都会这样」")
        if POSITIVE_REFRAME.search(text):
            score += 3
            why.append("正面赋义/鸡汤")
        q = n_questions(text)
        if q >= 2:
            score += 2
            why.append("一轮问了两个以上问题")
        if no_question and q:
            score += 3
            why.append("这一轮不该提问")
        if q and NORMALIZE.search(text) and n > 20:
            score += 2
            why.append("「正常化 + 提问」套路")
    return round(score, 2), why


def choose(cands: list[str], scorer) -> tuple[str, list[dict]]:
    """从候选里挑扣分最低的；返回所选文本与每个候选的打分记录。"""
    scored = []
    for c in cands:
        s, why = scorer(c)
        scored.append({"text": c, "score": s, "why": why})
    best = min(range(len(scored)), key=lambda i: scored[i]["score"])
    return cands[best], scored
