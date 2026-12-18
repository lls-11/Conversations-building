from __future__ import annotations

import math
import random
import re

from ..schema import Turn

LENGTH_BOUNDS = {"极短": (1, 5), "短": (6, 25), "中": (26, 80), "长": (81, 200), "很长": (200, 420)}
MODALITY_NAME = {"phone": "电话", "text": "文字聊天", "face_to_face": "面对面会谈", "video": "视频会谈"}


def format_turns(turns: list[Turn], labels: dict[str, str], last_n: int | None = None) -> str:
    sel = turns[-last_n:] if last_n else turns
    if not sel:
        return "（还没有人说话）"
    return "\n".join(f"[{t.idx}] {labels[t.speaker]}：{t.text}" for t in sel)


def sample_length(rng: random.Random, category: str, median: float, sigma: float, verbosity: float = 1.0,
                  p_override: float = 0.3) -> int:
    """话轮目标字数。

    以参照分布（对数正态）为主，规划器给的长度类别为辅；p_override 的概率完全忽略类别，
    直接从参照分布采样——保证整体长度分布是长尾的，而不是 LLM 偏好的"中等长度"。
    """
    draw = max(1, round(math.exp(math.log(max(1.0, median * verbosity)) + rng.gauss(0, sigma))))
    if category == "极短":
        return rng.randint(1, 5)
    if category not in LENGTH_BOUNDS:
        return int(min(draw, 500))
    if rng.random() < p_override:
        # 不看类别、直接取参照分布，保住长尾；但不偏离规划太远（子 agent 试跑：规划「短」，说话要 116 字，只能硬凑）
        lo, hi = LENGTH_BOUNDS[category]
        return int(min(max(draw, max(1, lo // 2)), hi * 2, 500))
    lo, hi = LENGTH_BOUNDS[category]
    return int(min(max(draw, lo), int(hi * 1.3)))


def length_hint(n: int) -> str:
    if n <= 5:
        return "极短：几个字，或者只是一个语气词/省略号"
    if n <= 15:
        return f"很短：大约 {n} 个字以内"
    return f"大约 {n} 个字（上下浮动三成都可以，不要凑字数）"


def modality_rules(modality: str, side: str, idiolect: dict | None = None, n_msgs: int | None = None) -> str:
    if modality == "text":
        punct = (idiolect or {}).get("punctuation_text", "") if side == "client" else ""
        split = ("这一轮只发一条消息，一行。" if n_msgs == 1 else
                 f"这一轮连发 {n_msgs} 条消息，每条一行。" if n_msgs else "可以把这一轮拆成几条消息，每条一行。")
        return ("这是文字聊天。" + split
                + (f"标点和表情按你的习惯：{punct}。" if punct else "")
                + "不要用转写标记。")
    return ("这是录音的逐字转写稿。语气词照实写（嗯、啊、呃、就是）。可以用这些转写标记：[沉默] [哭] [抽泣] [叹气] [笑]，"
            "用'……'表示停顿或说不下去。[沉默] 只能放在这一轮最开头（表示过了好一会儿才开口），或者整轮就是 [沉默]。"
            "不要写其他动作描写。")


_STRIP_PREFIX = re.compile(r"^\s*(来电者|接线员|来访者|咨询师|我)\s*[：:]\s*")


def clean_utterance(text: str) -> str:
    t = text.strip()
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()
    t = _STRIP_PREFIX.sub("", t)
    if len(t) >= 2 and t[0] in "“\"「『" and t[-1] in "”\"」』":
        t = t[1:-1].strip()
    t = re.sub(r"（[^）]{0,20}(说|地|着)）", "", t)  # 去掉括号动作描写，如（低声说）
    t = _STAGE_DIR.sub("", t)                           # （自嘲）（叹气）（停顿）之类
    # 提示词为了 JSON 安全要求用「」，这个习惯会漏进台词；大陆的聊天和转写稿里几乎都用“”（Claude 评审：两人都用「」像同一个作者）
    t = t.replace("「", "“").replace("」", "”").replace("『", "‘").replace("』", "’")
    return t.strip() or "……"


_STAGE_DIR = re.compile(r"[（(]\s*(自嘲|叹气|叹了口气|停顿|沉默|顿了顿|哽咽|抽泣|小声|低声|犹豫|无奈|尴尬|撇嘴|摇头|点头|耸肩|"
                        r"沉默片刻|停了一下|吸鼻子|清嗓子)\s*[）)]")
_STAGE_LAUGH = re.compile(r"[（(]\s*(笑|苦笑|大笑|笑了|笑笑)\s*[）)]")
_CHAT_LAUGH = ["哈哈", "哈哈哈", "hhh", "哈哈", ""]


def chat_style(text: str, rng: random.Random) -> str:
    """文字聊天：剧本式的「（笑）」换成聊天里真会打的字（或干脆不打）。"""
    return _STAGE_LAUGH.sub(lambda _: rng.choice(_CHAT_LAUGH), text)
