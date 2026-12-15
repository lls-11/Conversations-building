"""模态渲染：把话轮序列渲染成与参照语料"同一转写规范"的文本。

转写规范本身就是破绽来源：如果真实稿是"精转写"（保留嗯啊、标注沉默时长），合成稿就必须一模一样。
请按你们真实转录稿的规范修改这里（标记格式、说话人标签、时间戳格式）。
"""
from __future__ import annotations

import random
import re

from .schema import Turn

# 拼音输入法常见错字（只用于文字聊天、来访者一侧、低概率）
_TYPOS = [("在", "再"), ("再", "在"), ("的", "得"), ("得", "的"), ("做", "作"), ("已经", "以经"), ("哪", "那"),
          ("吗", "嘛"), ("吧", "把"), ("像", "向"), ("账", "帐"), ("其实", "其是"), ("什么", "神马")]


def apply_typos(text: str, rate: float, rng: random.Random) -> str:
    if rate <= 0:
        return text
    out = text
    for a, b in _TYPOS:
        if a in out and rng.random() < rate * 3:
            i = out.find(a)
            out = out[:i] + b + out[i + len(a):]
    return out


def _fmt_clock(base_min: int, sec: float) -> str:
    m = base_min + int(sec // 60)
    return f"{(m // 60) % 24:02d}:{m % 60:02d}"


def render_transcript(turns: list[Turn], labels: dict[str, str], modality: str, *, numbered: bool = True,
                      ended_by: str = "", clock_start_min: int | None = None) -> str:
    lines = []
    if modality == "text":
        base = clock_start_min if clock_start_min is not None else 22 * 60 + 13
        for t in turns:
            msgs = [m.strip() for m in t.text.splitlines() if m.strip()] or ["……"]
            stamps = t.meta.get("msg_t") or []
            for j, m in enumerate(msgs):
                prefix = f"[{t.idx}] " if numbered and j == 0 else ("     " if numbered else "")
                sec = stamps[j] if j < len(stamps) else t.t_start + j * 8
                lines.append(f"{prefix}{_fmt_clock(base, sec)} {labels[t.speaker]}：{m}")
        if ended_by in ("client_hangup", "client_left"):
            lines.append(f"（{labels['client']}已离开会话）")
        return "\n".join(lines)

    for t in turns:
        text = t.text.replace("\n", " ")
        sec = t.meta.get("silence_sec")
        if sec:
            if "[沉默]" in text:
                text = text.replace("[沉默]", f"[沉默 {sec}秒]", 1)
            elif re.fullmatch(r"[.。…\s]*", text):
                text = f"[沉默 {sec}秒]"
        prefix = f"[{t.idx}] " if numbered else ""
        lines.append(f"{prefix}{labels[t.speaker]}：{text}")
    if ended_by in ("client_hangup", "client_left") and modality == "phone":
        lines.append(f"[{labels['client']}挂断]")
    return "\n".join(lines)
