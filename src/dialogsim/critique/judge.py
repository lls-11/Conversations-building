"""LLM 评审：判别器（盲审，只看转写稿）+ 临床一致性审核（看人设）+ 逐句修订。"""
from __future__ import annotations

import json

import yaml

from ..llm import LLMPool
from ..prompts import render
from ..schema import CounselorProfile, Persona, Turn
from .stats import load_tells


def _tells_text() -> str:
    return "\n".join(f"{t['id']}（{t['level']}）{t['name']}：{t['desc']}" for t in load_tells())


def _norm_flags(flags, n_turns: int) -> list[dict]:
    out = []
    for f in flags or []:
        if not isinstance(f, dict):
            continue
        ids = []
        for i in f.get("turn_ids") or []:
            try:
                i = int(i)
            except (TypeError, ValueError):
                continue
            if 1 <= i <= n_turns:
                ids.append(i)
        scope = f.get("scope") if f.get("scope") in ("local", "trajectory") else "local"
        out.append({"turn_ids": sorted(set(ids)), "tell_id": str(f.get("tell_id", "NEW")), "level": str(f.get("level", "")),
                    "scope": scope, "evidence": str(f.get("evidence", "")), "fix_hint": str(f.get("fix_hint", "")),
                    "source": f.get("source", "llm")})
    return out


def run_judge(pool: LLMPool, transcript: str, n_turns: int, scene_label: str, modality: str, stats_text: str) -> dict:
    res = pool.chat_json("judge", render("judge", tells=_tells_text(), stats=stats_text, transcript=transcript,
                                         scene_label=scene_label, modality=modality), task="judge")
    try:
        p = float(res.get("p_synthetic", 0.5))
    except (TypeError, ValueError):
        p = 0.5
    p = max(0.0, min(1.0, p))
    verdict = str(res.get("verdict", "")).strip()
    p, corrected = reconcile_verdict(p, verdict)
    return {"p_synthetic": p, "verdict": verdict, "p_corrected": corrected,
            "flags": _norm_flags(res.get("flags"), n_turns), "overall": res.get("overall", "")}


def reconcile_verdict(p: float, verdict: str) -> tuple[float, bool]:
    """模型偶尔把概率方向写反（文字说「高度疑似合成」却给 0.12）。以文字结论为准纠正。"""
    if "合成" in verdict and p < 0.5:
        return round(1 - p, 3), True
    if "真实" in verdict and p > 0.5:
        return round(1 - p, 3), True
    return p, False


def run_fidelity(pool: LLMPool, persona: Persona, prof: CounselorProfile, transcript: str, n_turns: int) -> dict:
    view = {
        "basics": persona.skeleton.demographics.model_dump(), "risk": persona.skeleton.risk.model_dump(),
        "self_narrative": persona.self_narrative, "behavior_rules": persona.behavior_rules, "idiolect": persona.idiolect,
        "facts": [f.model_dump() for f in persona.facts], "defenses": persona.formulation.get("defenses"),
        "ccrt": persona.formulation.get("ccrt"), "stage_of_change": persona.formulation.get("stage_of_change"),
    }
    res = pool.chat_json("fidelity", render("fidelity", persona=view, counselor=prof.model_dump(include={"label", "school", "habits", "errors"}),
                                            transcript=transcript), task="fidelity")
    for f in res.get("flags") or []:
        if isinstance(f, dict):
            f.setdefault("source", "fidelity")
    return {"score": res.get("score"), "flags": _norm_flags(res.get("flags"), n_turns), "notes": res.get("notes", "")}


def revise_turn(pool: LLMPool, turns: list[Turn], idx: int, flags: list[dict], labels: dict, speaker_desc: str,
                style: dict | list | str, modality_rules: str) -> str:
    i = idx - 1
    # 只给前文：给了后文，修订者会把后面才出现的话"提前"写进这一句（全知破绽的主要来源）
    ctx = turns[max(0, i - 6): i]
    context = "\n".join(f"[{t.idx}] {labels[t.speaker]}：{t.text}" for t in ctx) or "（这是第一句）"
    # 但对方的下一句已经定了：改完的这句必须还能引出它，否则后文会"接不上"
    nxt = turns[i + 1] if i + 1 < len(turns) else None
    next_turn = (f"[{nxt.idx}] {labels[nxt.speaker]}：{nxt.text}" if nxt else "（这是最后一句）")
    style_s = style if isinstance(style, str) else yaml.safe_dump(style, allow_unicode=True, sort_keys=False)
    return pool.chat("revise", render(
        "revise", speaker_desc=speaker_desc, style=style_s, context=context, idx=idx, text=turns[i].text,
        problems="\n".join(f"- {f['evidence']}" for f in flags), hints="\n".join(f"- {f['fix_hint']}" for f in flags if f["fix_hint"]),
        modality_rules=modality_rules, next_turn=next_turn), task="revise")


def flags_brief(flags: list[dict]) -> str:
    return json.dumps([{k: f[k] for k in ("turn_ids", "tell_id", "evidence")} for f in flags], ensure_ascii=False)
