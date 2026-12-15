"""咨询师/接线员智能体：只看对话本身 + 自己的笔记（信息不对称），水平相关的失误按概率注入。"""
from __future__ import annotations

import random
import re

from ..llm import LLMPool
from ..prompts import render
from ..rag import KnowledgeBase
from ..schema import CounselorProfile, Turn
from .common import MODALITY_NAME, clean_utterance, format_turns, length_hint, modality_rules, sample_length
from .guards import COUNSELOR_TICS, clamp_minimal, message_count, overused, unsupported_quotes

RISK_ITEMS = ["ideation", "plan", "means", "timeline", "prior_attempts", "substance", "current_safety", "protective", "supports"]
DEFAULT_ERROR_RATE = 0.2          # 每轮出现"水平相关失误"的总概率上限；各失误按配置的 prob 加权
NO_SHRINK = re.compile(r"自杀|伤害|风险|安全|评估|计划|手段|方式|收尾|结束|开场|信息|转介|紧急")
_QUESTION_END = re.compile(r"[？?]\s*$|[吗呢][。！]?\s*$")


def _is_question(text: str) -> bool:
    return bool(_QUESTION_END.search(text.strip())) or "？" in text[-12:]


class CounselorAgent:
    def __init__(self, profile: CounselorProfile, scenario: str, modality: str, labels: dict, session_index: str,
                 pool: LLMPool, kb: KnowledgeBase, ref: dict, rng: random.Random):
        self.prof, self.pool, self.kb, self.ref, self.rng = profile, pool, kb, ref, rng
        self.labels, self.modality, self.scenario = labels, modality, scenario
        self.notes: list[str] = []
        self.risk = {k: "未评估" for k in RISK_ITEMS}
        m = MODALITY_NAME.get(modality, "")
        self.scene_short = f"接听心理危机热线（{m}）" if scenario == "crisis_hotline" else f"进行第 {session_index} 次咨询（{m}）"

    def snapshot(self) -> dict:
        return {"notes": list(self.notes), "risk": dict(self.risk)}

    def restore(self, snap: dict) -> None:
        self.notes, self.risk = list(snap["notes"]), dict(snap["risk"])

    def _sample_error(self, n_own: int) -> dict | None:
        """先决定这一轮犯不犯错（总概率有上限），再按各失误的权重挑一个。开场两轮不注入。"""
        errs = [e for e in self.prof.errors if float(e.get("prob", 0)) > 0]
        if not errs or n_own < 2:
            return None
        total = sum(float(e["prob"]) for e in errs)
        rate = float(getattr(self.prof, "error_rate", None) or min(total, DEFAULT_ERROR_RATE))
        if self.rng.random() >= rate:
            return None
        r, acc = self.rng.random() * total, 0.0
        for e in errs:
            acc += float(e["prob"])
            if r < acc:
                return e
        return errs[-1]

    def step(self, turns: list[Turn], summary: str, director_note: str, scene: str) -> tuple[str, dict]:
        mine = [t.text for t in turns if t.speaker == "counselor"]
        err = self._sample_error(len(mine))
        error_block = (f"\n## 本轮你会出现的失误（这是你目前的水平使然，自然地发生，不要刻意表演）\n{err['name']}：{err['desc']}\n"
                       if err else "")
        last_client = next((t.text for t in reversed(turns) if t.speaker == "client"), "")
        protocol = self.kb.protocol_context(last_client + " " + director_note, k=2)
        habits = "\n".join(f"- {h}" for h in self.prof.habits)
        plan = self.pool.chat_json("counselor_plan", render(
            "counselor_plan", label=self.prof.label, scene_short=self.scene_short, school=self.prof.school, habits=habits,
            protocol=protocol, notes="\n".join(self.notes[-15:]) or "（还没有）", risk_checklist=self.risk,
            scene=scene + (f"\n{director_note}" if director_note else ""), summary=summary or "（刚开始）",
            recent=format_turns(turns, self.labels, 12), error_block=error_block), task="counselor.plan")

        if plan.get("notes_update"):
            self.notes.append(str(plan["notes_update"]))
        for k, v in (plan.get("risk_checklist") or {}).items():
            if k in self.risk and v:
                self.risk[k] = str(v)

        tl = self.prof.turn_len
        target = sample_length(self.rng, plan.get("length", "短"), tl.get("median", 20), tl.get("sigma", 0.8))
        intent = str(plan.get("intent", ""))
        ref = self.ref.get("counselor", {})
        if (len(mine) >= 1 and not plan.get("close_now") and not _is_question(last_client) and not NO_SHRINK.search(intent)
                and not err and self.rng.random() < float(ref.get("minimal_ratio", 0.2))):
            target = self.rng.randint(1, 4)
            plan["forced_minimal"] = True
            intent = "最小鼓励（只是嗯一声或者「然后呢」，让对方接着说）"
        recent_q = [_is_question(x) for x in mine[-6:]]
        extra = []
        if len(recent_q) >= 4 and sum(recent_q) / len(recent_q) >= 0.6 and not NO_SHRINK.search(intent):
            extra.append("你最近几轮几乎都在提问。这一轮不要提问，不要用问号结尾：可以只是回应、复述一个词，或者嗯一声。")
        avoid = overused(mine, COUNSELOR_TICS) + [w for w in overused(mine, list(self.prof.catchphrases), ratio=0.45)]
        if avoid:
            extra.append(f"这些说法你今天已经说了很多遍了，这一轮不要再用：{'、'.join(dict.fromkeys(avoid))}")
        n_msgs = message_count(self.rng, target) if self.modality == "text" else None
        exemplars = ""
        if self.kb.has_exemplars:
            lines = self.kb.exemplar_lines(last_client + plan.get("intent", ""), "counselor", k=4)
            if lines:
                exemplars = "真实咨询师在类似时刻的说法（只学语气，不要照抄）：\n" + lines
        error_line = f"（本轮的失误：{err['name']}——{err['desc']}）" if err else ""
        client_said = [t.text for t in turns if t.speaker == "client"]

        def speak(warn: str = "") -> str:
            out = self.pool.chat("counselor_speak", render(
                "counselor_speak", label=self.prof.label, scene_short=self.scene_short,
                catchphrases="、".join(self.prof.catchphrases), habits=habits, recent=format_turns(turns, self.labels, 8),
                intent=intent, content_notes=plan.get("content_notes", ""), length_hint=length_hint(target),
                modality_rules=modality_rules(self.modality, "counselor", None, n_msgs), exemplars=exemplars,
                error_line=error_line, extra="\n".join(extra + ([warn] if warn else []))), task="counselor.speak")
            return clamp_minimal(clean_utterance(out), target)

        text = speak()
        bad = unsupported_quotes(text, client_said)
        if bad:  # 全知破绽：引用了对方没说过的话。重说一次；还不行就删掉含这句引用的分句
            text = speak(f"注意：对方从来没说过「{'」「'.join(bad)}」。只能引用对方真的说过的词。")
            text = drop_unsupported(text, client_said)
        meta = {"plan": plan, "target_len": target, "injected_error": err["name"] if err else None,
                "risk_checklist": dict(self.risk), "avoided": avoid, "quote_fix": bad or None}
        return text, meta


def drop_unsupported(text: str, other_texts: list[str]) -> str:
    bad = unsupported_quotes(text, other_texts)
    if not bad:
        return text
    parts = re.split(r"(?<=[，。！？…\n])", text)
    kept = [p for p in parts if not any(b in p for b in bad)]
    out = "".join(kept).strip("，、 ")
    return out or "嗯。"
