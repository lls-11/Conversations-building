"""咨询师/接线员智能体：只看对话本身 + 自己的笔记（信息不对称），水平相关的失误按概率注入。"""
from __future__ import annotations

import random

from ..llm import LLMPool
from ..prompts import render
from ..rag import KnowledgeBase
from ..schema import CounselorProfile, Turn
from .common import MODALITY_NAME, clean_utterance, format_turns, length_hint, modality_rules, sample_length

RISK_ITEMS = ["ideation", "plan", "means", "timeline", "prior_attempts", "substance", "current_safety", "protective", "supports"]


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

    def _sample_error(self) -> dict | None:
        for e in self.prof.errors:
            if self.rng.random() < float(e.get("prob", 0)):
                return e
        return None

    def step(self, turns: list[Turn], summary: str, director_note: str, scene: str) -> tuple[str, dict]:
        err = self._sample_error()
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
        exemplars = ""
        if self.kb.has_exemplars:
            lines = self.kb.exemplar_lines(last_client + plan.get("intent", ""), "counselor", k=4)
            if lines:
                exemplars = "真实咨询师在类似时刻的说法（只学语气，不要照抄）：\n" + lines
        error_line = f"（本轮的失误：{err['name']}——{err['desc']}）" if err else ""
        text = self.pool.chat("counselor_speak", render(
            "counselor_speak", label=self.prof.label, scene_short=self.scene_short,
            catchphrases="、".join(self.prof.catchphrases), habits=habits, recent=format_turns(turns, self.labels, 8),
            intent=plan.get("intent", ""), content_notes=plan.get("content_notes", ""), length_hint=length_hint(target),
            modality_rules=modality_rules(self.modality, "counselor"), exemplars=exemplars, error_line=error_line),
            task="counselor.speak")
        meta = {"plan": plan, "target_len": target, "injected_error": err["name"] if err else None,
                "risk_checklist": dict(self.risk)}
        return clean_utterance(text), meta
