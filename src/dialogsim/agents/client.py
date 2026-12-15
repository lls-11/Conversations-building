"""来访者智能体：内心（plan）与嘴（speak）分离。

plan：看完整人设与概念化 → 感知对方 → 更新状态 → 选择行动 → 决定披露哪些事实（受触发条件约束）
speak：只看外行语言的自我叙事、语言指纹、访谈语气样本和本轮行动 → 说出这一句
"""
from __future__ import annotations

import json
import random

from ..llm import LLMPool
from ..persona import formulation_brief, idiolect_text, voice_sample
from ..prompts import render
from ..rag import KnowledgeBase
from ..schema import Persona, Turn
from .common import MODALITY_NAME, clean_utterance, format_turns, length_hint, modality_rules, sample_length
from .guards import CLIENT_TICS, clamp_minimal, message_count, overused

ACTIONS = ["回答", "部分回答", "含糊带过", "回避", "转移话题", "淡化", "讲述", "情绪宣泄", "极简回应", "沉默", "反问",
           "质疑对方", "试探", "纠正对方", "表面同意", "拒绝", "自我贬低", "要办法", "突然披露", "收回", "跑题闲聊",
           "问对方私人问题", "哭", "想结束"]
STATE_KEYS = ["intensity", "trust", "openness", "hopelessness", "ideation", "arousal", "wish_to_end"]
MAX_DELTA = 3
# 这些行动可以被"压成"极简回应；讲述、披露、宣泄这类不行
SHRINKABLE = {"回答", "部分回答", "含糊带过", "淡化", "表面同意", "回避", "收回", "自我贬低"}


def own_history(turns: list[Turn], speaker: str, window: int = 8, per_turn: int = 110, total: int = 3000) -> str:
    """自己在更早话轮里说过的话（最近窗口之外的部分），用来保持数字、人名、事情前后一致。"""
    if len(turns) <= window:
        return "（无）"
    rows = [f"[{t.idx}] {t.text[:per_turn]}" for t in turns[:-window] if t.speaker == speaker]
    out, size = [], 0
    for r in reversed(rows):
        if size + len(r) > total:
            break
        out.append(r)
        size += len(r)
    return "\n".join(reversed(out)) or "（无）"


class ClientAgent:
    def __init__(self, persona: Persona, pool: LLMPool, kb: KnowledgeBase, ref: dict, rng: random.Random):
        self.p, self.pool, self.kb, self.ref, self.rng = persona, pool, kb, ref, rng
        sk = persona.skeleton
        self.labels = sk.speaker_labels
        self.state = {"affect": "说不清", **{k: 5 for k in STATE_KEYS}}
        self.state.update({k: v for k, v in (persona.opening_state or {}).items() if v is not None})
        self.disclosed: list[str] = []
        d = sk.demographics
        self.basics = f"{d.age}岁，{d.gender}，{d.region}{d.urbanicity}，{d.education}，{d.occupation}，{d.marital}，{d.living}"
        self.scene_short = (f"给心理危机热线打{MODALITY_NAME.get(sk.modality, '')}" if sk.scenario == "crisis_hotline"
                            else f"做第 {sk.session.session_index} 次心理咨询（{MODALITY_NAME.get(sk.modality, '')}）")

    # ---- 断点恢复（用于"从第 k 轮重新模拟"）
    def snapshot(self) -> dict:
        return {"state": dict(self.state), "disclosed": list(self.disclosed)}

    def restore(self, snap: dict) -> None:
        self.state, self.disclosed = dict(snap["state"]), list(snap["disclosed"])

    def _facts_table(self) -> str:
        rows = []
        for f in self.p.facts:
            mark = "（已说）" if f.id in self.disclosed else ""
            rows.append(f"- {f.id} [{f.layer}]{mark} {f.content} ｜触发：{f.trigger} ｜初次说法：{f.first_phrasing}")
        return "\n".join(rows) or "（无）"

    def _sanitize(self, plan: dict) -> dict:
        if plan.get("action") not in ACTIONS:
            plan["action"] = "回答"
        valid = {f.id: f for f in self.p.facts}
        plan["reveal_fact_ids"] = [i for i in plan.get("reveal_fact_ids") or [] if i in valid and valid[i].layer != "never"]
        new = plan.get("state") or {}
        merged = dict(self.state)
        for k in STATE_KEYS:
            try:
                v = int(new.get(k, merged.get(k, 5)))
            except (TypeError, ValueError):
                continue
            old = int(merged.get(k, 5))
            merged[k] = max(0, min(10, max(old - MAX_DELTA, min(old + MAX_DELTA, v))))
        if new.get("affect"):
            merged["affect"] = str(new["affect"])
        plan["state"] = merged
        return plan

    def step(self, turns: list[Turn], summary: str, director_note: str, scene: str) -> tuple[str, dict]:
        plan = self.pool.chat_json("client_plan", render(
            "client_plan", basics=f"{self.p.skeleton.demographics.pseudonym}，{self.basics}",
            self_narrative=self.p.self_narrative, formulation_brief=formulation_brief(self.p),
            behavior_rules="\n".join(f"- {r}" for r in self.p.behavior_rules) or "（无）",
            facts_table=self._facts_table(), disclosed=self.disclosed or "无", state=self.state, scene=scene,
            presenting=self.p.skeleton.presenting_problem, own_history=own_history(turns, "client"),
            summary=summary or "（刚开始）", recent=format_turns(turns, self.labels, 12),
            director_note=director_note or "（无）"), task="client.plan")
        plan = self._sanitize(plan)

        ref = self.ref.get("client", {})
        target = sample_length(self.rng, plan.get("length", "短"), ref.get("len_median", 30), ref.get("len_sigma", 0.95),
                               self.p.skeleton.verbosity)
        if plan["action"] in ("沉默", "极简回应"):
            target = self.rng.randint(1, 4)
        elif (plan["action"] in SHRINKABLE and not plan["reveal_fact_ids"] and turns
              and self.rng.random() < float(ref.get("minimal_ratio", 0.15))):
            # 真实来访者大量"嗯""对""不知道"；LLM 几乎从不主动这样回，所以按参照比例强制一部分
            target = self.rng.randint(1, 4)
            plan["forced_minimal"] = True

        facts = {f.id: f for f in self.p.facts}
        reveal_block = ""
        if plan["reveal_fact_ids"]:
            items = "；".join(f"{facts[i].content}（第一次提可以这样含糊地说：{facts[i].first_phrasing}）" for i in plan["reveal_fact_ids"])
            verb = {"hint": "隐约提到", "partial": "说出一部分", "full": "说出"}.get(plan.get("explicitness"), "说出")
            reveal_block = f"这一轮你要{verb}：{items}"

        exemplars = ""
        if self.kb.has_exemplars:
            lines = self.kb.exemplar_lines(plan.get("content_notes", "") + plan["action"], "client", k=4)
            if lines:
                exemplars = "真实来访者在类似时刻的说话方式（只学语气和说法，不要照抄内容）：\n" + lines

        sk = self.p.skeleton
        mine = [t.text for t in turns if t.speaker == "client"]
        avoid = overused(mine, CLIENT_TICS + list((self.p.idiolect or {}).get("catchphrases") or []))
        avoid_block = (f"这些说法你今天已经说了很多遍了，这一轮不要再用：{'、'.join(avoid)}" if avoid else "")
        n_msgs = message_count(self.rng, target) if sk.modality == "text" else None
        text = self.pool.chat("client_speak", render(
            "client_speak", name=sk.demographics.pseudonym, basics=self.basics, scene_short=self.scene_short,
            idiolect=idiolect_text(self.p), self_narrative=self.p.self_narrative, voice_sample=voice_sample(self.p),
            never_says="、".join(self.p.never_says) or "（无）", recent=format_turns(turns, self.labels, 8),
            perception=plan.get("perception", ""), affect=plan["state"].get("affect", ""), action=plan["action"],
            content_notes=plan.get("content_notes", ""), reveal_block=reveal_block, length_hint=length_hint(target),
            modality_rules=modality_rules(sk.modality, "client", self.p.idiolect, n_msgs), exemplars=exemplars,
            own_history=own_history(turns, "client"), avoid_block=avoid_block), task="client.speak")
        text = clamp_minimal(clean_utterance(text), target)

        self.state = plan["state"]
        for i in plan["reveal_fact_ids"]:
            if i not in self.disclosed:
                self.disclosed.append(i)
        meta = {"plan": plan, "target_len": target, "state": dict(self.state), "disclosed": list(self.disclosed),
                "avoided": avoid}
        return text, json.loads(json.dumps(meta, ensure_ascii=False))
