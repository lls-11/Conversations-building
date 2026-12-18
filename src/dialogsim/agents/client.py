"""来访者智能体：内心（plan）与嘴（speak）分离。

plan：看完整人设与概念化 → 感知对方 → 更新状态 → 选择行动 → 决定披露哪些事实（受触发条件约束）
speak：只看外行语言的自我叙事、语言指纹、访谈语气样本和本轮行动 → 说出这一句
"""
from __future__ import annotations

import json
import re
import random

from ..llm import LLMPool
from ..persona import formulation_brief, idiolect_text, voice_sample
from ..prompts import render
from ..rag import KnowledgeBase
from ..schema import Persona, Turn
from .common import MODALITY_NAME, clean_utterance, format_turns, length_hint, modality_rules, sample_length
from .guards import CLIENT_TICS, META_COMMENT, choose, clamp_minimal, message_count, overused, penalty, repeated_phrases
from .moves import sample_uptake, uptake_desc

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
    def __init__(self, persona: Persona, pool: LLMPool, kb: KnowledgeBase, ref: dict, rng: random.Random,
                 n_candidates: int = 2):
        self.p, self.pool, self.kb, self.ref, self.rng = persona, pool, kb, ref, rng
        self.n_candidates = n_candidates
        sk = persona.skeleton
        self.labels = sk.speaker_labels
        self.state = {"affect": "说不清", **{k: 5 for k in STATE_KEYS}}
        self.state.update({k: v for k, v in (persona.opening_state or {}).items() if v is not None})
        self.disclosed: list[str] = []
        self.mentions: dict[str, int] = {}     # 每条事实被提到过几次：用于"先暗示、再说一部分、最后才说清楚"
        # 不是第一次咨询：表层事实（和一部分中层事实）在之前几次已经谈过——双方都知道，不该像初次见面一样从头介绍
        # （Claude 评审：来访者说"都来第三回了"，整场却像初次会谈）
        self.prior_facts = []
        sk0 = persona.skeleton
        if sk0.scenario != "crisis_hotline" and str(sk0.session.session_index) not in ("", "1"):
            self.prior_facts = [f for f in persona.facts if f.layer == "surface" or (f.layer == "middle" and rng.random() < 0.4)]
            for f in self.prior_facts:
                self.mentions[f.id] = 1
                self.disclosed.append(f.id)
        d = sk.demographics
        self.basics = f"{d.age}岁，{d.gender}，{d.region}{d.urbanicity}，{d.education}，{d.occupation}，{d.marital}，{d.living}"
        self.scene_short = (f"给心理危机热线打{MODALITY_NAME.get(sk.modality, '')}" if sk.scenario == "crisis_hotline"
                            else f"做第 {sk.session.session_index} 次心理咨询（{MODALITY_NAME.get(sk.modality, '')}）")

    # ---- 断点恢复（用于"从第 k 轮重新模拟"）
    def snapshot(self) -> dict:
        return {"state": dict(self.state), "disclosed": list(self.disclosed), "mentions": dict(self.mentions)}

    def restore(self, snap: dict) -> None:
        self.state, self.disclosed = dict(snap["state"]), list(snap["disclosed"])
        self.mentions = dict(snap.get("mentions") or {i: 1 for i in self.disclosed})

    def _facts_table(self) -> str:
        # 整场不变（哪些已说放在每轮变化的部分里），这样能命中前缀缓存
        rows = []
        for f in self.p.facts:
            rows.append(f"- {f.id} [{f.layer}] {f.content} ｜触发：{f.trigger} ｜初次说法：{f.first_phrasing}")
        return "\n".join(rows) or "（无）"

    def _disclosed_text(self) -> str:
        if not self.mentions:
            return "还没有"
        return "、".join(f"{i}（提过 {n} 次）" for i, n in self.mentions.items())

    def _sanitize(self, plan: dict) -> dict:
        if plan.get("action") not in ACTIONS:
            plan["action"] = "回答"
        valid = {f.id: f for f in self.p.facts}
        ids = [i for i in plan.get("reveal_fact_ids") or [] if i in valid and valid[i].layer != "never"]
        # 披露节奏：一轮最多一件事（讲述/宣泄/突然披露时两件）；没提过的中深层事实第一次只能暗示或说一部分
        ids = ids[: 2 if plan["action"] in ("讲述", "情绪宣泄", "突然披露") else 1]
        expl = plan.get("explicitness") if plan.get("explicitness") in ("hint", "partial", "full") else "partial"
        for i in ids:
            if self.mentions.get(i, 0) == 0 and valid[i].layer == "deep" and plan["action"] != "突然披露":
                expl = "hint"
            elif self.mentions.get(i, 0) == 0 and valid[i].layer != "surface" and expl == "full":
                expl = "partial"
        plan["reveal_fact_ids"], plan["explicitness"] = ids, expl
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
        sk = self.p.skeleton
        if self.prior_facts and not any(t.speaker == "client" for t in turns):
            director_note = (director_note + f"\n这是你第 {sk.session.session_index} 次来。之前几次已经跟对方谈过："
                             + "；".join(f.content for f in self.prior_facts) + "。对方都知道，不用从头介绍，提到时可以直接说。").strip()
        # 1) 怎么接对方上一句：代码按风格和信任度抽（LLM 自己选永远是"认真回答"）
        uptake = None
        last = turns[-1] if turns else None
        if last is not None and last.speaker == "counselor":
            uptake = sample_uptake(self.rng, sk.conversational_styles, self.state, last.meta.get("sampled_move"), last.text)
            if "理解偏" in director_note:
                uptake = "听岔"
        # 导演这一轮交代了事（事件、主诉、收尾……）：不能再抽到"敷衍"、被压成几个字（子 agent 试跑：要问对方私事，却被要求敷衍 + 极短）
        double = "你刚发完上一条" in director_note
        has_task = bool(re.sub(r"你刚发完上一条[^\n]*", "", director_note).strip())
        if has_task and uptake == "敷衍":
            uptake = "只接一半"
        if "对方已经在道别了" in director_note:
            uptake = "直接接"
        uptake_block = f"{uptake}：{uptake_desc(uptake)}" if uptake else "（这一轮不是在接对方的话）"

        plan = self.pool.chat_json("client_plan", render(
            "client_plan", basics=f"{sk.demographics.pseudonym}，{self.basics}",
            self_narrative=self.p.self_narrative, formulation_brief=formulation_brief(self.p),
            behavior_rules="\n".join(f"- {r}" for r in self.p.behavior_rules) or "（无）",
            facts_table=self._facts_table(), disclosed=self._disclosed_text(), state=self.state, scene=scene,
            presenting=sk.presenting_problem, own_history=own_history(turns, "client"),
            summary=summary or "（刚开始）", recent=format_turns(turns, self.labels, 12),
            director_note=director_note or "（无）", uptake_block=uptake_block), task="client.plan")
        plan = self._sanitize(plan)
        plan["uptake"] = uptake

        ref = self.ref.get("client", {})
        target = sample_length(self.rng, plan.get("length", "短"), ref.get("len_median", 30), ref.get("len_sigma", 0.95),
                               sk.verbosity)
        if plan["action"] in ("沉默", "极简回应") or uptake == "敷衍":
            target = self.rng.randint(1, 4)
        elif (plan["action"] in SHRINKABLE and not plan["reveal_fact_ids"] and turns and not has_task
              and not (last is not None and last.speaker == "counselor" and len(last.text.strip()) <= 5)   # 不要嗯来嗯去
              and self.rng.random() < min(0.5, 2.5 * float(ref.get("minimal_ratio", 0.15)))):
            # 真实来访者大量"嗯""对""不知道"；LLM 几乎从不主动这样回，所以按参照比例强制一部分
            target = self.rng.randint(1, 4)
            plan["forced_minimal"] = True
        if double:
            target = min(target, 15)   # 连发的第二条：提示里写的是"很短"
        content_notes = plan.get("content_notes", "")
        if target <= 4 and plan.get("length") not in ("极短",):
            # 计划写的是"中"，说出口只有几个字：告诉说话那一步怎么取舍（子 agent 试跑：计划内容塞不进几个字）
            content_notes = "这一轮你只回几个字。下面这些多半说不出口，最多带出最开头的一点：" + content_notes

        facts = {f.id: f for f in self.p.facts}
        reveal_block = ""
        if plan["reveal_fact_ids"]:
            items = "；".join(f"{facts[i].content}（第一次提可以这样含糊地说：{facts[i].first_phrasing}）"
                             if self.mentions.get(i, 0) == 0 else facts[i].content for i in plan["reveal_fact_ids"])
            verb = {"hint": "只隐约提一下（不说清楚是什么事）", "partial": "说出一部分", "full": "说出"}[plan["explicitness"]]
            reveal_block = f"这一轮你要{verb}：{items}"

        exemplars = ""
        if self.kb.has_exemplars:
            lines = self.kb.exemplar_lines(plan.get("content_notes", "") + plan["action"], "client", k=4)
            if lines:
                exemplars = "真实来访者在类似时刻的说话方式（只学语气和说法，不要照抄内容）：\n" + lines

        mine = [t.text for t in turns if t.speaker == "client"]
        avoid = list(dict.fromkeys(overused(mine, CLIENT_TICS + list((self.p.idiolect or {}).get("catchphrases") or []))
                                   + repeated_phrases(mine)))
        avoid_block = (f"这些说法你今天已经说了很多遍了，这一轮不要再用：{'、'.join(avoid)}" if avoid else "")
        if sum(1 for m in mine if META_COMMENT.search(m)) >= 1:
            avoid_block += ("\n你已经说过一次对方说话方式的问题了（嗯一声、叹气、怎么问之类）。这一轮不要再评论对方怎么说话，"
                            "说你自己的事或者对方说的内容。")
        n_msgs = message_count(self.rng, target) if sk.modality == "text" else None
        messages = render(
            "client_speak", name=sk.demographics.pseudonym, basics=self.basics, scene_short=self.scene_short,
            idiolect=idiolect_text(self.p), self_narrative=self.p.self_narrative, voice_sample=voice_sample(self.p),
            never_says="、".join(self.p.never_says) or "（无）", recent=format_turns(turns, self.labels, 8),
            perception=plan.get("perception", ""), affect=plan["state"].get("affect", ""), action=plan["action"],
            content_notes=content_notes, reveal_block=reveal_block, length_hint=length_hint(target),
            modality_rules=modality_rules(sk.modality, "client", self.p.idiolect, n_msgs), exemplars=exemplars,
            own_history=own_history(turns, "client"), avoid_block=avoid_block, uptake_block=uptake_block)

        # 2) 多个候选，按确定性扣分挑一个
        others = [t.text for t in turns if t.speaker == "counselor"]
        # 来访者的截断放宽：「就那样……你呢，分过吗」被截成「就那样…」，导演要求的那句问话就丢了
        cands = [clamp_minimal(clean_utterance(self.pool.chat("client_speak", messages, task="client.speak")), target, slack=8)
                 for _ in range(max(1, self.n_candidates))]
        text, scored = choose(cands, lambda c: penalty(c, speaker="client", target=target, own_prev=mine,
                                                         other_prev=others, avoid=avoid))

        self.state = plan["state"]
        for i in plan["reveal_fact_ids"]:
            self.mentions[i] = self.mentions.get(i, 0) + 1
            if i not in self.disclosed:
                self.disclosed.append(i)
        meta = {"plan": plan, "target_len": target, "state": dict(self.state), "disclosed": list(self.disclosed),
                "avoided": avoid, "candidates": scored if len(scored) > 1 else None}
        return text, json.loads(json.dumps(meta, ensure_ascii=False))
