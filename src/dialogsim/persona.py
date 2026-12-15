"""人设构建：骨架 → 生命史访谈 → 整合个案概念化 → 行为转译（+ 可选督导审核）。

关键设计：
  * 先有"人"再做概念化（Park et al. 2024：基于访谈的 agent 比基于人口学描述的更准、更少偏差）。
  * 概念化只给"内心"（planner）看；"嘴"（speaker）只拿到外行语言的自我叙事、语言指纹和访谈片段，
    这样来访者不会说出教科书式的自我分析。
"""
from __future__ import annotations

import json
import logging

import yaml

from .llm import LLMPool
from .prompts import render
from .rag import KnowledgeBase
from .schema import CaseSkeleton, Fact, Persona

log = logging.getLogger(__name__)


def _skeleton_view(sk: CaseSkeleton) -> dict:
    """给 LLM 看的骨架：去掉内部字段，保留事实约束。"""
    d = sk.model_dump()
    d.pop("seed", None)
    d["session"] = {"session_index": sk.session.session_index}
    return d


def _scenario_desc(sk: CaseSkeleton) -> str:
    modality = {"phone": "电话", "text": "文字聊天", "face_to_face": "面对面", "video": "视频"}.get(sk.modality, sk.modality)
    if sk.scenario == "crisis_hotline":
        return f"心理危机干预热线（{modality}），来电动机：{sk.call_motive}"
    return f"心理咨询第 {sk.session.session_index} 次会谈（{modality}），来访动机：{sk.call_motive}"


def build_persona(sk: CaseSkeleton, pool: LLMPool, kb: KnowledgeBase, *, critic: bool = True) -> Persona:
    skv = _skeleton_view(sk)

    # 1) 生命史访谈
    interview = pool.chat("persona", render("persona_interview", skeleton=skv), task="persona.interview").strip()

    # 2) 整合个案概念化（检索相关理论卡片）
    q = " ".join([sk.presenting_problem, sk.attachment, sk.defense_level, sk.stage_of_change, " ".join(sk.conversational_styles),
                  "自杀 风险" if sk.risk.level not in ("无明显风险",) else "", "文化 中国 躯体化"])
    theory = kb.theory_context(q, k=8)
    formulation = pool.chat_json("persona", render("persona_formulation", skeleton=skv, interview=interview, theory=theory),
                                 task="persona.formulation")

    # 3) 行为转译
    lexicon = (kb.root / "lexicon" / "colloquial_zh.yaml").read_text(encoding="utf-8")
    beh = pool.chat_json("persona", render("persona_behavior", skeleton=skv, interview=interview, formulation=formulation,
                                           lexicon=lexicon, scenario=_scenario_desc(sk)), task="persona.behavior")

    persona = Persona(
        skeleton=sk, interview=interview, formulation=formulation,
        self_narrative=beh.get("self_narrative", ""),
        facts=[Fact(**f) for f in beh.get("facts", []) if isinstance(f, dict) and f.get("id")],
        behavior_rules=beh.get("behavior_rules", []), idiolect=beh.get("idiolect", {}),
        opening_state=beh.get("opening_state", {}), agenda=beh.get("agenda", {}), never_says=beh.get("never_says", []),
    )

    # 4) 督导审核（防平均病人 / 漫画化 / 因果过整齐 / 语言与身份不符）
    if critic:
        view = persona.model_dump(exclude={"interview"})
        try:
            res = pool.chat_json("persona_critic", render("persona_critic", persona=view), task="persona.critic")
        except Exception as e:  # noqa: BLE001 —— 审核是可选步骤，失败不应让整个案例作废
            log.warning("[%s] 人设审核失败，使用未审核的人设：%s", sk.case_id, str(e)[:200])
            res = {"issues": [f"人设审核失败：{str(e)[:120]}"], "patches": {}}
        persona.critic_notes = res.get("issues", []) or []
        for k, v in (res.get("patches") or {}).items():
            if not v:
                continue
            if k == "facts":
                try:
                    persona.facts = [Fact(**f) for f in v if isinstance(f, dict) and f.get("id")]
                except Exception:  # noqa: BLE001
                    log.warning("critic 给出的 facts 补丁无法解析，忽略")
            elif k in ("self_narrative", "behavior_rules", "idiolect", "never_says"):
                setattr(persona, k, v)
    return persona


def formulation_brief(p: Persona) -> str:
    """给来访者"内心"看的概念化摘要（紧凑）。"""
    f = p.formulation or {}
    keep = {k: f.get(k) for k in ("five_p", "ccd", "ccrt", "defenses", "attachment", "stage_of_change", "crisis_model", "cultural") if f.get(k)}
    return json.dumps(keep, ensure_ascii=False)


def voice_sample(p: Persona, max_chars: int = 600) -> str:
    """从访谈里抽取受访者自己的话，作为"嘴"的语气样本。"""
    lines = [ln.split("：", 1)[1].strip() for ln in p.interview.splitlines() if ln.startswith("受访者：") and "：" in ln]
    out, n = [], 0
    for ln in lines:
        if n + len(ln) > max_chars:
            break
        out.append(ln)
        n += len(ln)
    return "\n".join(out) or "（无）"


def idiolect_text(p: Persona) -> str:
    return yaml.safe_dump(p.idiolect, allow_unicode=True, sort_keys=False).strip() if p.idiolect else "（无特别）"
