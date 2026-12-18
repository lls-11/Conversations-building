"""咨询师/接线员智能体：只看对话本身 + 自己的笔记（信息不对称），水平相关的失误按概率注入。"""
from __future__ import annotations

import random
import re

from ..llm import LLMPool
from ..prompts import render
from ..rag import KnowledgeBase
from ..schema import CounselorProfile, Turn
from .common import MODALITY_NAME, clean_utterance, format_turns, length_hint, modality_rules, sample_length
from .guards import (COUNSELOR_SOUNDS, COUNSELOR_TICS, META_COMMENT, choose, clamp_minimal, message_count, overused, penalty,
                     repeated_phrases, unsupported_quotes)
from .moves import COUNSELOR_MOVES, DEFAULT_MOVES, is_question_move, move_desc, sample_counselor_move

RISK_ITEMS = ["ideation", "plan", "means", "timeline", "prior_attempts", "substance", "current_safety", "protective", "supports"]
DEFAULT_ERROR_RATE = 0.2          # 每轮出现"水平相关失误"的总概率上限；各失误按配置的 prob 加权
# 计划者只有在这些情形下才能不按抽到的做法来
NO_SHRINK = re.compile(r"自杀|自伤|伤害|死|风险|安全|危险|评估|计划|手段|方式|药|收尾|结束|开场|转介|紧急|报警|家属|位置|"
                       r"匿名|保密|录音|记录|隐私|回答|问了|问我|追问")
_QUESTION_END = re.compile(r"[？?]\s*$|[吗呢][。！]?\s*$")


_ASK_WORDS = re.compile(r"我(想|就|先)?问(一下|问|你)|想问|请问")
_ASK_AB = re.compile(r"匿不匿名|录不录|记不记|留不留|收不收费|是不是|会不会|能不能|可不可以|要不要|有没有")
_CLAUSE_END = re.compile(r"(?<=[。！!？?…\n])")


# 来访者把话语权推给咨询师（「你问嘛」「不晓得从哪儿说起」）：真实咨询师会接过来问，而不是复读对方
_INVITES = re.compile(r"你问(嘛|吧|呗|啊)|你想(知道|问|听)(啥|什么|哪)|你问啥我|不(晓得|知道)从哪|从哪(儿|里)?(说|讲|开始|起头)|"
                      r"不(知道|晓得)(该)?(说|讲)(啥|什么)")
EARLY_TURNS = 6
# 这几种失误本身就是"问"：落在不许提问的做法上就和「这一轮不要提问」打架（子 agent 试跑反馈），只在提问的轮次发生
QUESTION_ERRORS = {"封闭式问题连发", "问为什么", "问题堆叠", "程序化评估"}
# 各做法的合理长度（字）：开放式提问不会有 145 字，「简短总结」也连不起两件事只用 6 个字
MOVE_LEN = {"开放式提问": (6, 40), "封闭式提问": (4, 25), "澄清": (4, 30), "简短总结": (12, 60), "内容简述": (8, 50),
            "情感反映": (6, 45), "聚焦当下": (6, 40), "提供信息": (10, 70), "解释": (10, 70), "回答对方的问题": (4, 60)}
# 「漏掉间接自杀线索」要有线索可漏：对方最近没说过这类话，这个失误就不发生（子 agent 试跑：开头两分钟就被派了这个失误）
_INDIRECT_CUE = re.compile(r"累了|没意思|图什么|清静|解脱|不如|算了|撑不|没用|多余|消失|不醒|走了|拖累|活着|死|结束|想不开|熬")           # 咨询师前几轮算"开头"：以了解情况为主


# 直接问咨询师本人的问题（「你也这样过吗」「你多大了」）：真实咨询师几乎总会先回应，哪怕只是一句"有过"或"这个不太方便说"
_PERSONAL_Q = re.compile(r"你(也|自己|本人|以前|多大|几岁|结婚|有没有|是不是也|会不会|做这个|干这行|为什么做)")


def _weighted_sample(rng: random.Random, items: list[dict], k: int) -> list[dict]:
    pool, out = list(items), []
    for _ in range(k):
        if not pool:
            break
        tot = sum(float(e["prob"]) for e in pool)
        r, acc = rng.random() * tot, 0.0
        for e in pool:
            acc += float(e["prob"])
            if r < acc:
                out.append(e)
                pool.remove(e)
                break
    return out


def _is_question(text: str) -> bool:
    return bool(_QUESTION_END.search(text.strip())) or "？" in text[-12:]


def client_asked_something(text: str) -> bool:
    """来访者这一轮是不是在问咨询师（「你们这个匿不匿名嘛，我就问问」也算）。

    只看最后一两小句：真想要答案的问题一般放在话尾。v6 试跑里旧规则把句末语气词「嘛」和转述的问话
    （「钱够不够用、有没有找对象，就这三样，来回问」）都当成了提问，一场 50 轮里 17 轮被判"对方在问"。"""
    clauses = [c for c in _CLAUSE_END.split(text.strip()) if c.strip()]
    tail = "".join(clauses[-2:]).strip()
    if re.search(r"[？?]", tail) or re.search(r"[吗呢][。！!…~～\s]*$", tail):
        return True
    last = re.split(r"[，,；;、…。！!\n]", tail.rstrip("。！!…~～ \n，,"))[-1]
    return bool(_ASK_AB.search(last) or _ASK_WORDS.search(text))


class CounselorAgent:
    def __init__(self, profile: CounselorProfile, scenario: str, modality: str, labels: dict, session_index: str,
                 pool: LLMPool, kb: KnowledgeBase, ref: dict, rng: random.Random, n_candidates: int = 2):
        self.prof, self.pool, self.kb, self.ref, self.rng = profile, pool, kb, ref, rng
        self.n_candidates = n_candidates
        self.labels, self.modality, self.scenario = labels, modality, scenario
        self.notes: list[str] = []
        self.prior_notes: list[str] = []   # 前几次会谈的背景：固定显示，不随滚动笔记被挤掉（子 agent 试跑：30 轮后就看不到了）
        self.risk = {k: "未评估" for k in RISK_ITEMS}
        # 真实新手的失误是有"个人特点"的：反复犯同一两类，而不是每种典型错误各来一次（Claude 评审：失误像布置好的）
        errs = [e for e in profile.errors if float(e.get("prob", 0)) > 0]
        k = min(len(errs), 1 if rng.random() < 0.5 else 2)
        self.signature_errors = _weighted_sample(rng, errs, k)
        m = MODALITY_NAME.get(modality, "")
        self.scene_short = f"接听心理危机热线（{m}）" if scenario == "crisis_hotline" else f"进行第 {session_index} 次咨询（{m}）"

    def snapshot(self) -> dict:
        return {"notes": list(self.notes), "risk": dict(self.risk),
                "signature_errors": [e.get("name") for e in self.signature_errors]}

    def restore(self, snap: dict) -> None:
        self.notes, self.risk = list(snap["notes"]), dict(snap["risk"])
        names = snap.get("signature_errors")
        if names:
            self.signature_errors = [e for e in self.prof.errors if e.get("name") in names] or self.signature_errors

    def _sample_error(self, n_own: int) -> dict | None:
        """先决定这一轮犯不犯错（总概率有上限），再按各失误的权重挑一个。开场两轮不注入。"""
        errs = [e for e in self.prof.errors if float(e.get("prob", 0)) > 0]
        sig = self.signature_errors or errs
        if not errs or n_own < 2:
            return None
        total = sum(float(e["prob"]) for e in errs)
        rate = float(getattr(self.prof, "error_rate", None) or min(total, DEFAULT_ERROR_RATE))
        if self.rng.random() >= rate:
            return None
        sig_total = sum(float(e["prob"]) for e in sig)
        r, acc = self.rng.random() * sig_total, 0.0
        for e in sig:
            acc += float(e["prob"])
            if r < acc:
                return e
        return sig[-1]

    def step(self, turns: list[Turn], summary: str, director_note: str, scene: str, *, closing: bool = False) -> tuple[str, dict]:
        mine_turns = [t for t in turns if t.speaker == "counselor"]
        mine = [t.text for t in mine_turns]
        last_client = next((t.text for t in reversed(turns) if t.speaker == "client"), "")
        client_asked = bool(turns) and turns[-1].speaker == "client" and client_asked_something(last_client)
        # 对方只是用不确定的语气回答了你的问题（「八月份？」），不是在问你（子 agent 试跑反馈）
        if client_asked and mine_turns and _is_question(mine_turns[-1].text) and len(re.sub(r"[\s…。，？?！!]", "", last_client)) <= 8:
            client_asked = False
        # 对方连着两轮都在问，而你上一轮没回答：这一轮必须回答（v4 实测：接线员二十多轮不回答「匿不匿名」）
        prev_client = [t.text for t in turns if t.speaker == "client"][-2:-1]
        must_answer = client_asked and bool(prev_client) and client_asked_something(prev_client[0]) and \
            bool(mine_turns) and mine_turns[-1].meta.get("move") != "回答对方的问题"

        # 1) 本轮做法：代码按画像分布抽（开场、收尾时不抽，交给导演的提示）
        move = None
        last_is_client = bool(turns) and turns[-1].speaker == "client"
        if mine and not closing:
            history = [t.meta.get("move") or "" for t in mine_turns]
            prev_meta = [t.meta.get("move") for t in mine_turns[-6:]]
            if must_answer or (client_asked and _PERSONAL_Q.search(last_client) and self.rng.random() < 0.95):
                move = "回答对方的问题"
            elif "没有回复" in director_note:   # 文字聊天里对方好几分钟没回：先确认对方，而不是接着做抽到的事
                move = "等对方回复"
            elif last_is_client and META_COMMENT.search(last_client) and "回应对方的不满" not in prev_meta:
                move = "回应对方的不满"
            elif last_is_client and _INVITES.search(last_client) and "接过话头" not in prev_meta[-2:]:
                move = "接过话头"
            else:
                move = sample_counselor_move(self.rng, self.prof.moves or DEFAULT_MOVES.get(self.prof.id), history, client_asked,
                                             client_minimal=last_is_client and len(turns[-1].text.strip()) <= 5,
                                             early=len(mine) < EARLY_TURNS)
        err = self._sample_error(len(mine)) if move not in ("最小鼓励", "沉默等待", "复述") else None
        if err and err["name"] in QUESTION_ERRORS and move and not is_question_move(move):
            err = None
        recent_client = " ".join(t.text for t in turns[-4:] if t.speaker == "client")
        if err and err["name"] == "漏掉间接自杀线索" and not _INDIRECT_CUE.search(recent_client):
            err = None
        error_block = (f"\n## 本轮你会出现的失误（这是你目前的水平使然，自然地发生，不要刻意表演）\n{err['name']}：{err['desc']}\n"
                       if err else "")
        move_block = (f"{move}：{move_desc(move)}" if move else "（开场或收尾：按进度里的提示来）")
        protocol = self.kb.protocol_context(last_client + " " + director_note, k=2, scenario=self.scenario)
        habits = "\n".join(f"- {h}" for h in self.prof.habits)
        plan = self.pool.chat_json("counselor_plan", render(
            "counselor_plan", label=self.prof.label, scene_short=self.scene_short, school=self.prof.school, habits=habits,
            protocol=protocol, notes="\n".join(self.prior_notes + self.notes[-15:]) or "（还没有）", risk_checklist=self.risk,
            scene=scene + (f"\n{director_note}" if director_note else ""), summary=summary or "（刚开始）",
            recent=format_turns(turns, self.labels, 12), error_block=error_block, move_block=move_block), task="counselor.plan")

        if plan.get("notes_update"):
            self.notes.append(str(plan["notes_update"]))
        for k, v in (plan.get("risk_checklist") or {}).items():
            if k in self.risk and v:
                self.risk[k] = str(v)

        # 2) 只有风险/安全/流程上必须时才允许不按抽到的做法来
        intent = str(plan.get("intent", ""))
        override = str(plan.get("override") or "").strip()
        overridden = bool(move and override and NO_SHRINK.search(override + intent))
        if move and not overridden:
            intent = f"{move}——{move_desc(move)}"
        final_move = (f"自选：{plan.get('intent', '')}" if overridden else move) or "开场/收尾"

        tl = self.prof.turn_len
        if move and not overridden and COUNSELOR_MOVES.get(move, {}).get("short"):
            target = self.rng.randint(1, 4) if move != "复述" else self.rng.randint(2, 8)
        else:
            target = sample_length(self.rng, plan.get("length", "短"), tl.get("median", 20), tl.get("sigma", 0.8))
            if move:   # 抽到的不是"短做法"（嗯、复述、沉默），就不能被压成一个「嗯」
                target = max(target, 6)
            else:      # 开场白、道别：不能被截成「你好」（子 agent 试跑：开场白三个候选都完整，记录里只剩「你好」）
                target = max(target, 10)
            if move in MOVE_LEN and not overridden and not (err and err["name"] == "话太多"):
                lo, hi = MOVE_LEN[move]
                target = min(max(target, lo), hi)
        no_question = bool(move) and not overridden and not is_question_move(move) and \
            move not in ("回答对方的问题", "接过话头", "回应对方的不满", "等对方回复")

        avoid = list(dict.fromkeys(overused(mine, COUNSELOR_TICS) + overused(mine, list(self.prof.catchphrases), ratio=0.45)
                                   + repeated_phrases(mine)))
        extra = []
        if avoid:
            extra.append(f"这些说法你今天已经说了很多遍了，这一轮不要再用：{'、'.join(avoid)}")
        if no_question:
            extra.append("这一轮不要提问，不要用问号结尾。")
        n_msgs = message_count(self.rng, target, "counselor") if self.modality == "text" else None
        exemplars = ""
        if self.kb.has_exemplars:
            lines = self.kb.exemplar_lines(last_client + intent, "counselor", k=4)
            if lines:
                exemplars = "真实咨询师在类似时刻的说法（只学语气，不要照抄）：\n" + lines
        error_line = f"（本轮的失误：{err['name']}——{err['desc']}）" if err else ""
        client_said = [t.text for t in turns if t.speaker == "client"]
        messages = render(
            "counselor_speak", label=self.prof.label, scene_short=self.scene_short,
            catchphrases="、".join(self.prof.catchphrases), habits=habits, recent=format_turns(turns, self.labels, 8),
            intent=intent, content_notes=plan.get("content_notes", ""), length_hint=length_hint(target),
            modality_rules=modality_rules(self.modality, "counselor", None, n_msgs), exemplars=exemplars,
            error_line=error_line, extra="\n".join(extra))

        # 3) 生成多个候选，按确定性扣分挑一个（在下一句生成之前完成，不会破坏后文）
        cands = [clamp_minimal(clean_utterance(self.pool.chat("counselor_speak", messages, task="counselor.speak")), target)
                 for _ in range(max(1, self.n_candidates))]
        text, scored = choose(cands, lambda c: penalty(c, speaker="counselor", target=target, own_prev=mine,
                                                         other_prev=client_said, avoid=avoid, no_question=no_question))
        text = drop_unsupported(text, client_said)
        text = COUNSELOR_SOUNDS.sub("", text).strip() or "嗯。"   # 咨询师不对来访者叹气（v4 202：「[叹气]…」）
        meta = {"plan": plan, "move": final_move, "sampled_move": move, "overridden": overridden, "target_len": target,
                "injected_error": err["name"] if err else None, "risk_checklist": dict(self.risk), "avoided": avoid,
                "candidates": scored if len(scored) > 1 else None}
        return text, meta


def drop_unsupported(text: str, other_texts: list[str]) -> str:
    bad = unsupported_quotes(text, other_texts)
    if not bad:
        return text
    parts = re.split(r"(?<=[，。！？…\n])", text)
    kept = [p for p in parts if not any(b in p for b in bad)]
    out = "".join(kept).strip("，、 ")
    return out or "嗯。"
