"""主工作流：采样 → 人设 → 信息不对称模拟 → 统计+判别+一致性评审 → 修订/回滚重演 → 导出。

为什么是"工作流"而不是一个自主智能体？——数据生成要的是可控、可复现、可调试、成本可预期：
每一步做什么由代码决定，LLM 只在每一步内部做判断和生成。
"""
from __future__ import annotations

import json
import logging
import random
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .agents import ClientAgent, CounselorAgent, Director
from .agents.common import chat_style, format_turns, modality_rules
from .agents.counselor import drop_unsupported
from .agents.guards import clamp_minimal, revision_problem, unsupported_quotes
from .critique import dialogue_stats, load_ref, revise_turn, run_fidelity, run_judge, stats_flags, summarize_for_judge
from .critique.judge import flags_brief
from .llm import LLMPool
from .persona import build_persona, idiolect_text
from .prompts import render
from .rag import KnowledgeBase
from .render import apply_typos, render_transcript
from .sampling import sample_case, sample_counselor
from .schema import CounselorProfile, Persona, Session, Turn

log = logging.getLogger(__name__)
_WRITE_LOCK = threading.Lock()
MODALITY_LABEL = {"phone": "电话录音转写", "text": "文字聊天记录", "face_to_face": "面谈录音转写", "video": "视频会谈转写"}


@dataclass
class RunConfig:
    scenario: str = "crisis_hotline"
    counselor_profile: str | None = None
    persona_critic: bool = True
    # 默认不修订、不回滚：实测逐句修订会让后一句"接不上"（成了最主要的破绽来源），回滚则让成本翻倍。
    # 评审只做一次，用来打分和筛选；需要时用 --polish 打开旧的"评审-修订-回滚"循环。
    max_rounds: int = 0               # 评审-修订轮数（0 = 只做最终评审）
    max_rollbacks: int = 0            # 轨迹问题最多回滚重演次数
    revise: bool = False              # 是否逐句修订被标记的话轮
    accept_p: float = 0.35            # 判别器认为"合成概率"低于此值即接受
    fidelity: bool = True
    summary_every: int = 16
    n_candidates: int = 3             # 每句话生成几个候选，按确定性扣分挑一个
    personas_from: str | None = None  # 复用某次运行的来访者画像（同 seed 对比时只改变对话生成这一环）
    resume: bool = False              # 从 out_dir/partial/ 里保存的断点继续（余额用完、网络中断之后）


MIN_TEXT_TYPO = 0.02

# ------------------------------------------------------------------ simulation
def _summarize(pool: LLMPool, previous: str, new_turns: list[Turn], labels: dict) -> str:
    return pool.chat("summarize", render("summarize", previous=previous or "（无）",
                                         new_turns=format_turns(new_turns, labels)), task="summarize").strip()


def simulate(persona: Persona, prof: CounselorProfile, pool: LLMPool, kb: KnowledgeBase, ref: dict, rng: random.Random,
             cfg: RunConfig, *, prefix: list[Turn] | None = None, correction: dict | None = None) -> tuple[list[Turn], Director]:
    sk = persona.skeleton
    labels = sk.speaker_labels
    client = ClientAgent(persona, pool, kb, ref, rng, n_candidates=cfg.n_candidates)
    couns = CounselorAgent(prof, sk.scenario, sk.modality, labels, sk.session.session_index, pool, kb, ref, rng,
                           n_candidates=cfg.n_candidates)
    director = Director(sk, rng)
    turns: list[Turn] = [t.model_copy(deep=True) for t in (prefix or [])]
    summary, summarized_upto = "", 0

    if client.prior_facts:   # 不是第一次咨询：咨询师的笔记里有前几次谈过的内容（断点续跑时也要有）
        couns.prior_notes = [f"前几次会谈里对方谈过：{f.content}" for f in client.prior_facts]
    if turns:  # 从断点恢复
        director.resume_from(turns)
        last_c = next((t for t in reversed(turns) if t.speaker == "client"), None)
        last_k = next((t for t in reversed(turns) if t.speaker == "counselor"), None)
        if last_c and "snap" in last_c.meta:
            client.restore(last_c.meta["snap"])
        if last_k and "snap" in last_k.meta:
            couns.restore(last_k.meta["snap"])
        if len(turns) > 12:
            summarized_upto = len(turns) - 8
            summary = _summarize(pool, "", turns[:summarized_upto], labels)

    try:
        _simulate_loop(turns, client, couns, director, persona, pool, rng, cfg, correction, summary, summarized_upto)
    except Exception as e:
        e.partial_turns = turns   # 让上层保存断点：已经花钱生成的话轮不丢
        raise
    return turns, director


def _simulate_loop(turns, client, couns, director, persona, pool, rng, cfg, correction, summary, summarized_upto) -> None:
    sk = persona.skeleton
    labels = sk.speaker_labels
    speaker = ("counselor" if turns[-1].speaker == "client" else "client") if turns else director.first_speaker
    corr_left = (correction or {}).get("turns", 0)
    double, couns_note = False, ""
    typo_rate = float((persona.idiolect or {}).get("typo_rate", 0) or 0)
    if sk.modality == "text":
        typo_rate = max(typo_rate, MIN_TEXT_TYPO)   # 71 轮一个错字都没有，本身就是破绽
    while len(turns) < 400:
        if len(turns) - summarized_upto > cfg.summary_every:
            summary = _summarize(pool, summary, turns[summarized_upto: len(turns) - 8], labels)
            summarized_upto = len(turns) - 8
        corr = ""
        if corr_left > 0:
            corr = (correction or {}).get(speaker, "")
            corr_left -= 1
        if speaker == "client":
            note = "\n".join(x for x in (director.client_note(double), corr) if x)
            text, meta = client.step(turns, summary, note, director.scene("client"))
            meta["double_text"] = double
            if sk.modality == "text" and _is_silence(text, meta):
                # 文字聊天里的沉默是"好几分钟没回"，不是发一个省略号
                gap = rng.uniform(60, 240)
                director.elapsed += gap
                director.log.append(f"client_turn {director.client_turns + 1}: 没有回复（{int(gap)} 秒）")
                couns_note = f"对方已经大约 {max(1, int(gap // 60))} 分钟没有回复了。"
                if director.after_client(meta):
                    break
                double, speaker = False, "counselor"
                continue
            if sk.modality == "text":
                meta["pre_typo"] = text
                # 错字是扎堆的（打得急、情绪上来时），不是每条均匀一个（Claude 评审：错字分布得太均匀）
                burst = 0.0 if rng.random() < 0.5 else rng.expovariate(0.5)
                text = apply_typos(chat_style(text, rng), typo_rate * burst, rng)
            meta.update(director_note=note, snap=client.snapshot())
            t = Turn(idx=len(turns) + 1, speaker="client", text=text, meta=meta)
            director.advance_time(t, sk.modality)
            turns.append(t)
            if sk.modality != "text":
                _interleave(turns, rng, sk.modality, couns)
            if director.after_client(meta, meta.get("pre_typo") or text):
                break
            double = director.wants_double_text() and not double
            speaker = "client" if double else "counselor"
        else:
            note = "\n".join(x for x in (director.counselor_note(len(turns), couns.risk, turns[-1] if turns else None),
                                          couns_note, corr) if x)
            couns_note = ""
            text, meta = couns.step(turns, summary, note, director.scene("counselor"), closing=director.counselor_closing)
            if sk.modality == "text":
                text = chat_style(text, rng)
            meta.update(director_note=note, snap=couns.snapshot())
            t = Turn(idx=len(turns) + 1, speaker="counselor", text=text, meta=meta)
            director.advance_time(t, sk.modality)
            turns.append(t)
            if director.after_counselor(meta):
                break
            speaker = "client"


# 电话/面谈里咨询师的插话：不经过 LLM，只是把来访者的一段话拆开，中间插一声。
# Claude 评审（子 agent 试跑和 v7）：接线员几乎没有单独的「嗯」（2–4%）；双方严格一来一回；沉默 34 秒接线员一声不吭。
BACKCHANNEL = ["嗯", "嗯。", "嗯嗯", "嗯……", "对", "嗯，对", "哦", "嗯，你说", "嗯，然后呢"]
CHECK_IN = {"phone": ["喂？", "喂，还在吗？", "……还在吗？", "嗯……我在，不着急。", "喂？听得到吗？", "我还在，你慢慢说。", "嗯？"],
            "face": ["嗯……", "嗯……不着急。", "没关系，慢慢来。", "想到什么都可以说。", "……"]}
BACKCHANNEL_P = {"phone": 0.35, "face_to_face": 0.2, "video": 0.25}
_CUT = re.compile(r"[。！？!?]|…+")


def _interleave(turns: list[Turn], rng: random.Random, modality: str, couns) -> None:
    t = turns[-1]
    text, sil = t.text, t.meta.get("silence_sec") or 0
    m = re.match(r"^\[沉默[^\]]*\]\s*", text)
    if m and sil >= 20 and len(text) - m.end() >= 2:
        p1, p2 = text[:m.end()].strip(), text[m.end():].strip()
        mid, move = rng.choice(CHECK_IN["phone" if modality == "phone" else "face"]), "等对方回复"
    elif len(text) >= 50 and rng.random() < BACKCHANNEL_P.get(modality, 0):
        cuts = [x.end() for x in _CUT.finditer(text) if 0.3 * len(text) <= x.end() <= 0.75 * len(text)
                and len(text) - x.end() >= 8]
        if not cuts:
            return
        i = rng.choice(cuts)
        p1, p2 = text[:i].strip(), text[i:].strip()
        mid, move = rng.choice(BACKCHANNEL), "最小鼓励"
    else:
        return
    t0 = t.t_start or 0.0
    first = t.model_copy(update={"text": p1})
    t_mid = t0 + len(p1) / 4.0 + (sil if m else 0) + rng.uniform(0.3, 1.5)
    k = Turn(idx=t.idx + 1, speaker="counselor", text=mid, t_start=round(t_mid, 1),
             meta={"move": move, "sampled_move": move, "inserted": True, "snap": couns.snapshot()})
    rest_meta = {key: t.meta[key] for key in ("state", "disclosed", "snap") if key in t.meta}
    rest_meta["continuation_of"] = t.idx
    second = Turn(idx=t.idx + 2, speaker="client", text=p2, t_start=round(t_mid + rng.uniform(0.5, 2), 1), meta=rest_meta)
    turns[-1:] = [first, k, second]


def _is_silence(text: str, meta: dict) -> bool:
    action = (meta.get("plan") or {}).get("action")
    return action == "沉默" or bool(re.fullmatch(r"[\s.。…·]*|\[沉默[^\]]*\]", text.strip()))


# ------------------------------------------------------------------ critique loop
def critique(turns: list[Turn], persona: Persona, prof: CounselorProfile, pool: LLMPool, ref: dict, cfg: RunConfig,
             ended_by: str) -> dict:
    sk = persona.skeleton
    st = dialogue_stats(turns)
    sflags = stats_flags(st, ref, sk.modality)
    transcript = render_transcript(turns, sk.speaker_labels, sk.modality, ended_by=ended_by)
    # 评审失败不应让已经生成好的对话作废：记录错误，按"未评审"处理
    try:
        judge = run_judge(pool, transcript, len(turns), sk.scenario_label, MODALITY_LABEL.get(sk.modality, sk.modality),
                          summarize_for_judge(st, sflags, ref))
    except Exception as e:  # noqa: BLE001
        log.warning("[%s] 督导判别失败：%s", sk.case_id, str(e)[:200])
        judge = {"p_synthetic": 1.0, "flags": [], "overall": f"判别失败：{str(e)[:120]}", "error": True}
    fid = {"flags": []}
    if cfg.fidelity:
        try:
            fid = run_fidelity(pool, persona, prof, transcript, len(turns))
        except Exception as e:  # noqa: BLE001
            log.warning("[%s] 一致性审核失败：%s", sk.case_id, str(e)[:200])
            fid = {"flags": [], "notes": f"审核失败：{str(e)[:120]}", "error": True}
    return {"stats": st, "stats_flags": sflags, "judge": judge, "fidelity": fid,
            "flags": sflags + judge["flags"] + fid["flags"]}


def _speaker_desc(turn: Turn, persona: Persona, prof: CounselorProfile) -> tuple[str, object]:
    if turn.speaker == "client":
        d = persona.skeleton.demographics
        return (f"{persona.skeleton.speaker_labels['client']}，{d.age}岁{d.gender}，{d.region}{d.urbanicity}，{d.education}，{d.occupation}",
                idiolect_text(persona))
    return prof.label, {"口头禅": prof.catchphrases, "习惯": prof.habits}


def revise_local(turns: list[Turn], flags: list[dict], persona: Persona, prof: CounselorProfile, pool: LLMPool) -> list[int]:
    sk = persona.skeleton
    by_turn: dict[int, list[dict]] = {}
    for f in flags:
        if f["scope"] == "local":
            for i in f["turn_ids"]:
                by_turn.setdefault(i, []).append(f)
    changed = []
    for idx in sorted(by_turn):
        t = turns[idx - 1]
        desc, style = _speaker_desc(t, persona, prof)
        try:
            new = revise_turn(pool, turns, idx, by_turn[idx], sk.speaker_labels, desc, style,
                              modality_rules(sk.modality, t.speaker, persona.idiolect)).strip()
        except Exception as e:  # noqa: BLE001  修订失败只影响这一句，不让整个案例作废
            log.warning("[%s] 第 %d 轮修订失败：%s", sk.case_id, idx, str(e)[:200])
            continue
        if new and t.speaker == "counselor":
            # 修订最容易引入"全知"：只允许引用这一轮之前来访者真的说过的话
            said = [x.text for x in turns[: idx - 1] if x.speaker == "client"]
            if unsupported_quotes(new, said):
                new = drop_unsupported(new, said)
        if new:
            new = clamp_minimal(new, int(t.meta.get("target_len") or 99))
            why = revision_problem(turns, idx, new)
            if why:  # 改坏了上下文就不改：一句不够好的原话，好过一段接不上的对话
                t.meta.setdefault("revisions_rejected", []).append({"after": new, "why": why})
                log.info("修订被拒（第 %d 轮）：%s", idx, why)
                continue
        if new and new != t.text:
            t.meta.setdefault("revisions", []).append({"before": t.text, "flags": [f["tell_id"] for f in by_turn[idx]]})
            t.text = new
            changed.append(idx)
    return changed


def _correction_from(flags: list[dict]) -> dict:
    def join(fs):
        return "；".join(dict.fromkeys(f["fix_hint"] for f in fs if f["fix_hint"]))[:400]
    # 一致性审核看过人设，它的提示里有来访者没说出口的事——不能给咨询师看（信息不对称）
    blind = [f for f in flags if f.get("source") != "fidelity"]
    out = {"turns": 8, "client": f"（督导提醒：之前的走向不够真实——{join(flags)}。接下来按这个人真实的样子来。）"}
    if blind:
        out["counselor"] = f"（督导提醒：{join(blind)}）"
    return out


# ------------------------------------------------------------------ case runner
def _reuse_persona(src: str | None, case_id: str, sk) -> Persona | None:
    """读取之前运行保存的画像。骨架用这次重新抽样的（存档里的事件已被标记为发生过）。"""
    if not src:
        return None
    f = Path(src) / "personas" / f"{case_id}.json"
    if not f.exists():
        logging.getLogger(__name__).warning("没有找到可复用的画像 %s，重新生成", f)
        return None
    p = Persona.model_validate_json(f.read_text(encoding="utf-8"))
    p.skeleton = sk
    return p


def run_case(case_id: str, seed: int, pool: LLMPool, kb: KnowledgeBase, out_dir: Path, cfg: RunConfig) -> dict:
    t0 = time.time()
    rng = random.Random(seed)
    ref = load_ref()
    sk = sample_case(cfg.scenario, rng, case_id, seed)
    prof = sample_counselor(cfg.scenario, rng, cfg.counselor_profile)
    ckpt = out_dir / "partial" / f"{case_id}.json"
    saved = json.loads(ckpt.read_text(encoding="utf-8")) if cfg.resume and ckpt.exists() else None
    if saved:
        persona = Persona.model_validate(saved["persona"])
        persona.skeleton = sk
        log.info("[%s] 从断点继续：已有 %d 轮%s", case_id, len(saved["turns"]), "（对话已完成，只差评审）" if saved.get("done") else "")
    else:
        persona = _reuse_persona(cfg.personas_from, case_id, sk) or build_persona(sk, pool, kb, critic=cfg.persona_critic)
        _save_ckpt(ckpt, persona, [])          # 画像用的是推理模型，最贵的一步，先存下来

    prefix = [Turn.model_validate(t) for t in saved["turns"]] if saved else None
    if saved and saved.get("done"):
        turns, ended_by, director_log = prefix, saved.get("ended_by", ""), saved.get("director_log", [])
    else:
        try:
            turns, director = simulate(persona, prof, pool, kb, ref, rng, cfg, prefix=prefix)
        except Exception as e:
            _save_ckpt(ckpt, persona, getattr(e, "partial_turns", prefix or []))
            raise
        ended_by, director_log = director.ended_by, list(director.log)
        _save_ckpt(ckpt, persona, turns, done=True, ended_by=ended_by, director_log=director_log)
    pool.event("sim_done")
    rounds, rollbacks = [], 0
    for r in range(cfg.max_rounds):
        c = critique(turns, persona, prof, pool, ref, cfg, ended_by)
        rounds.append({"round": r, "p_synthetic": c["judge"]["p_synthetic"], "verdict": c["judge"].get("verdict"),
                       "p_corrected": c["judge"].get("p_corrected"), "overall": c["judge"]["overall"],
                       "fidelity_score": c["fidelity"].get("score"), "flags": c["flags"], "stats": c["stats"]})
        local = [f for f in c["flags"] if f["scope"] == "local" and f["turn_ids"]]
        traj = [f for f in c["flags"] if f["scope"] == "trajectory" and f["turn_ids"]]
        if c["judge"]["p_synthetic"] <= cfg.accept_p and not local and not traj:
            break
        if traj and rollbacks < cfg.max_rollbacks:
            k = min(min(f["turn_ids"]) for f in traj)
            k = max(2, k)
            log.info("[%s] 第 %d 轮：从话轮 %d 回滚重演（%s）", case_id, r, k, flags_brief(traj))
            turns, director = simulate(persona, prof, pool, kb, ref, rng, cfg, prefix=turns[: k - 1], correction=_correction_from(traj))
            ended_by = director.ended_by
            director_log += [f"rollback@{k}"] + director.log
            rollbacks += 1
            continue
        if not cfg.revise:
            break
        changed = revise_local(turns, local, persona, prof, pool)
        rounds[-1]["revised_turns"] = changed
    final = critique(turns, persona, prof, pool, ref, cfg, ended_by)

    sess = Session(case_id=case_id, scenario=sk.scenario, modality=sk.modality, counselor_profile_id=prof.id, turns=turns,
                   ended_by=ended_by, director_log=director_log, critique_rounds=rounds)
    record = export_record(sess, persona, prof, final, time.time() - t0)
    _write_case(out_dir, sess, persona, record)
    ckpt.unlink(missing_ok=True)
    return record


def _save_ckpt(path: Path, persona: Persona, turns: list[Turn], **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"persona": persona.model_dump(mode="json"), "turns": [t.model_dump(mode="json") for t in turns], **extra}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def completed_ids(out_dir: Path) -> set[str]:
    p = out_dir / "dialogues.jsonl"
    if not p.exists():
        return set()
    return {json.loads(line)["id"] for line in p.open(encoding="utf-8") if line.strip()}


def export_record(sess: Session, persona: Persona, prof: CounselorProfile, final: dict, seconds: float) -> dict:
    sk = persona.skeleton
    turns_out = []
    for t in sess.turns:
        plan = t.meta.get("plan", {})
        ann = {"director_note": t.meta.get("director_note") or None}
        if t.meta.get("candidates"):
            ann["candidates"] = t.meta["candidates"]
        if t.speaker == "client":
            ann.update(uptake=plan.get("uptake"), double_text=t.meta.get("double_text") or None, action=plan.get("action"), perception=plan.get("perception"), state=t.meta.get("state"),
                       revealed=plan.get("reveal_fact_ids"), explicitness=plan.get("explicitness"))
        else:
            ann.update(move=t.meta.get("move"), sampled_move=t.meta.get("sampled_move"), intent=plan.get("intent"),
                       noticed=plan.get("noticed"), injected_error=t.meta.get("injected_error"),
                       risk_checklist=t.meta.get("risk_checklist"))
        if t.meta.get("revisions"):
            ann["revisions"] = t.meta["revisions"]
        turns_out.append({"idx": t.idx, "speaker": t.speaker, "role_label": sk.speaker_labels[t.speaker], "text": t.text,
                          "t_start": t.t_start, "msg_t": t.meta.get("msg_t"), "silence_sec": t.meta.get("silence_sec"),
                          "annotations": ann})
    return {
        "id": sess.case_id, "synthetic": True, "generator": "dialogsim/0.1.0",
        "scenario": sk.scenario, "modality": sk.modality, "speaker_labels": sk.speaker_labels,
        "ended_by": sess.ended_by, "ending_type": sk.session.ending_type,
        "case": {"skeleton": sk.model_dump(), "facts": [f.model_dump() for f in persona.facts],
                 "formulation": persona.formulation, "self_narrative": persona.self_narrative},
        "counselor_profile": prof.id,
        "director_log": sess.director_log,
        "turns": turns_out,
        "quality": {"p_synthetic": final["judge"]["p_synthetic"], "judge_verdict": final["judge"].get("verdict"),
                    "p_corrected": final["judge"].get("p_corrected"), "judge_overall": final["judge"]["overall"],
                    "fidelity_score": final["fidelity"].get("score"), "remaining_flags": final["flags"],
                    "stats": final["stats"], "rounds": len(sess.critique_rounds)},
        "seconds": round(seconds, 1),
    }


def _write_case(out_dir: Path, sess: Session, persona: Persona, record: dict) -> None:
    sk = persona.skeleton
    (out_dir / "personas").mkdir(parents=True, exist_ok=True)
    (out_dir / "transcripts").mkdir(parents=True, exist_ok=True)
    (out_dir / "sessions").mkdir(parents=True, exist_ok=True)
    (out_dir / "personas" / f"{sess.case_id}.json").write_text(persona.model_dump_json(indent=1), encoding="utf-8")
    (out_dir / "sessions" / f"{sess.case_id}.json").write_text(sess.model_dump_json(indent=1), encoding="utf-8")
    (out_dir / "transcripts" / f"{sess.case_id}.txt").write_text(
        render_transcript(sess.turns, sk.speaker_labels, sk.modality, ended_by=sess.ended_by), encoding="utf-8")
    with _WRITE_LOCK, open(out_dir / "dialogues.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
