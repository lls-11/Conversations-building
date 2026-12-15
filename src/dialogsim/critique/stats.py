"""确定性统计检查：便宜、可复现，用来约束 LLM 判别器看不准的"分布层面"破绽。

没有真实参照语料时使用 DEFAULT_REF（占位值，未校准）。跑过 `dialogsim calibrate` 后，
会从 configs/reference_stats.json 读取真实语料的统计量。
"""
from __future__ import annotations

import json
import math
import re
import statistics
from functools import lru_cache
from pathlib import Path

import yaml

from ..schema import Turn

ROOT = Path(__file__).resolve().parents[3]
REF_PATH = ROOT / "configs" / "reference_stats.json"

DEFAULT_REF = {
    "calibrated": False,
    "client": {"len_median": 30, "len_sigma": 0.95, "len_cv": 1.0, "minimal_ratio": 0.15, "disfluency_per_100": 2.5},
    "counselor": {"len_median": 20, "len_sigma": 0.85, "len_cv": 0.9, "minimal_ratio": 0.2, "question_ratio": 0.45,
                  "disfluency_per_100": 1.5},
    "tell_per_1k": {},
}

_FILLERS = re.compile(r"嗯|啊|呃|额|哦|唉|就是|那个|然后|怎么说呢|反正|……|\.\.\.")
_QUESTION = re.compile(r"[？?]|吗[。！!]?$|呢[。！!]?$")
_MARKER = re.compile(r"\[[^\]]{1,12}\]")


@lru_cache(maxsize=1)
def load_tells() -> list[dict]:
    with open(ROOT / "knowledge" / "tells" / "ai_tells_zh.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["tells"]


def load_ref() -> dict:
    if REF_PATH.exists():
        return json.loads(REF_PATH.read_text(encoding="utf-8"))
    return DEFAULT_REF


def _spearman(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 4 or len(set(ys)) < 2:
        return 0.0

    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for pos, i in enumerate(order):
            r[i] = pos
        return r

    rx, ry = rank(xs), rank(ys)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0


def _speaker_stats(texts: list[str]) -> dict:
    if not texts:
        return {}
    lens = [max(1, len(_MARKER.sub("", t).strip())) for t in texts]
    total = sum(lens)
    logs = [math.log(x) for x in lens]
    return {
        "n": len(texts),
        "len_mean": round(statistics.mean(lens), 1),
        "len_median": statistics.median(lens),
        "len_cv": round(statistics.pstdev(lens) / statistics.mean(lens), 3),
        "len_sigma": round(statistics.pstdev(logs), 3),
        "minimal_ratio": round(sum(1 for x in lens if x <= 5) / len(lens), 3),
        "question_ratio": round(sum(1 for t in texts if _QUESTION.search(t.strip())) / len(texts), 3),
        "disfluency_per_100": round(100 * sum(len(_FILLERS.findall(t)) for t in texts) / total, 2),
        "marker_per_turn": round(sum(len(_MARKER.findall(t)) for t in texts) / len(texts), 3),
    }


def tell_hits(turns: list[Turn]) -> dict[str, dict]:
    """对有 patterns 的 tell 做正则检测：返回 {tell_id: {"count", "per_1k", "turn_ids"}}。"""
    out = {}
    for tell in load_tells():
        pats = tell.get("patterns")
        if not pats:
            continue
        spk = tell.get("speaker", "both")
        rel = [t for t in turns if spk == "both" or t.speaker == spk]
        chars = sum(len(t.text) for t in rel) or 1
        ids, cnt = [], 0
        for t in rel:
            c = sum(len(re.findall(p, t.text)) for p in pats)
            if c:
                cnt += c
                ids.append(t.idx)
        out[tell["id"]] = {"count": cnt, "per_1k": round(1000 * cnt / chars, 2), "turn_ids": ids,
                           "max_per_1k": tell.get("max_per_1k", 1.0), "name": tell["name"], "level": tell["level"]}
    return out


def dialogue_stats(turns: list[Turn]) -> dict:
    client = [t.text for t in turns if t.speaker == "client"]
    couns = [t.text for t in turns if t.speaker == "counselor"]
    out = {"n_turns": len(turns), "client": _speaker_stats(client), "counselor": _speaker_stats(couns),
           "tells": tell_hits(turns)}
    # 情绪轨迹：无望感是否单调下降（"线性好转"）
    traj = [(t.idx, t.meta.get("state", {}).get("hopelessness")) for t in turns if t.speaker == "client"]
    traj = [(i, v) for i, v in traj if isinstance(v, (int, float))]
    if traj:
        xs, ys = [i for i, _ in traj], [v for _, v in traj]
        out["hopelessness_rho"] = round(_spearman(xs, ys), 3)
        out["max_step_change"] = max((abs(b - a) for a, b in zip(ys, ys[1:])), default=0)
    # 咨询师开场雷同（公式化）：前 4 个字重复
    heads = [t.text[:4] for t in turns if t.speaker == "counselor" and len(t.text) > 8]
    out["counselor_opener_repeat"] = round(1 - len(set(heads)) / len(heads), 3) if heads else 0.0
    return out


def stats_flags(st: dict, ref: dict, modality: str) -> list[dict]:
    """把统计偏离转成与判别器同格式的 flag。scope=local 的会进入逐句修订；global 只进报告与判别器上下文。"""
    flags = []
    for tid, h in st["tells"].items():
        if h["count"] and h["per_1k"] > h["max_per_1k"]:
            flags.append({"turn_ids": h["turn_ids"], "tell_id": tid, "level": h["level"], "scope": "local", "source": "stats",
                          "evidence": f"{h['name']}：每千字 {h['per_1k']} 次（阈值 {h['max_per_1k']}）",
                          "fix_hint": "改成该说话人自己的口语说法，去掉模板句"})
    c, k = st.get("client", {}), st.get("counselor", {})
    rc, rk = ref["client"], ref["counselor"]
    if c and c["n"] >= 8 and c["len_sigma"] < rc["len_sigma"] * 0.6:
        flags.append({"turn_ids": [], "tell_id": "T203", "level": "L2", "scope": "global", "source": "stats",
                      "evidence": f"来访者话轮长度离散度 {c['len_sigma']}，参照 {rc['len_sigma']}", "fix_hint": "长短更悬殊"})
    if k and k["n"] >= 8 and k["len_sigma"] < rk["len_sigma"] * 0.6:
        flags.append({"turn_ids": [], "tell_id": "T203", "level": "L2", "scope": "global", "source": "stats",
                      "evidence": f"咨询师话轮长度离散度 {k['len_sigma']}，参照 {rk['len_sigma']}", "fix_hint": "多一些极短回应"})
    if k and k["n"] >= 8 and k["question_ratio"] > rk["question_ratio"] + 0.25:
        flags.append({"turn_ids": [], "tell_id": "T205", "level": "L2", "scope": "global", "source": "stats",
                      "evidence": f"咨询师提问比例 {k['question_ratio']}，参照 {rk['question_ratio']}", "fix_hint": "减少提问"})
    if modality != "text" and c and c["n"] >= 8 and c["disfluency_per_100"] < rc["disfluency_per_100"] * 0.4:
        flags.append({"turn_ids": [], "tell_id": "T106", "level": "L1", "scope": "global", "source": "stats",
                      "evidence": f"来访者口语特征密度 {c['disfluency_per_100']}/百字，参照 {rc['disfluency_per_100']}",
                      "fix_hint": "增加语气词、停顿、重复、自我修正"})
    if st.get("hopelessness_rho", 0) < -0.85:
        flags.append({"turn_ids": [], "tell_id": "T301", "level": "L3", "scope": "global", "source": "stats",
                      "evidence": f"无望感随话轮几乎单调下降（rho={st['hopelessness_rho']}）", "fix_hint": "情绪应有反复"})
    if st.get("counselor_opener_repeat", 0) > 0.35:
        flags.append({"turn_ids": [], "tell_id": "T202", "level": "L2", "scope": "global", "source": "stats",
                      "evidence": f"咨询师话轮开头重复率 {st['counselor_opener_repeat']}", "fix_hint": "开头多样化"})
    return flags


def summarize_for_judge(st: dict, flags: list[dict], ref: dict) -> str:
    lines = [f"参照语料：{'已用真实语料校准' if ref.get('calibrated') else '未校准（默认值，仅供参考）'}"]
    for side in ("client", "counselor"):
        s = st.get(side) or {}
        if s:
            lines.append(f"{side}: 话轮数 {s['n']}，长度中位数 {s['len_median']}（参照 {ref[side]['len_median']}），"
                         f"对数长度标准差 {s['len_sigma']}（参照 {ref[side]['len_sigma']}），极短话轮占比 {s['minimal_ratio']}，"
                         f"提问占比 {s['question_ratio']}，口语特征 {s['disfluency_per_100']}/百字")
    for f in flags:
        lines.append(f"- [{f['tell_id']}] {f['evidence']}")
    return "\n".join(lines)
