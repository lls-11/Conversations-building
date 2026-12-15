"""评估工具：参照语料校准、数据集层面报告（L6）、专家盲测（真实 vs 合成）。

最终目标"不被资深督导识别"只能用盲测来度量：
  把真实稿与合成稿用同一格式渲染、打乱、隐藏来源，请专家逐份判断"真实/合成"并给出把握度和理由。
  成功的标准不是"某一份没被认出"，而是：专家整体判别准确率与 50% 没有统计学差异（并报告置信区间）。
"""
from __future__ import annotations

import csv
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path

from .critique.stats import REF_PATH, _speaker_stats, tell_hits
from .render import render_transcript
from .schema import Turn


def _load_jsonl(paths: list[str | Path]) -> list[dict]:
    out = []
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
    return out


def _turns(d: dict) -> list[Turn]:
    return [Turn(idx=i + 1, speaker=t["speaker"], text=t["text"], t_start=t.get("t_start", 0) or 0,
                 meta={"silence_sec": t.get("silence_sec")} if t.get("silence_sec") else {})
            for i, t in enumerate(d["turns"])]


# ------------------------------------------------------------------ calibrate
def calibrate(real_paths: list[str | Path], out: Path = REF_PATH) -> dict:
    """从真实转录稿统计参照分布，写入 configs/reference_stats.json。"""
    dialogs = _load_jsonl(real_paths)
    sides = {"client": [], "counselor": []}
    all_turns: list[Turn] = []
    for d in dialogs:
        ts = _turns(d)
        all_turns += ts
        for t in ts:
            sides[t.speaker].append(t.text)
    ref = {"calibrated": True, "n_dialogues": len(dialogs)}
    for side, texts in sides.items():
        s = _speaker_stats(texts)
        ref[side] = {k: s[k] for k in ("len_median", "len_sigma", "len_cv", "minimal_ratio", "question_ratio", "disfluency_per_100")}
    ref["tell_per_1k"] = {k: v["per_1k"] for k, v in tell_hits(all_turns).items()}
    ref["turns_per_dialogue_median"] = statistics.median(len(d["turns"]) for d in dialogs) if dialogs else 0
    out.write_text(json.dumps(ref, ensure_ascii=False, indent=1), encoding="utf-8")
    return ref


# ------------------------------------------------------------------ dataset report (L6)
def _ngrams(s: str, n: int = 3) -> set[str]:
    return {s[i: i + n] for i in range(max(0, len(s) - n + 1))}


def dataset_report(paths: list[str | Path]) -> dict:
    ds = _load_jsonl(paths)
    if not ds:
        return {}
    openers = ["".join(t["text"] for t in d["turns"][:3]) for d in ds]
    sims = []
    for i in range(len(openers)):
        for j in range(i + 1, len(openers)):
            a, b = _ngrams(openers[i]), _ngrams(openers[j])
            if a and b:
                sims.append(len(a & b) / len(a | b))
    client_voice = [_ngrams("".join(t["text"] for t in d["turns"] if t["speaker"] == "client"), 2) for d in ds]
    vs = []
    for i in range(len(client_voice)):
        for j in range(i + 1, len(client_voice)):
            a, b = client_voice[i], client_voice[j]
            if a and b:
                vs.append(len(a & b) / len(a | b))
    actions = Counter(t["annotations"].get("action") for d in ds for t in d["turns"] if t["speaker"] == "client")
    errors = Counter(t["annotations"].get("injected_error") for d in ds for t in d["turns"]
                     if t["speaker"] == "counselor" and t["annotations"].get("injected_error"))
    ps = [d["quality"]["p_synthetic"] for d in ds if d.get("quality")]
    return {
        "n": len(ds),
        "opener_jaccard_mean": round(statistics.mean(sims), 3) if sims else None,          # T601
        "client_voice_jaccard_mean": round(statistics.mean(vs), 3) if vs else None,        # T604
        "risk_levels": Counter(d["case"]["skeleton"]["risk"]["level"] for d in ds),         # T602
        "ending_types": Counter(d["ending_type"] for d in ds),                              # T603
        "ended_by": Counter(d["ended_by"] for d in ds),
        "modalities": Counter(d["modality"] for d in ds),
        "client_actions": dict(actions.most_common()),
        "counselor_injected_errors": dict(errors.most_common()),
        "judge_p_synthetic_mean": round(statistics.mean(ps), 3) if ps else None,
    }


# ------------------------------------------------------------------ blind test
def make_blind_packet(real_paths: list[str], synth_paths: list[str], out_dir: Path, n_each: int = 10, seed: int = 0,
                      labels: dict | None = None) -> Path:
    """生成盲测包：同一渲染格式、去掉所有元数据、随机编号。answer_key.csv 不要发给评审专家。"""
    rng = random.Random(seed)
    real = _load_jsonl(real_paths)
    synth = _load_jsonl(synth_paths)
    rng.shuffle(real)
    rng.shuffle(synth)
    items = [("real", d) for d in real[:n_each]] + [("synthetic", d) for d in synth[:n_each]]
    rng.shuffle(items)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "packet").mkdir(exist_ok=True)
    key_rows = []
    for k, (src, d) in enumerate(items, 1):
        lab = labels or d.get("speaker_labels") or ({"client": "来电者", "counselor": "接线员"}
                                                    if d.get("scenario") == "crisis_hotline" else {"client": "来访者", "counselor": "咨询师"})
        text = render_transcript(_turns(d), lab, d.get("modality", "phone"), numbered=False,
                                 ended_by=d.get("ended_by", ""), clock_start_min=rng.randint(0, 1439))
        item_id = f"S{k:03d}"
        (out_dir / "packet" / f"{item_id}.txt").write_text(text, encoding="utf-8")
        key_rows.append({"item_id": item_id, "source": src, "orig_id": d.get("id", "")})
    with open(out_dir / "answer_key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "source", "orig_id"])
        w.writeheader()
        w.writerows(key_rows)
    with open(out_dir / "rating_sheet.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["rater_id", "item_id", "judgment(real/synthetic)", "confidence(50-100)", "cues(让你做出判断的具体线索)"])
        for r in key_rows:
            w.writerow(["", r["item_id"], "", "", ""])
    (out_dir / "INSTRUCTIONS.md").write_text(
        "# 盲测说明\n\n本包中混有真实会谈转写稿和合成转写稿，比例不告知。请逐份阅读后在 rating_sheet.csv 中填写：\n"
        "- judgment：real 或 synthetic\n- confidence：50（完全猜）到 100（完全确定）\n"
        "- cues：让你做判断的具体线索（指出哪一句、为什么）。这些线索会被整理进伪造痕迹目录，用于改进生成。\n",
        encoding="utf-8")
    return out_dir


def _binom_two_sided_p(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    pmf = [math.comb(n, i) / 2**n for i in range(n + 1)]
    obs = pmf[k]
    return min(1.0, sum(p for p in pmf if p <= obs + 1e-12))


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def _auc(scores_pos: list[float], scores_neg: list[float]) -> float | None:
    if not scores_pos or not scores_neg:
        return None
    wins = sum((1.0 if p > q else 0.5 if p == q else 0.0) for p in scores_pos for q in scores_neg)
    return round(wins / (len(scores_pos) * len(scores_neg)), 3)


def score_blind_test(key_csv: str | Path, ratings_csvs: list[str | Path]) -> dict:
    key = {r["item_id"]: r["source"] for r in csv.DictReader(open(key_csv, encoding="utf-8"))}
    rows = []
    for p in ratings_csvs:
        with open(p, encoding="utf-8-sig") as f:
            for r in csv.reader(f):
                if not r or r[0] == "rater_id" or len(r) < 3 or not r[2].strip():
                    continue
                rows.append({"rater": r[0], "item": r[1], "judg": r[2].strip().lower(),
                             "conf": float(r[3]) if len(r) > 3 and r[3].strip() else 75.0, "cues": r[4] if len(r) > 4 else ""})
    correct = sum(1 for r in rows if r["judg"] == key.get(r["item"]))
    n = len(rows)
    # 把（判断, 把握度）转成"认为是合成"的分数，用于 AUC
    def s(r):
        c = r["conf"] / 100
        return c if r["judg"] == "synthetic" else 1 - c
    auc = _auc([s(r) for r in rows if key.get(r["item"]) == "synthetic"], [s(r) for r in rows if key.get(r["item"]) == "real"])
    per_rater = {}
    for rater in sorted({r["rater"] for r in rows}):
        rr = [r for r in rows if r["rater"] == rater]
        k = sum(1 for r in rr if r["judg"] == key.get(r["item"]))
        per_rater[rater] = {"n": len(rr), "accuracy": round(k / len(rr), 3), "p_vs_chance": round(_binom_two_sided_p(k, len(rr)), 4)}
    cues = [r["cues"] for r in rows if r["cues"] and key.get(r["item"]) == "synthetic" and r["judg"] == "synthetic"]
    return {
        "n_ratings": n, "accuracy": round(correct / n, 3) if n else None, "accuracy_95ci": _wilson(correct, n),
        "p_vs_chance": round(_binom_two_sided_p(correct, n), 4), "auc": auc, "per_rater": per_rater,
        "cues_on_correctly_detected_synthetic": cues,
        "note": "目标：accuracy 的置信区间覆盖 0.5 且 AUC≈0.5。注意：ratings 不独立（同一评审、同一份稿），正式分析建议用混合效应模型。",
    }
