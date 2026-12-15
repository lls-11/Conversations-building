"""按版本统计几类确定性可数的破绽，用来和判别器的结论互相印证。

用法：python scripts/tell_tally.py output/v4_crisis output/v4_counsel -- output/v5_crisis output/v5_counsel
（用 -- 分隔不同版本；每组目录合并成一列）
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from dialogsim.agents.guards import META_COMMENT, _norm, enumeration_items, misattributed_quote

MINI = re.compile(r"^[\s\[\]沉默0-9秒…。，、嗯哦啊对是好吧呃唉]*$")


def is_minimal(t: str) -> bool:
    return len(_norm(re.sub(r"\[[^\]]*\]", "", t))) <= 3 or bool(MINI.match(t))


def tally(dirs: list[str]) -> dict:
    out = {"cases": 0, "turns": 0, "couns_minimal": 0, "couns_n": 0, "client_minimal": 0, "client_n": 0,
           "minimal_pairs": 0, "client_meta": 0, "couns_enum": 0, "couns_repeat7": 0, "misattrib": 0,
           "couns_fragment": 0, "last_counselor_minimal": 0}
    for d in dirs:
        f = Path(d) / "dialogues.jsonl"
        if not f.exists():
            continue
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            ts = r["turns"]
            out["cases"] += 1
            out["turns"] += len(ts)
            own_c, own_k = [], []
            for i, t in enumerate(ts):
                txt = t["text"]
                if t["speaker"] == "counselor":
                    out["couns_n"] += 1
                    out["couns_minimal"] += is_minimal(txt)
                    out["couns_enum"] += enumeration_items(txt) >= 3
                    s, prev = _norm(txt), _norm("".join(own_c))
                    out["couns_repeat7"] += any(s[j:j + 7] in prev for j in range(max(0, len(s) - 6)))
                    out["misattrib"] += bool(misattributed_quote(txt, own_c, own_k))
                    # 半截话：没有句末标点、以虚词/方位词结尾
                    out["couns_fragment"] += bool(re.search(r"(里|的时候|听起来|那个|就是|然后|因为)$", txt.strip()))
                    own_c.append(txt)
                else:
                    out["client_n"] += 1
                    out["client_minimal"] += is_minimal(txt)
                    out["client_meta"] += bool(META_COMMENT.search(txt))
                    own_k.append(txt)
                if i and is_minimal(txt) and is_minimal(ts[i - 1]["text"]):
                    out["minimal_pairs"] += 1
            last_c = next((t["text"] for t in reversed(ts) if t["speaker"] == "counselor"), "")
            out["last_counselor_minimal"] += is_minimal(last_c)
    if out["couns_n"]:
        out["couns_minimal_ratio"] = round(out["couns_minimal"] / out["couns_n"], 2)
    if out["client_n"]:
        out["client_minimal_ratio"] = round(out["client_minimal"] / out["client_n"], 2)
    return out


def main(argv: list[str]) -> None:
    groups, cur = [], []
    for a in argv:
        if a == "--":
            groups.append(cur)
            cur = []
        else:
            cur.append(a)
    groups.append(cur)
    rows = [tally(g) for g in groups]
    keys = list(rows[0].keys())
    print("指标".ljust(24) + "".join(f"{' '.join(Path(x).name for x in g)[:28]:>30}" for g in groups))
    for k in keys:
        print(k.ljust(24) + "".join(f"{str(r.get(k, '')):>30}" for r in rows))


if __name__ == "__main__":
    main(sys.argv[1:])
