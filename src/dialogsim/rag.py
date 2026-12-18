"""轻量检索（RAG）：本地 BM25，中文用字二元组切分，零外部依赖。

检索三类知识：
  theory    —— 理论卡片（knowledge/theory/*.md，按 "## " 小节切块），供人设构建器用
  protocol  —— 机构流程（knowledge/protocols/*.md），供咨询师规划器用
  exemplar  —— 真实转录稿里的话轮（knowledge/exemplars/real/*.jsonl），供"说话"模型做风格参考

需要语义检索时，可以把 BM25 换成任意 OpenAI 兼容的 embedding 接口（如 bge-m3、text-embedding-v3），
接口保持 search(query, k, kind) 不变即可。
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_CJK = re.compile(r"[一-鿿]")
_LATIN = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    toks = [w.lower() for w in _LATIN.findall(text)]
    cjk = "".join(ch if _CJK.match(ch) else " " for ch in text)
    for seg in cjk.split():
        toks.extend(seg)  # 单字
        toks.extend(seg[i : i + 2] for i in range(len(seg) - 1))  # 二元组
    return toks


@dataclass
class Chunk:
    kind: str
    source: str
    title: str
    text: str
    meta: dict = field(default_factory=dict)


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(d) for d in docs]
        self.lens = [len(d) for d in docs]
        self.avg = sum(self.lens) / max(1, len(self.lens))
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for d, L in zip(self.docs, self.lens):
            s = 0.0
            for t in query:
                if t not in d:
                    continue
                tf = d[t]
                s += self.idf.get(t, 0) * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * L / (self.avg or 1)))
            out.append(s)
        return out


class KnowledgeBase:
    def __init__(self, root: Path | str | None = None):
        self.root = Path(root) if root else ROOT / "knowledge"
        self.chunks: list[Chunk] = []
        self._load_markdown("theory")
        self._load_markdown("protocols", kind="protocol")
        self._load_exemplars()
        self._index = BM25([tokenize(c.title + " " + c.text) for c in self.chunks]) if self.chunks else None

    def _load_markdown(self, sub: str, kind: str | None = None):
        kind = kind or sub
        for p in sorted((self.root / sub).glob("*.md")):
            text = p.read_text(encoding="utf-8")
            parts = re.split(r"\n(?=## )", text)
            head = parts[0].splitlines()[0].lstrip("# ").strip() if parts else p.stem
            for part in parts:
                title = part.splitlines()[0].lstrip("# ").strip()
                self.chunks.append(Chunk(kind, p.name, f"{head} / {title}", part.strip()))

    def _load_exemplars(self):
        real = self.root / "exemplars" / "real"
        if not real.exists():
            return
        for p in sorted(real.glob("*.jsonl")):
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                d = json.loads(line)
                turns = d.get("turns", [])
                for i, t in enumerate(turns):
                    prev = turns[i - 1]["text"] if i > 0 else ""
                    self.chunks.append(Chunk("exemplar", p.name, t["speaker"], t["text"],
                                             {"speaker": t["speaker"], "prev": prev, "scenario": d.get("scenario", "")}))

    @property
    def has_exemplars(self) -> bool:
        return any(c.kind == "exemplar" for c in self.chunks)

    def search(self, query: str, k: int = 4, kind: str | None = None, speaker: str | None = None) -> list[Chunk]:
        if not self._index:
            return []
        scores = self._index.scores(tokenize(query))
        ranked = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)
        out = []
        for i in ranked:
            c = self.chunks[i]
            if scores[i] <= 0:
                break
            if kind and c.kind != kind:
                continue
            if speaker and c.meta.get("speaker") != speaker:
                continue
            out.append(c)
            if len(out) >= k:
                break
        return out

    def theory_context(self, query: str, k: int = 6) -> str:
        return "\n\n".join(f"【{c.title}】\n{c.text}" for c in self.search(query, k=k, kind="theory"))

    def protocol_context(self, query: str, k: int = 2, fallback_chars: int = 1500, scenario: str | None = None) -> str:
        """机构流程：先检索相关小节；检索不到（例如开场时没有上下文）就给流程文件的开头部分。

        按场景只看对应的流程文件（文件名含「热线」的给危机热线，含「咨询」的给普通咨询）：
        子 agent 试跑里，第 3 次咨询会谈检索到的是危机热线的开场白和危机处置。"""
        mark = {"crisis_hotline": "热线", "counseling_session": "咨询"}.get(scenario or "")

        def ok(c):
            return c.kind == "protocol" and (not mark or mark in c.source)
        hits = [c for c in self.search(query, k=k * 4, kind="protocol") if ok(c)][:k] if query.strip() else []
        if hits:
            return "\n\n".join(c.text for c in hits)
        allp = [c.text for c in self.chunks if ok(c)]
        return "\n\n".join(allp)[:fallback_chars] if allp else "（本机构没有提供这类服务的流程文件，按一般的专业伦理和你受过的训练来）"

    def exemplar_lines(self, query: str, speaker: str, k: int = 4) -> str:
        hits = self.search(query, k=k, kind="exemplar", speaker=speaker)
        if not hits:
            return ""
        return "\n".join(f"- （上一句：{c.meta.get('prev','')[:40]}）→ {c.text}" for c in hits)
