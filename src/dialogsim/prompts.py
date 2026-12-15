"""提示词模板：prompts/<name>.md，用 "=== USER ===" 分隔 system 与 user 部分，变量写作 {{var}}。

提示词与代码分离，方便督导/咨询师直接改提示词而不碰代码。
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PROMPT_DIR = ROOT / "prompts"
_VAR = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}")


@lru_cache(maxsize=None)
def _load(name: str) -> tuple[str, str]:
    text = (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S).strip()   # 注释只给人看
    if "=== USER ===" in text:
        sys_part, user_part = text.split("=== USER ===", 1)
    else:
        sys_part, user_part = "", text
    sys_part = re.sub(r"^=== SYSTEM ===\s*", "", sys_part.strip())
    return sys_part.strip(), user_part.strip()


def _fmt(v: Any) -> str:
    if isinstance(v, str):
        return v
    if hasattr(v, "model_dump"):
        v = v.model_dump()
    return json.dumps(v, ensure_ascii=False, indent=1)


def render(template: str, /, **vars: Any) -> list[dict]:
    sys_t, user_t = _load(template)

    def sub(m):
        key = m.group(1)
        if key not in vars:
            raise KeyError(f"提示词 {template} 缺少变量 {key}")
        return _fmt(vars[key])

    msgs = []
    if sys_t:
        msgs.append({"role": "system", "content": _VAR.sub(sub, sys_t)})
    msgs.append({"role": "user", "content": _VAR.sub(sub, user_t)})
    return msgs
