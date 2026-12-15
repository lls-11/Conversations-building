"""把"模型调用"交给外部智能体（例如 Claude Code 的子 agent，或者人工标注员）来完成的后端。

为什么：不想花某家 API 的钱、或者想换一个更强的生成器试试，但又不想丢掉流水线里由代码完成的那些控制
（个案骨架、话轮做法/接话方式抽样、披露阶梯、候选打分、导演、时间模型）。做法是保持流水线不变，
只把每次 `pool.chat()` 写成一个请求文件，等外部智能体写回答案。

文件队列（每个个案一个目录，用环境变量 DIALOGSIM_AGENT_QUEUE 指定）：

    <queue>/<lane>/req_000012.json    流水线写：{"id", "role", "messages", "json", "n"}
    <queue>/<lane>/resp_000012.json   智能体写：{"content": "..."} 或 {"candidates": [...]}
    <queue>/sim_done                  对话生成结束（来访者/咨询师通道可以退出）
    <queue>/DONE                      整个个案结束（含评审）

lane（通道）在 providers.agent.yaml 里用 model 字段指定：client / counselor / judge。
不同通道由不同的智能体服务，这样咨询师一侧永远看不到来访者的人设（信息不对称）。

同一个提示词连续请求 n 次（生成 n 个候选）时，只发一次请求，让智能体一次给出 n 个不同的版本。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

ENV = "DIALOGSIM_AGENT_QUEUE"


def queue_dir(cfg_dir: str | None = None) -> Path:
    q = os.environ.get(ENV) or cfg_dir
    if not q:
        raise RuntimeError(f"agent 后端需要队列目录：设置环境变量 {ENV}，或在 providers.agent.yaml 的 agent 下写 queue_dir")
    return Path(q)


class AgentBackend:
    """流水线一侧：写请求、等答案。"""

    def __init__(self, root: Path, *, timeout: float = 3600, poll: float = 0.5):
        self.root, self.timeout, self.poll = Path(root), timeout, poll
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._spare: dict[str, list[str]] = {}

    def _next_id(self, lane_dir: Path) -> int:
        ids = [int(m.group(1)) for p in lane_dir.glob("req_*.json") if (m := re.match(r"req_(\d+)", p.name))]
        return max(ids, default=0) + 1

    def complete(self, role: str, lane: str, messages: list[dict], *, json_mode: bool, n: int = 1) -> str:
        key = hashlib.sha256(json.dumps([role, messages], ensure_ascii=False).encode()).hexdigest()
        with self._lock:
            if self._spare.get(key):
                return self._spare[key].pop(0)
            lane_dir = self.root / lane
            lane_dir.mkdir(parents=True, exist_ok=True)
            rid = self._next_id(lane_dir)
            req = {"id": rid, "role": role, "messages": messages, "json": json_mode, "n": n, "created": time.time()}
            tmp = lane_dir / f"req_{rid:06d}.tmp"
            tmp.write_text(json.dumps(req, ensure_ascii=False), encoding="utf-8")
            tmp.replace(lane_dir / f"req_{rid:06d}.json")
        resp_path = lane_dir / f"resp_{rid:06d}.json"
        t0 = time.time()
        while not resp_path.exists():
            if time.time() - t0 > self.timeout:
                raise TimeoutError(f"agent 通道 {lane} 的请求 #{rid}（{role}）等了 {int(self.timeout)} 秒没有回答")
            time.sleep(self.poll)
        resp = json.loads(resp_path.read_text(encoding="utf-8"))
        cands = resp.get("candidates") or [resp.get("content", "")]
        with self._lock:
            if len(cands) > 1:
                self._spare[key] = list(cands[1:])
        return cands[0]

    def mark(self, name: str) -> None:
        (self.root / name).write_text(str(time.time()), encoding="utf-8")


# ---------------------------------------------------------------- 智能体一侧（CLI 用）
GUIDE = {
    "_all": ("你现在是一条对话数据生成流水线里的「模型」。下面每个请求就是一次模型调用：严格按 SYSTEM / USER 的要求生成内容，"
             "只输出要求的东西，不加任何解释或客套。\n"
             "交答案用请求末尾给出的 answer 命令（内容放在 heredoc 里）；交完会自动等待并显示下一个请求。"
             "一直循环，直到看到 SESSION_OVER 为止。看到 NO_REQUEST_YET 就执行 next 命令继续等。"
             "答案被拒（[未接受]）就按提示改好，用同一个 --id 再交。\n"
             "只用 dialogsim agent 命令；不要打开队列目录或仓库里的任何其他文件——你只能知道请求里给你的信息，"
             "这是数据真实性的前提（例如咨询师不能知道来访者没说出口的事）。"),
    "client": "你这个通道只扮演来访者/来电者：说话要像这个具体的人（口语、不完美、按人设和这一轮的要求），不要像 AI。",
    "counselor": "你这个通道只扮演咨询师/接线员（以及写摘要）：你只看得到对话本身和自己的笔记，看不到对方的任何背景资料。",
    "judge": "你这个通道只做评审：按要求只依据逐字稿判断，你不知道它是怎么生成的。",
}


def _pending(lane_dir: Path) -> list[Path]:
    out = []
    for p in sorted(lane_dir.glob("req_*.json")):
        if not (lane_dir / p.name.replace("req_", "resp_")).exists():
            out.append(p)
    return out


def wait_request(root: Path, lane: str, wait: float, poll: float = 0.5) -> dict | str:
    """等到这个通道有未回答的请求；返回请求，或 'SESSION_OVER' / 'NO_REQUEST_YET'。"""
    lane_dir = root / lane
    t0 = time.time()
    while True:
        pend = _pending(lane_dir) if lane_dir.exists() else []
        if pend:
            return json.loads(pend[0].read_text(encoding="utf-8"))
        over = (root / "DONE").exists() or (lane != "judge" and (root / "sim_done").exists())
        if over:
            return "SESSION_OVER"
        if time.time() - t0 > wait:
            return "NO_REQUEST_YET"
        time.sleep(poll)


def format_request(root: Path, lane: str, req: dict, agent_id: str) -> str:
    """把请求排成给智能体看的文本。同一个 system 提示词对同一个智能体只完整显示一次。"""
    seen_path = root / lane / f".seen_{agent_id}.json"
    first_time = not seen_path.exists()
    seen = set(json.loads(seen_path.read_text(encoding="utf-8"))) if not first_time else set()
    n, rid, role = int(req.get("n") or 1), req["id"], req["role"]
    if n > 1:
        fmt = f"给出 {n} 个彼此不同的版本（不是同一句的同义改写，是这个人此刻可能说出的 {n} 种说法），输出一个 JSON 字符串数组"
    elif req.get("json"):
        fmt = "只输出一个合法的 JSON 对象（不要代码块标记、不要解释）"
    else:
        fmt = "只输出要求的内容本身（不要解释、不要引号包裹）"
    parts = []
    if first_time:
        parts.append(f"### 说明（只显示这一次）\n{GUIDE['_all']}\n{GUIDE.get(lane, '')}\n")
    parts.append(f"=== 请求 #{rid} · {role} · {fmt} ===")
    for m in req["messages"]:
        content = str(m.get("content", ""))
        if m.get("role") == "system":
            h = hashlib.sha256(content.encode()).hexdigest()[:10]
            if h in seen:
                parts.append(f"--- SYSTEM [{h}]：和你之前看过的 [{h}] 完全相同，略 ---")
                continue
            seen.add(h)
            parts.append(f"--- SYSTEM [{h}] ---\n{content}")
        else:
            parts.append(f"--- {m.get('role', 'user').upper()} ---\n{content}")
    seen_path.write_text(json.dumps(sorted(seen)), encoding="utf-8")
    parts.append(f"=== 请求 #{rid} 结束。回答：dialogsim agent answer --queue {root} --lane {lane} --id {rid} "
                 f"--agent {agent_id} <<'EOF'\n（{fmt}）\nEOF")
    return "\n".join(parts)


def _strip_fence(text: str) -> str:
    t = text.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", t, re.S)
    return m.group(1) if m else t


def submit_answer(root: Path, lane: str, rid: int, text: str) -> str | None:
    """校验并写入答案。返回错误信息（让智能体改正后重交），成功返回 None。"""
    lane_dir = root / lane
    req_path = lane_dir / f"req_{rid:06d}.json"
    if not req_path.exists():
        return f"没有请求 #{rid}"
    resp_path = lane_dir / f"resp_{rid:06d}.json"
    if resp_path.exists():
        return f"请求 #{rid} 已经被回答过了"
    req = json.loads(req_path.read_text(encoding="utf-8"))
    n = int(req.get("n") or 1)
    body = _strip_fence(text)
    if n > 1:
        try:
            cands = json.loads(body)
        except json.JSONDecodeError as e:
            return f"需要一个 JSON 字符串数组（{n} 个），解析失败：{e}"
        if not isinstance(cands, list) or not cands or not all(isinstance(c, str) and c.strip() for c in cands):
            return f"需要一个非空的 JSON 字符串数组（{n} 个）"
        resp = {"candidates": [c.strip() for c in cands]}
    else:
        if req.get("json"):
            from .pool import extract_json
            try:
                extract_json(body)
            except (ValueError, json.JSONDecodeError) as e:
                return f"需要合法的 JSON 对象，解析失败：{e}"
        if not body.strip():
            return "回答是空的"
        resp = {"content": body}
    tmp = lane_dir / f"resp_{rid:06d}.tmp"
    tmp.write_text(json.dumps(resp, ensure_ascii=False), encoding="utf-8")
    tmp.replace(resp_path)
    return None
