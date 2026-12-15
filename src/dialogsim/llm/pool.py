"""OpenAI 兼容的多 provider 模型池：按角色路由、失败降级、重试、缓存、用量统计。"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .mock import MockBackend

log = logging.getLogger(__name__)

# 云端内容审核拦截的常见报错特征（不同平台措辞不同）：遇到就直接换下一个路由，不重试。
_MODERATION_HINTS = (
    "data_inspection_failed",
    "datainspectionfailed",
    "inappropriate content",
    "content exists risk",
    "content_filter",
    "risk control",
)


class LLMError(RuntimeError):
    pass


class AccountError(LLMError):
    """余额不足、密钥无效、无权限：之后的每次调用都会同样失败，应当立刻停下并保存进度。"""


ACCOUNT_STATUS = {401, 402, 403}


@dataclass
class Route:
    provider: str
    model: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_tokens: int = 0       # DeepSeek 的 prompt_cache_hit_tokens：命中前缀缓存的输入，按低价计费
    failures: int = 0
    by_route: dict[str, int] = field(default_factory=dict)


def extract_json(text: str) -> Any:
    """从模型输出里尽量稳健地抠出 JSON（去掉代码块、思考过程、尾逗号）。"""
    if text is None:
        raise ValueError("empty response")
    t = text.strip()
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", t, flags=re.S)
    if fence:
        t = fence.group(1).strip()
    starts = [i for i in (t.find("{"), t.find("[")) if i != -1]
    if starts:
        t = t[min(starts):]
    # 只取第一个完整的 JSON 值：模型常在 JSON 后面再补一段说明或第二个对象（"Extra data"）
    last_err: Exception | None = None
    for fix in (lambda x: x, lambda x: re.sub(r",\s*([}\]])", r"\1", x),
                lambda x: _escape_inner_quotes(re.sub(r",\s*([}\]])", r"\1", x))):
        try:
            return _DECODER.raw_decode(fix(t))[0]
        except json.JSONDecodeError as e:
            last_err = e
    raise last_err  # type: ignore[misc]


_DECODER = json.JSONDecoder()


def _escape_inner_quotes(t: str) -> str:
    """修复中文输出里常见的问题：字符串内部出现未转义的英文双引号（如 "我应该"……"）、裸换行。

    规则：在字符串内部遇到 "，如果它后面（跳过空白）紧跟 , : } ] 或文本结束，就当作字符串结束；
    否则当作字符串内容，替换成中文引号。
    """
    out, in_str, i, n = [], False, 0, len(t)
    open_inner = True
    while i < n:
        ch = t[i]
        if not in_str:
            out.append(ch)
            if ch == '"':
                in_str = True
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            out.append(t[i : i + 2])
            i += 2
            continue
        if ch == '"':
            j = i + 1
            while j < n and t[j] in " \t\r\n":
                j += 1
            if j >= n or t[j] in ",:}]":
                out.append(ch)
                in_str = False
            else:
                out.append("“" if open_inner else "”")
                open_inner = not open_inner
            i += 1
            continue
        if ch == "\n":
            out.append("\\n")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


class LLMPool:
    def __init__(self, config_path: str | Path = "configs/providers.yaml", *, mock: bool = False):
        with open(config_path, encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        self.providers: dict[str, dict] = self.cfg.get("providers", {})
        self.defaults: dict = self.cfg.get("defaults", {})
        self.force_mock = mock
        self._clients: dict[str, Any] = {}
        self._mock = MockBackend()
        self._agents: dict[str, Any] = {}   # 外部智能体后端（见 agent_backend.py），按 provider 名
        self._lock = threading.Lock()
        self.usage: dict[str, Usage] = {}
        self.halted: str | None = None   # 一旦出现账户级错误，所有线程的后续调用立即失败，不再白白发请求
        self.cache_enabled = bool(self.defaults.get("cache", False))
        self.cache_dir = Path(self.defaults.get("cache_dir", ".cache/llm"))

    # ------------------------------------------------------------------ routing
    def routes(self, role: str) -> list[Route]:
        if self.force_mock:
            return [Route("mock", "mock")]
        raw = self.cfg.get("roles", {}).get(role)
        if not raw:
            raise LLMError(f"角色 {role!r} 没有在 providers.yaml 的 roles 中配置")
        out = []
        for r in raw:
            r = dict(r)
            out.append(Route(r.pop("provider"), r.pop("model"), r))
        return out

    def _available(self, route: Route) -> bool:
        p = self.providers.get(route.provider)
        if p is None:
            return False
        if p.get("type") in ("mock", "agent"):
            return True
        if p.get("enabled") is False:
            return False
        return bool(os.environ.get(p.get("api_key_env", ""), ""))

    def _client(self, provider: str):
        if provider not in self._clients:
            from openai import OpenAI  # 延迟导入：纯 mock 运行时不需要

            p = self.providers[provider]
            self._clients[provider] = OpenAI(
                api_key=os.environ.get(p["api_key_env"], "EMPTY"),
                base_url=p["base_url"],
                timeout=self.defaults.get("timeout", 180),
                max_retries=0,
            )
        return self._clients[provider]

    # ------------------------------------------------------------------ cache
    def _cache_key(self, route: Route, messages, json_mode: bool) -> str:
        blob = json.dumps([route.provider, route.model, route.params, messages, json_mode], ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _cache_get(self, key: str) -> str | None:
        if not self.cache_enabled:
            return None
        p = self.cache_dir / f"{key}.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))["content"]
        return None

    def _cache_put(self, key: str, content: str) -> None:
        if not self.cache_enabled:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.cache_dir / f"{key}.json").write_text(json.dumps({"content": content}, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------------ calls
    def _record(self, role: str, route: Route, resp=None, failed=False):
        with self._lock:
            u = self.usage.setdefault(role, Usage())
            if failed:
                u.failures += 1
                return
            u.calls += 1
            tag = f"{route.provider}:{route.model}"
            u.by_route[tag] = u.by_route.get(tag, 0) + 1
            usage = getattr(resp, "usage", None)
            if usage is not None:
                u.prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
                u.completion_tokens += getattr(usage, "completion_tokens", 0) or 0
                u.cache_hit_tokens += getattr(usage, "prompt_cache_hit_tokens", 0) or 0

    def _call_route(self, role: str, route: Route, messages: list[dict], *, task: str, json_mode: bool, overrides: dict) -> str:
        if self.providers.get(route.provider, {}).get("type") == "mock" or route.provider == "mock":
            self._record(role, route)
            return self._mock.complete(task, messages)
        if self.providers.get(route.provider, {}).get("type") == "agent":
            self._record(role, route)
            n = int({**route.params, **overrides}.get("n_batch", 1) or 1)
            return self._agent(route.provider).complete(role, route.model, messages, json_mode=json_mode, n=n)
        params = {**route.params, **overrides}
        kwargs: dict[str, Any] = {"model": route.model, "messages": messages}
        for k in ("temperature", "top_p", "max_tokens", "presence_penalty", "frequency_penalty", "seed"):
            if params.get(k) is not None:
                kwargs[k] = params[k]
        if params.get("extra_body"):
            kwargs["extra_body"] = params["extra_body"]
        if json_mode and self.providers[route.provider].get("supports_json_mode") and params.get("json_mode", True):
            kwargs["response_format"] = {"type": "json_object"}
        resp = self._client(route.provider).chat.completions.create(**kwargs)
        self._record(role, route, resp)
        content = resp.choices[0].message.content
        if not content:
            raise LLMError("empty content")
        return content

    def chat(self, role: str, messages: list[dict], *, task: str = "", json_mode: bool = False, **overrides) -> str:
        """按角色路由调用；返回文本。所有路由都失败时抛 LLMError。"""
        task = task or role
        if self.halted:
            raise AccountError(self.halted)
        errors, tried, account_fail = [], 0, 0
        for route in self.routes(role):
            if not self._available(route):
                continue
            tried += 1
            key = self._cache_key(route, messages, json_mode)
            cached = self._cache_get(key)
            if cached is not None:
                return cached
            max_retries = int(self.defaults.get("max_retries", 3))
            for attempt in range(max_retries + 1):
                try:
                    out = self._call_route(role, route, messages, task=task, json_mode=json_mode, overrides=overrides)
                    self._cache_put(key, out)
                    return out
                except Exception as e:  # noqa: BLE001 —— 各家 SDK 异常类型不统一
                    msg = str(e).lower()
                    self._record(role, route, failed=True)
                    errors.append(f"{route.provider}:{route.model}: {e}")
                    if any(h in msg for h in _MODERATION_HINTS):
                        log.warning("[%s] %s 内容审核拦截，切换下一个路由", role, route.provider)
                        break
                    status = getattr(e, "status_code", None)
                    if status in ACCOUNT_STATUS:
                        account_fail += 1
                        break
                    if status in (400, 404, 422):
                        break  # 参数/模型名错误：重试无意义
                    if attempt < max_retries:
                        time.sleep(min(30, (2**attempt) + random.random()))
        if tried and account_fail == tried:
            self.halted = f"账户级错误（余额不足/密钥无效/无权限），已停止所有调用：{errors[-1]}"
            raise AccountError(self.halted)
        raise LLMError(f"角色 {role} 的所有路由都失败或不可用：\n" + "\n".join(errors[-6:]) if errors else
                       f"角色 {role} 没有可用路由（检查 .env 中的 API key，或使用 --mock）")

    def chat_json(self, role: str, messages: list[dict], *, task: str = "", **overrides) -> Any:
        """要求 JSON 输出；解析失败时追加一次"修复"请求。"""
        text = self.chat(role, messages, task=task, json_mode=True, **overrides)
        try:
            return extract_json(text)
        except (ValueError, json.JSONDecodeError):
            repair = messages + [
                {"role": "assistant", "content": text},
                {"role": "user", "content": "上面的输出不是合法 JSON。请只输出修正后的、完整合法的 JSON，不要任何解释或代码块标记。"},
            ]
            return extract_json(self.chat(role, repair, task=task, json_mode=True, **overrides))

    def _agent(self, provider: str):
        with self._lock:
            if provider not in self._agents:
                from .agent_backend import AgentBackend, queue_dir

                p = self.providers[provider]
                self._agents[provider] = AgentBackend(queue_dir(p.get("queue_dir")),
                                                      timeout=float(p.get("timeout", self.defaults.get("timeout", 3600))),
                                                      poll=float(p.get("poll", 0.5)))
            return self._agents[provider]

    def event(self, name: str) -> None:
        """通知外部智能体后端：sim_done（对话生成结束）/ DONE（个案结束）。其他后端忽略。"""
        for b in list(self._agents.values()):
            b.mark(name)

    def balances(self) -> dict[str, dict]:
        """查询配置了 balance_url 的服务商余额（DeepSeek: GET /user/balance）。查询失败返回 {"error": ...}。"""
        import urllib.error
        import urllib.request

        out: dict[str, dict] = {}
        for name, p in self.providers.items():
            url = p.get("balance_url")
            if not url or p.get("enabled") is False or not os.environ.get(p.get("api_key_env", "")):
                continue
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {os.environ[p['api_key_env']]}",
                                                       "Accept": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=20) as r:
                    out[name] = json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                out[name] = {"error": f"HTTP {e.code}: {e.read()[:200].decode('utf-8', 'replace')}"}
            except Exception as e:  # noqa: BLE001
                out[name] = {"error": str(e)[:200]}
        return out

    def usage_report(self) -> dict:
        return {
            role: {
                "calls": u.calls,
                "failures": u.failures,
                "prompt_tokens": u.prompt_tokens,
                "completion_tokens": u.completion_tokens,
                "cache_hit_tokens": u.cache_hit_tokens,
                "by_route": u.by_route,
            }
            for role, u in self.usage.items()
        }
