"""数据结构。字段刻意宽松（extra=allow），因为很多内容来自 LLM 输出。"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Loose(BaseModel):
    model_config = ConfigDict(extra="allow")


class Demographics(_Loose):
    pseudonym: str
    age: int
    gender: str
    region: str
    urbanicity: str
    education: str
    occupation: str
    marital: str
    living: str


class Risk(_Loose):
    level: str                      # 无明显风险/低/中/高/紧急
    ideation: str = "无"            # 无/被动/主动
    plan: str = "无"                # 无/模糊/具体
    intent: str = "无"
    means_access: str = "未知"
    timeline: str = "无"
    prior_attempts: int = 0
    nssi_history: bool = False
    intoxicated: bool = False
    disclosure_style: str = "直接"  # 直接/间接暗示/隐瞒到被问


class ScheduledEvent(_Loose):
    name: str
    at_turn: int                    # 在第几个来访者话轮注入
    note: str
    fired: bool = False
    skipped: bool = False           # 会谈提前收尾而被取消


class SessionSpec(_Loose):
    target_client_turns: int
    session_index: str = "1"
    ending_type: str
    events: list[ScheduledEvent] = Field(default_factory=list)


class CaseSkeleton(_Loose):
    case_id: str
    seed: int
    scenario: str
    scenario_label: str
    speaker_labels: dict[str, str]
    modality: str
    demographics: Demographics
    call_motive: str
    presenting_problem: str
    risk: Risk
    symptom_profile: dict[str, int]
    personality: dict[str, float]
    attachment: str
    defense_level: str
    stage_of_change: str
    conversational_styles: list[str]
    verbosity: float
    disclosure_threshold: float
    session: SessionSpec


class Fact(_Loose):
    id: str
    content: str
    layer: Literal["surface", "middle", "deep", "never"] = "middle"
    trigger: str = ""
    first_phrasing: str = ""


class Persona(_Loose):
    skeleton: CaseSkeleton
    interview: str = ""
    formulation: dict[str, Any] = Field(default_factory=dict)
    self_narrative: str = ""
    facts: list[Fact] = Field(default_factory=list)
    behavior_rules: list[str] = Field(default_factory=list)
    idiolect: dict[str, Any] = Field(default_factory=dict)
    opening_state: dict[str, Any] = Field(default_factory=dict)
    agenda: dict[str, Any] = Field(default_factory=dict)
    never_says: list[str] = Field(default_factory=list)
    critic_notes: list[str] = Field(default_factory=list)


class CounselorProfile(_Loose):
    id: str
    label: str
    scenarios: list[str]
    weight: float = 1.0
    school: str
    turn_len: dict[str, float]
    habits: list[str] = Field(default_factory=list)
    catchphrases: list[str] = Field(default_factory=list)
    errors: list[dict[str, Any]] = Field(default_factory=list)
    moves: dict[str, float] | None = None   # 本轮做法的分布；不填用 agents/moves.py 里的默认值
    error_rate: float | None = None     # 每轮犯错总概率；不填则取 min(各 prob 之和, 0.2)


class Turn(_Loose):
    idx: int
    speaker: Literal["client", "counselor"]
    text: str
    t_start: float = 0.0            # 会谈开始后的秒数（估算）
    meta: dict[str, Any] = Field(default_factory=dict)


class Session(_Loose):
    case_id: str
    scenario: str
    modality: str
    counselor_profile_id: str
    turns: list[Turn] = Field(default_factory=list)
    ended_by: str = ""
    director_log: list[str] = Field(default_factory=list)
    critique_rounds: list[dict[str, Any]] = Field(default_factory=list)
    synthetic: bool = True          # 永远为 True：合成数据必须在元数据中可追溯
