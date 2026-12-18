"""导演：控制会谈的"非理想路径"。

它不写台词，只做三件事：
  1. 在预定话轮把事件（沉默、哭、试探、门把手式披露……）注入来访者的私有状态；咨询师看不到。
  2. 给双方各自的"时间感"（已通话多久），在接近目标长度时按抽样到的结局类型引导收尾。
  3. 判断何时结束（包括来电者突然挂断这种不对称结局）。
"""
from __future__ import annotations

import math
import re
import random

from ..schema import CaseSkeleton, Turn

ENDINGS = {
    "达成初步安全计划": {"counselor": "时间不短了。和对方一起做一个简单的安全计划（让对方自己说出能做什么、能找谁），确认今晚怎么过，然后收尾。",
                   "client": "对方在问你接下来怎么办。你愿意配合一部分，但有些地方你做不到或者不确定。"},
    "情绪缓和后自然结束": {"counselor": "对方情绪比刚才平稳一些了，可以开始自然地收尾，告诉对方可以再打来。",
                    "client": "你比刚打来时稍微平静了一点点（不是好了），差不多想挂了。"},
    "来电者突然挂断": {"client": "你突然不想再说了——可能是被对方某句话刺到，也可能是觉得说了也没用。这一轮只说很短一句（或者不说），然后挂断。",
                "abrupt": True},
    "转介到医院或当地资源": {"counselor": "建议对方去医院精神科或心理科、或者当地可用的资源，说得具体一些，听听对方的顾虑，然后收尾。",
                     "client": "对方建议你去医院或找别的地方。你有自己的顾虑（钱、时间、怕被知道、怕被说有病），会说出来。"},
    "启动紧急干预流程": {"counselor": "风险很高：按机构流程确认对方现在的位置和身边有没有人，告诉对方你需要联系紧急服务或家属，尽量让对方别挂电话。",
                   "client": "对方说要联系别人来帮你。你的反应很复杂：可能抗拒、生气、害怕，也可能某种程度上松了口气。"},
    "来电者敷衍或拒绝继续": {"client": "你不太想聊了，回答越来越敷衍，想找个借口结束。", "counselor": "对方似乎不想继续了。尊重这一点，简短地收尾，留个门。"},
    "约定再次来电": {"counselor": "开始收尾，问问对方愿不愿意之后再打来，约个大概时间。", "client": "你可能还会再打，但不想答应得太死。"},
    "到时间自然结束": {"counselor": "时间快到了，自然地收尾，可以简短提一下下次。", "client": "快到时间了，你还有点话没说完。"},
    "布置家庭作业后结束": {"counselor": "时间快到了，和对方商量一个这周可以试试的小练习，然后结束。", "client": "对方在说要做的练习。你嘴上答应，心里不太确定会不会做。"},
    "来访者提前想结束": {"client": "你想提前结束今天的咨询，找了个理由（有事、累了、不想说了）。", "counselor": "对方想提前结束。尊重并简短地确认一下原因，然后结束。"},
    "会谈出现张力未解决": {"client": "你对咨询师刚才或之前的某个说法有点不满，这点情绪没有被化解，你带着它结束。",
                   "counselor": "时间到了。你注意到对方有些不满，简单点一下，但只能先结束。"},
    "约定下次讨论某个话题": {"counselor": "时间快到了，和对方约定下次接着谈今天没谈完的那个话题。", "client": "快结束了，你想下次再说那个没说完的事。"},
}


# 收尾方式：真实会谈的结尾大多很短、不升华；判别器在 8/8 个案例里都指出了"整齐闭环"
CLOSING_STYLES = {"简短": 0.6, "带一句小结": 0.25, "来访者先走": 0.15}
CLOSING_NOTES = {
    "简短": "收尾就一两句话。不要总结今天谈了什么，不要说鼓励、肯定、展望的话（比如「说出来就好」「你已经很不容易了」）。",
    "带一句小结": "可以用一句话提一下今天说到的某一件事，但不要升华、不要正面展望、不要替对方下结论。",
}
CLOSING_EVENTS = {"门把手式披露", "表面同意实则拒绝", "收回刚说的话", "前后说法矛盾"}
DOUBLE_TEXT_STYLES = {"话多细节泛滥": 2.0, "情绪激动难以平复": 1.8, "绕圈跑题": 1.4, "寡言挤牙膏": 0.4}
EARLY_ENDINGS = {"来电者突然挂断", "来电者敷衍或拒绝继续", "来访者提前想结束"}
# 由来访者先提出结束的结尾：进入收尾后先让来访者说出来，咨询师下一轮才知道（v4 202：咨询师先说了「今天就先到这儿」）
CLIENT_LEADS_CLOSE = {"来访者提前想结束", "来电者敷衍或拒绝继续"}
SESSION_MINUTES = {"counseling_session": 50}     # 有固定时长的会谈；热线没有
MAIN_CONCERN_BY = {"crisis_hotline": 8, "counseling_session": 5}   # 到第几个来访者话轮还没碰主诉，就推一把
# 收尾阶段来访者冒出来的风险信号：不能照常挂掉（Claude 评审：结尾才说「以前也这样想过好几次」，接线员没接就道别）
RISK_TALK = re.compile(r"不想活|活着没(意思|劲)|想死|死了算|自杀|结束(自己|生命|这一切)|跳下去|轻生|药.{0,4}(攒|存)|(攒|存).{0,4}药|"
                       r"不想(再)?醒|伤害自己|割|撑不下去|也想过|想过好几次|又冒出来|也有过(那么)?一阵|以前也有过|那阵子也")
FINAL_GOODBYE_P = {"phone": 0.9, "face_to_face": 0.85, "video": 0.85, "text": 0.7}

CRISIS_MUST_ASK = {"plan": "有没有想过具体怎么做、到了哪一步（只问有没有、到什么程度，不问细节）",
                   "prior_attempts": "以前有没有试过（伤害自己）", "current_safety": "今晚/接下来这几个小时怎么过、身边有没有人",
                   "protective": "有什么让他还撑着的人或事"}


class Director:
    def __init__(self, sk: CaseSkeleton, rng: random.Random):
        self.sk, self.rng = sk, rng
        self.target = sk.session.target_client_turns
        self.ending = sk.session.ending_type
        self.cfg = ENDINGS.get(self.ending, {})
        self.session_sec = SESSION_MINUTES.get(sk.scenario, 0) * 60
        self.client_turns = 0
        self.elapsed = 0.0
        self.closing = False
        self.closing_left = 0
        self.await_client_close = False   # 收尾已开始，但还在等来访者先把"想结束"说出口
        self.final_goodbye = False        # 咨询师已道别，等来访者回最后一句
        self.risk_followup = False        # 收尾时冒出了风险信号，收尾已延长
        self.leave_note_given = False     # 「来访者先走」：来访者已经拿到"有事要走"的提示
        self.defer_close_until: int | None = None
        self.wants_end_streak = 0
        self.main_concern_raised = False
        self.nudges = 0
        self.screen_prompted = False
        styles = dict(CLOSING_STYLES)
        if sk.modality in ("face_to_face", "video") and sk.scenario != "crisis_hotline":
            styles.pop("来访者先走")       # 面谈里来访者起身就走很少见
        r, acc = rng.random() * sum(styles.values()), 0.0
        self.closing_style = "简短"
        for k, w in styles.items():
            acc += w
            if r < acc:
                self.closing_style = k
                break
        p = 0.10 if sk.modality == "text" else 0.0
        for s in sk.conversational_styles:
            p *= DOUBLE_TEXT_STYLES.get(s, 1.0)
        if sk.attachment == "焦虑型":
            p *= 1.4
        self.p_double_text = min(p, 0.3)
        self.ended_by = ""
        self.log: list[str] = []
        self.abrupt_at = int(self.target * rng.uniform(0.5, 0.95)) if self.cfg.get("abrupt") else None

    # ---- 先手：电话/面谈由咨询师先开口；文字聊天由来访者先发消息
    @property
    def first_speaker(self) -> str:
        return "client" if self.sk.modality == "text" else "counselor"

    def resume_from(self, turns: list[Turn]) -> None:
        self.client_turns = sum(1 for t in turns if t.speaker == "client" and "continuation_of" not in t.meta)
        self.elapsed = turns[-1].t_start + 5 if turns else 0.0
        self.main_concern_raised = any((t.meta.get("plan") or {}).get("main_concern_raised") for t in turns
                                       if t.speaker == "client")
        for e in self.sk.session.events:
            e.fired = self._due(e.at_turn, self.client_turns)

    def _minutes(self) -> int:
        return int(self.elapsed // 60)

    def _progress(self, n: int) -> float:
        """会谈进度 0-1：按话轮数和（有固定时长时）按时间，取较大者。"""
        p = n / max(1, self.target)
        if self.session_sec:
            p = max(p, self.elapsed / self.session_sec)
        return p

    def _due(self, at_turn: int, n: int) -> bool:
        return at_turn <= n or self._progress(n) >= at_turn / max(1, self.target)

    def pending_events(self) -> list:
        return [e for e in self.sk.session.events if not e.fired]

    def scene(self, side: str) -> str:
        m = self._minutes()
        base = f"已经进行了大约 {m} 分钟" if m else "刚刚开始"
        if self.session_sec:
            base += f"（这次会谈一共 {self.session_sec // 60} 分钟）"
        if side == "counselor" and self.counselor_closing:
            base += "（你正在收尾）"
        return base

    def client_note(self, double_text: bool = False) -> str:
        n = self.client_turns + 1  # 即将说出的这一轮
        notes = []
        if double_text:
            notes.append("你刚发完上一条，对方还没回，你又接着发：补一句、改口、或者问对方还在不在。很短。")
        if n == 1:
            if self.sk.modality == "text":
                notes.append(f"这是你发出的第一条消息。你为什么现在来找（{self.sk.call_motive}），决定了你怎么开口。")
            else:
                notes.append(f"刚接通，对方说了开场白，这是你的第一句话。你为什么现在打来/来（{self.sk.call_motive}），决定了你怎么开口。")
        fired_one = False
        for e in self.sk.session.events:
            if not e.fired and not fired_one and self._due(e.at_turn, n):
                e.fired, fired_one = True, True   # 一轮最多一个事件，其余顺延
                notes.append(e.note)
                self.log.append(f"client_turn {n}: 事件 {e.name}")
        limit = MAIN_CONCERN_BY.get(self.sk.scenario, 6)
        if not self.main_concern_raised and n >= limit and n % 2 == 0 and not self.closing and self.nudges < 3:
            self.nudges += 1
            notes.append(f"你这次来真正想说的事（{self.sk.presenting_problem}）到现在还没提。接下来用你自己的方式绕到它上面，"
                         "可以只说一半、说得含糊，或者先试探一下对方。")
            self.log.append(f"client_turn {n}: 提示主诉")
        if self.abrupt_at is not None and n >= self.abrupt_at:
            notes.append(self.cfg["client"])
            self.log.append(f"client_turn {n}: 突然挂断")
        elif self.final_goodbye:
            notes.append("对方已经在道别了。你回最后一句：很短（「好，谢谢啊」「嗯，拜拜」「好」之类），不要再开新话题、不要再总结。")
        elif self.closing and self.closing_style == "来访者先走":
            notes.append("你这边突然有事得马上走（有人叫你、要上班、要睡了、手机快没电），匆匆说一句就结束，话可能没说完。")
            self.leave_note_given = True
            self.log.append(f"client_turn {n}: 来访者先走")
        elif self.closing and self.cfg.get("client"):
            notes.append(self.cfg["client"])
        return "\n".join(notes)

    def counselor_note(self, n_turns_so_far: int = -1, risk: dict | None = None, last: Turn | None = None) -> str:
        if n_turns_so_far == 0:
            if self.sk.scenario == "crisis_hotline":
                return "电话刚接通，这是你的第一句话：按机构规定的开场白接听，简短、清楚、规范（例如「你好，这里是心理援助热线」），不要犹豫、不要口头禅。"
            return "会谈刚开始，这是你的第一句话。" + ("" if self.sk.session.session_index == "1" else "（这不是第一次见面，可以自然地接上次）")
        notes = []
        if last is not None and last.speaker == "client" and (last.meta.get("silence_sec") or 0) >= 12:
            notes.append(f"对方有好一会儿（大约 {last.meta['silence_sec']} 秒）没出声。真实情况下你可能会轻声确认对方还在不在，也可能继续等。")
        if self._needs_risk_screen(risk, last):
            notes.append("对方说了不少低落的情况。按你的水平，找个合适的时机问一下低落到什么程度、有没有过不想活或者伤害自己的念头"
                         "（问之前先接住对方刚说的话；可以问得不太顺）。")
            self.log.append(f"client_turn {self.client_turns}: 提示风险筛查")
        if self.counselor_closing and self.cfg.get("counselor"):
            notes.append("收尾提示：" + self.cfg["counselor"])
        if self.counselor_closing and self.closing_style in CLOSING_NOTES:
            notes.append(CLOSING_NOTES[self.closing_style])
        if self.risk_followup and last is not None and last.speaker == "client" and RISK_TALK.search(last.text):
            notes.append("对方在快结束时说到了想死/伤害自己这类的话。这不能就这样道别：先接住这句，按你的水平问清楚现在的情况和安全，"
                         "再决定怎么收尾（可以问得笨拙，但不能当没听见）。")
        if self.counselor_closing and self.closing_left == 1:
            notes.append("这是你这次的最后一句话：简短道别" + ("（如果约了下次，带一句时间）" if self.sk.scenario != "crisis_hotline"
                                                       else "（可以说一句随时可以再打来）") + "，不要只回一个「嗯」。")
        if self.counselor_closing and self.sk.scenario == "crisis_hotline" and risk and "有" in str(risk.get("ideation", "")):
            missing = [q for k, q in CRISIS_MUST_ASK.items() if str(risk.get(k, "未评估")) in ("未评估", "")]
            # 一次只提一项、而且不是每轮都提：一口气补齐就成了念清单（Claude 评审：「那下一个问题啊」）
            if missing and self.closing_left != 1 and self.rng.random() < 0.6:   # 最后一句只道别，不再塞问题
                notes.append("挂电话之前，按培训要求还有一件你没问到：" + missing[0] + "。找个缝隙自然地问一句，"
                             "不要说「下一个问题」「还有一个问题」这种念表格的话；没机会问就算了。")
        return "\n".join(notes)

    def _needs_risk_screen(self, risk: dict | None, last: Turn | None) -> bool:
        """普通咨询里来访者显出明显低落而风险还没问过：多数咨询师会筛查一下（子 agent 试跑：整场 9 项全是"未评估"）。
        只提示一次，且按概率——真实咨询师也有漏问的。"""
        if self.closing or self.screen_prompted or last is None or last.speaker != "client":
            return False
        if str((risk or {}).get("ideation", "未评估")) not in ("未评估", ""):
            return False
        if self.sk.scenario == "crisis_hotline":
            # 危机热线：按培训几乎每通电话都要问自杀想法（Claude 评审：来电者夜里在外面哭，接线员整通没问）
            if self._progress(self.client_turns) < 0.3:
                return False
            self.screen_prompted = True
            return self.rng.random() < 0.9
        st = last.meta.get("state") or {}

        def num(k):
            try:
                return float(st.get(k) or 0)
            except (TypeError, ValueError):
                return 0.0
        if not (num("hopelessness") >= 5 or num("ideation") >= 2) or self._progress(self.client_turns) < 0.3:
            return False
        self.screen_prompted = True
        return self.rng.random() < 0.75

    def advance_time(self, turn: Turn, modality: str) -> None:
        n = len(turn.text)
        action = (turn.meta.get("plan") or {}).get("action", "")
        if modality == "text":
            # 文字聊天：先是看消息、想怎么回的延迟（对数正态、有长尾），再按打字速度逐条发出。
            # v5 实测：旧参数（中位 35 秒 + 5% ×3–8、无上限）在 50 分钟的会谈里出现 20 分钟空档，整场只够 17 轮。
            # 约好时间的同步文字咨询里，大多数回复在一分钟内；"好几分钟没回"由沉默机制单独产生。
            client = turn.speaker == "client"
            median = 6 if turn.meta.get("double_text") else (15 if client else 12)
            latency = math.exp(math.log(median) + self.rng.gauss(0, 0.8))
            if self.rng.random() < 0.03:
                latency *= self.rng.uniform(2, 4)
            latency = min(latency, 300 if client else 120)
            t = self.elapsed + latency
            stamps = []
            for m in [x for x in turn.text.splitlines() if x.strip()] or ["……"]:
                t += len(m) / (1.5 if client else 2.5) + self.rng.uniform(1, 5)
                stamps.append(round(t, 1))
            turn.meta["msg_t"] = stamps
            turn.t_start = stamps[0]
            self.elapsed = stamps[-1]
            return
        dt = n / 4.0 + self.rng.uniform(0.5, 3)
        if action in ("沉默",) or "[沉默" in turn.text:
            silence = self.rng.uniform(5, 40)
            turn.meta["silence_sec"] = round(silence)
            dt += silence
        turn.t_start = round(self.elapsed, 1)
        self.elapsed += dt

    def _start_closing(self, left: int, why: str) -> None:
        """进入收尾。若还有没发生的事件，先把它们挪到接下来几轮（每隔一轮一个），发生完再收尾。"""
        pending = self.pending_events()
        if pending and self.defer_close_until is None and self.abrupt_at is None:
            # 只把"适合发生在收尾前"的最近一个事件提前，其余取消：把哭泣之类挤到收尾前比少一个事件更假
            fits = [e for e in pending if e.name in CLOSING_EVENTS]
            if not fits:
                for e in pending:
                    e.fired, e.skipped = True, True
                self.log.append(f"client_turn {self.client_turns}: 取消未发生的事件 {[e.name for e in pending]}")
                self.closing, self.closing_left = True, left
                if self.closing_style == "来访者先走" and self.abrupt_at is None:
                    self.closing_left = 99
                self.await_client_close = self.ending in CLIENT_LEADS_CLOSE and why != "咨询师开始收尾"
                self.log.append(f"client_turn {self.client_turns}: {why}（{self.closing_style}）")
                return
            first, rest = fits[0], [e for e in pending if e is not fits[0]]
            first.at_turn = self.client_turns + 1
            for e in rest:
                e.fired = True
                e.skipped = True
            self.defer_close_until = self.client_turns + 3
            self.log.append(f"client_turn {self.client_turns}: 收尾推迟（{why}），先发生 {first.name}；取消 {[e.name for e in rest]}")
            return
        self.closing, self.closing_left = True, left
        if self.closing_style == "来访者先走" and self.abrupt_at is None:
            self.closing_left = 99          # 由来访者那一轮结束，不让咨询师的收尾倒计时抢先
        self.await_client_close = self.ending in CLIENT_LEADS_CLOSE and why != "咨询师开始收尾"
        self.log.append(f"client_turn {self.client_turns}: {why}（{self.closing_style}）")

    @property
    def counselor_closing(self) -> bool:
        """咨询师这一侧是否已经知道在收尾。"""
        return self.closing and not self.await_client_close

    def after_client(self, meta: dict, text: str = "") -> bool:
        """返回 True 表示会谈到此结束。"""
        self.client_turns += 1
        if self.await_client_close:
            self.await_client_close = False   # 来访者这一轮已经拿到了"想结束"的提示
        plan = meta.get("plan", {})
        if plan.get("main_concern_raised"):
            self.main_concern_raised = True
        if self.abrupt_at is not None and self.client_turns >= self.abrupt_at:
            self.ended_by = "client_hangup"
            return True
        if self.final_goodbye:
            self.ended_by = "closed"
            return True
        if self.closing and not self.risk_followup and RISK_TALK.search(text):
            # 收尾时才冒出来的风险：延长两到三轮，让咨询师先跟进（不再按原计划直接道别）
            self.risk_followup = True
            if self.closing_left < 99:
                self.closing_left = max(self.closing_left, 0) + self.rng.randint(2, 3)
            self.log.append(f"client_turn {self.client_turns}: 收尾时出现风险信号，延长收尾")
        self.wants_end_streak = self.wants_end_streak + 1 if plan.get("wants_to_end") else 0
        if not self.closing:
            if self.defer_close_until is not None and self.client_turns >= self.defer_close_until and not self.pending_events():
                self._start_closing(self.rng.randint(2, 3), "推迟的收尾开始")
            elif self.defer_close_until is None:
                early_ok = self.ending in EARLY_ENDINGS or self.client_turns >= max(6, round(self.target * 0.25))
                if self.client_turns >= round(self.target * 0.85) or (self.wants_end_streak >= 2 and early_ok):
                    self._start_closing(self.rng.randint(2, 4), f"进入收尾（{self.ending}）")
                elif self.session_sec and self.elapsed >= self.session_sec - 5 * 60:
                    self._start_closing(self.rng.randint(1, 3), "时间到，进入收尾")
        if self.closing and self.closing_style == "来访者先走" and self.leave_note_given:
            self.ended_by = "client_left"
            return True
        if self.client_turns >= int(self.target * 1.5):
            self.ended_by = "hard_cap"
            return True
        return False

    def wants_double_text(self) -> bool:
        """文字聊天里来访者连发两轮（对方还没回就又发）。收尾阶段不连发。"""
        return not self.closing and self.client_turns >= 2 and self.rng.random() < self.p_double_text

    def after_counselor(self, meta: dict) -> bool:
        time_ok = self.session_sec and self.elapsed >= self.session_sec * 0.8
        if (meta.get("plan", {}).get("close_now") and not self.closing and self.defer_close_until is None
                and self.client_turns >= 6 and (self.client_turns >= self.target * 0.5 or time_ok)):
            self._start_closing(self.rng.randint(1, 2), "咨询师开始收尾")
        if self.counselor_closing:
            self.closing_left -= 1
            if self.closing_left <= 0:
                # 真实的电话/会谈多数是来访者回一句「好，拜拜」才结束，不是停在咨询师的话上
                if self.closing_style != "来访者先走" and self.rng.random() < FINAL_GOODBYE_P.get(self.sk.modality, 0.8):
                    self.final_goodbye = True
                    self.log.append(f"client_turn {self.client_turns}: 等来访者道别")
                    return False
                self.ended_by = "closed"
                return True
        return False
