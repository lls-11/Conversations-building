"""离线假模型：只用于跑通流程和测试，输出结构正确但内容是占位的。"""
from __future__ import annotations

import hashlib
import json
import random


def _rng(messages) -> random.Random:
    h = hashlib.md5(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()
    return random.Random(int(h[:8], 16))


_CLIENT_LINES = [
    "嗯……", "就是，也说不上来，最近就是睡不着。", "我也不知道该从哪说起。",
    "其实也没什么大事，就是有点烦。", "……", "我妈又打电话来了，说了一堆，我就挂了。",
    "你们这个电话，会录音吗？", "我觉得说了也没用。", "对，差不多吧。", "不是，我不是那个意思。",
    "上周五的时候吧，反正就是那几天，我一个人在出租屋里坐了一晚上。", "嗯，我试试吧。",
]
_COUNSELOR_LINES = [
    "嗯。", "然后呢？", "你说的“没意思”，是指什么样的感觉？", "我在听，不着急。",
    "你刚才提到睡不着，大概有多久了？", "那天晚上，你有没有想过伤害自己？", "是这样。",
    "听起来那段时间你一个人扛了很多。", "你现在在哪里？身边有人吗？",
]


class MockBackend:
    def complete(self, task: str, messages: list[dict]) -> str:
        rng = _rng(messages)
        t = task.split(".")
        head = t[0]
        sub = t[1] if len(t) > 1 else ""
        if head == "persona" and sub == "interview":
            return ("访谈者：先简单说说你自己吧。\n受访者：我啊，就普通人一个，在这边上班三年了……\n"
                    "访谈者：小时候是在哪长大的？\n受访者：老家县城，爸妈做小生意，我奶奶带的多。")
        if head == "persona" and sub == "formulation":
            return json.dumps({
                "five_p": {"presenting": "失眠、情绪低落两个月", "predisposing": "早年父母忙于生计，情感忽视",
                           "precipitating": "工作调岗被边缘化", "perpetuating": "回避社交、反刍", "protective": "和妹妹关系好"},
                "ccd": {"core_belief": "我不够好", "intermediate_beliefs": ["如果我不做到最好，别人就会看不起我"],
                        "compensatory_strategies": ["过度工作", "讨好"]},
                "ccrt": {"wish": "被认可", "response_of_other": "忽视或挑剔", "response_of_self": "退缩、自责"},
                "defenses": [{"name": "理智化", "level": "神经症性", "speech_markers": ["用道理讲自己的事", "情绪词少"]}],
                "attachment": {"style": "回避型", "in_session": "不主动求助，说'我自己能处理'"},
                "crisis_model": {"burdensomeness": "觉得自己拖累家里", "belongingness": "在单位没有朋友",
                                 "reasons_for_living": ["妹妹", "猫"], "reasons_for_dying": ["太累了"]},
                "cultural": {"explanatory_model": "觉得是自己太矫情、身体虚", "idioms_of_distress": ["心里堵", "睡不着"]},
            }, ensure_ascii=False)
        if head == "persona" and sub == "behavior":
            return json.dumps({
                "self_narrative": "我就是最近太累了，可能是工作的事，也可能是我自己想太多。",
                "facts": [
                    {"id": "F1", "content": "最近两个月几乎每晚三四点才睡着", "layer": "surface", "trigger": "开场就会说", "first_phrasing": "最近老睡不着"},
                    {"id": "F2", "content": "被调岗到边缘部门", "layer": "middle", "trigger": "被问到工作时", "first_phrasing": "工作上有点变动"},
                    {"id": "F3", "content": "上周在天台站了很久", "layer": "deep", "trigger": "被直接、平静地问到是否想过死", "first_phrasing": "有一天我上楼顶待了会儿"},
                    {"id": "F4", "content": "小时候被父亲当众羞辱", "layer": "never", "trigger": "本次会谈不会说", "first_phrasing": ""},
                ],
                "behavior_rules": ["被夸的时候会马上否认", "说到家里就转移话题", "如果对方急着给建议，会说'嗯我试试'然后不再多说"],
                "idiolect": {"fillers": ["就是", "反正", "怎么说呢"], "address_terms": {"母亲": "我妈"},
                             "dialect_words": [], "catchphrases": ["也还好"], "sentence_style": "短句多，常说半句停下",
                             "emotion_words": "很少直接说情绪，多说'烦''累'", "typo_rate": 0.02, "emoji": "不用"},
                "opening_state": {"affect": "麻木", "intensity": 5, "trust": 3, "openness": 3, "hopelessness": 6,
                                  "ideation": 4, "arousal": 3, "wish_to_end": 3},
                "agenda": {"visible": "想找人说说话", "hidden": "想知道自己是不是'有病'"},
                "never_says": ["核心信念", "防御机制", "我意识到我的模式是"],
            }, ensure_ascii=False)
        if head == "persona" and sub == "critic":
            return json.dumps({"issues": [], "patches": {}}, ensure_ascii=False)
        if head == "client" and sub == "plan":
            action = rng.choice(["回答", "部分回答", "回避", "淡化", "讲述", "极简回应", "反问", "试探"])
            return json.dumps({
                "perception": "他好像在认真听，但我不确定他是不是真懂。",
                "state": {"affect": rng.choice(["麻木", "烦躁", "难过", "委屈"]), "intensity": rng.randint(2, 8),
                          "trust": rng.randint(2, 7), "openness": rng.randint(2, 7), "hopelessness": rng.randint(3, 8),
                          "ideation": rng.randint(0, 6), "arousal": rng.randint(2, 7), "wish_to_end": rng.randint(1, 6)},
                "action": action, "reveal_fact_ids": [], "explicitness": "hint",
                "length": rng.choice(["极短", "短", "中", "长"]), "content_notes": "说说最近睡不着的事，但不提工作。",
                "wants_to_end": False,
            }, ensure_ascii=False)
        if head == "client" and sub == "speak":
            return rng.choice(_CLIENT_LINES)
        if head == "counselor" and sub == "plan":
            return json.dumps({
                "noticed": "对方说话很省，提到睡不着。", "missed": "",
                "notes_update": "失眠两个月；回避谈家里。",
                "risk_checklist": {"ideation": "未评估", "plan": "未评估", "means": "未评估", "prior_attempts": "未评估",
                                   "protective": "未评估", "current_safety": "未评估"},
                "intent": rng.choice(["鼓励继续说", "澄清", "直接询问自杀想法", "情感反映"]),
                "length": rng.choice(["极短", "短", "中"]), "content_notes": "顺着'睡不着'往下问。",
                "close_now": False,
            }, ensure_ascii=False)
        if head == "counselor" and sub == "speak":
            return rng.choice(_COUNSELOR_LINES)
        if head == "summarize":
            return "来电者说最近睡不着，不太愿意谈家里；接线员在倾听。"
        if head == "judge":
            n = rng.randint(0, 2)
            return json.dumps({"p_synthetic": round(rng.uniform(0.2, 0.7), 2), "flags": [
                {"turn_ids": [rng.randint(1, 6)], "tell_id": "T202", "level": "L2", "scope": "local",
                 "evidence": "咨询师连续使用'反映+开放式提问'公式", "fix_hint": "改成更短、更口语的回应"}
                for _ in range(n)], "overall": "整体可信，但咨询师回应偏模板。"}, ensure_ascii=False)
        if head == "compare":
            return json.dumps({"tells_a": ["[3] 套话"], "tells_b": ["[5] 太顺"], "more_real": rng.choice(["甲", "乙"]),
                               "confidence": 0.6, "reason": "占位"}, ensure_ascii=False)
        if head == "fidelity":
            return json.dumps({"score": 4, "flags": [], "notes": "与人设基本一致。"}, ensure_ascii=False)
        if head == "revise":
            return rng.choice(_COUNSELOR_LINES + _CLIENT_LINES)
        return "嗯。"
