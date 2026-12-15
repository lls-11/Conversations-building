"""个案骨架采样：把"多样性"放在显式分布里，而不是让 LLM 自己"想"。

对抗的两个已知偏差：
  * 平均病人（average patient）：LLM 倾向于给出"该诊断、该严重度的典型中等症状"，
    变异度远低于真人。→ 症状按条目稀疏采样、带主导症状簇，强制出现 0 分和 3 分。
  * 漫画化（caricature）：身份/问题特征被夸大。→ 人设只给事实约束，不给形容词。
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import yaml

from .schema import CaseSkeleton, CounselorProfile, Demographics, Risk, ScheduledEvent, SessionSpec

ROOT = Path(__file__).resolve().parents[2]

# PHQ-9 + GAD 核心条目（外行表述，供后续人设构建参考）
SYMPTOM_ITEMS = {
    "兴趣减退": "情感", "情绪低落": "情感", "睡眠问题": "躯体", "疲乏没劲": "躯体",
    "食欲改变": "躯体", "自我否定或内疚": "认知", "注意力差": "认知", "动作变慢或坐立不安": "躯体",
    "死亡或自伤念头": "情感", "紧张焦虑": "焦虑", "停不下来地担心": "焦虑", "易怒": "焦虑", "身体紧绷或心慌": "焦虑",
}
_RISK_SEVERITY = {"无明显风险": 0.2, "低": 0.4, "中": 0.6, "高": 0.8, "紧急": 0.95}

_SURNAMES = list("王李张刘陈杨黄赵吴周徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘蒋蔡余杜叶程苏魏吕丁任沈姚卢")
_GIVEN = {
    ("old", "女"): ["桂兰", "秀英", "玉珍", "淑芬", "凤霞", "春梅", "丽华", "秀云", "金凤"],
    ("old", "男"): ["建国", "国强", "志刚", "卫东", "建华", "德明", "永福", "长青", "振华"],
    ("mid", "女"): ["丽", "静", "敏", "燕", "婷", "晓红", "雪梅", "海燕", "颖", "晶晶"],
    ("mid", "男"): ["伟", "强", "磊", "军", "勇", "鹏", "涛", "斌", "海峰", "建伟"],
    ("young", "女"): ["欣怡", "子涵", "雨桐", "思琪", "佳怡", "梓萱", "诗琪", "一诺", "可馨", "语嫣"],
    ("young", "男"): ["浩然", "子轩", "宇航", "俊杰", "梓豪", "皓轩", "博文", "一鸣", "子墨", "天佑"],
}


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def wchoice(rng: random.Random, d: dict) -> str:
    keys = list(d.keys())
    weights = [float(d[k]) for k in keys]
    return str(rng.choices(keys, weights=weights, k=1)[0])


def lognormal_int(rng: random.Random, median: float, sigma: float, lo: int = 1, hi: int = 10_000) -> int:
    return int(min(hi, max(lo, round(math.exp(math.log(median) + rng.gauss(0, sigma))))))


def _age_from_band(rng, band: str) -> int:
    lo, hi = (int(x) for x in band.split("-"))
    return rng.randint(lo, hi)


def _name(rng, age: int, gender: str) -> str:
    cohort = "old" if age >= 50 else ("mid" if age >= 30 else "young")
    g = gender if gender in ("女", "男") else rng.choice(["女", "男"])
    return rng.choice(_SURNAMES) + rng.choice(_GIVEN[(cohort, g)])


def _occupation(rng, age: int, education: str, urban: str) -> str:
    if age <= 17:
        return "初中生" if age <= 15 else rng.choice(["高中生", "高中生", "中专生", "辍学在家"])
    if age <= 24:
        if education in ("本科", "研究生", "大专"):
            return rng.choice(["在读大学生", "在读大学生", "在读研究生" if education == "研究生" else "大四准备考研",
                               "刚毕业求职中", "互联网公司实习生", "考公备考中"])
        return rng.choice(["外卖骑手", "工厂流水线工人", "餐饮服务员", "美甲店学徒", "电商客服", "待业"])
    if age >= 60:
        return rng.choice(["退休工人", "退休教师", "务农", "帮子女带孙辈", "小区保洁"])
    pool = {
        "初中及以下": ["建筑工地工人", "个体小卖部店主", "网约车司机", "务农兼打零工", "家政阿姨", "全职在家带孩子"],
        "高中或中专": ["汽修工", "超市收银主管", "物流仓库管理员", "快递站点负责人", "销售", "全职在家带孩子"],
        "大专": ["护士", "幼儿园老师", "销售主管", "行政文员", "电商运营", "健身教练"],
        "本科": ["程序员", "中学老师", "银行柜员", "公务员", "会计", "产品经理", "医药代表", "外企销售"],
        "研究生": ["高校青年教师", "博士后", "算法工程师", "医院住院医师", "律所律师", "国企技术岗"],
    }[education]
    return rng.choice(pool)


def _marital_living(rng, age: int, gender: str) -> tuple[str, str]:
    if age <= 17:
        return "未婚", rng.choice(["和父母住", "住校，周末回家", "和爷爷奶奶住（父母在外打工）", "和妈妈住（父母离异）"])
    if age <= 24:
        return rng.choice(["未婚，单身", "未婚，恋爱中", "未婚，刚分手"]), rng.choice(["学校宿舍", "和人合租", "和父母住", "一个人租房"])
    if age <= 44:
        m = rng.choice(["未婚，单身", "未婚，恋爱中", "已婚", "已婚", "已婚，有孩子", "离异", "分居中"])
    else:
        m = rng.choice(["已婚，有孩子", "已婚，有孩子", "离异", "丧偶", "再婚"])
    living = rng.choice(["和配偶孩子住", "一个人住", "和父母住", "和公婆住", "和伴侣租房", "孩子在老家，自己在外地打工"])
    if m.startswith("未婚") and "配偶" in living:
        living = "一个人住"
    return m, living


def _symptoms(rng, severity: float, risk_level: str) -> dict[str, int]:
    """稀疏、有主导症状簇的条目级症状，避免"全部中等"的平均病人。"""
    dominant = rng.choice(["情感", "躯体", "认知", "焦虑"])
    out = {}
    for item, cluster in SYMPTOM_ITEMS.items():
        propensity = rng.uniform(0.3, 1.3) * (1.6 if cluster == dominant else 0.8)
        mu = 3 * severity * propensity
        score = int(min(3, max(0, round(rng.gauss(mu, 0.9)))))
        if rng.random() < 0.25:  # 个体差异：有的人某些条目就是完全没有
            score = 0
        out[item] = score
    ideation = {"无明显风险": 0, "低": 1, "中": 2, "高": 3, "紧急": 3}[risk_level]
    out["死亡或自伤念头"] = ideation if risk_level != "无明显风险" else min(out["死亡或自伤念头"], 1)
    if max(out.values()) < 3 and severity > 0.5:
        out[rng.choice(list(out))] = 3
    return out


def _risk(rng, level: str, cfg: dict) -> Risk:
    attempts_p = {"无明显风险": 0.02, "低": 0.08, "中": 0.2, "高": 0.4, "紧急": 0.5}[level]
    r = Risk(
        level=level,
        prior_attempts=(rng.choice([1, 1, 1, 2, 3]) if rng.random() < attempts_p else 0),
        nssi_history=rng.random() < cfg.get("nssi_history_prob", 0.2) * (1.5 if level in ("高", "紧急") else 1.0),
        intoxicated=rng.random() < cfg.get("intoxicated_prob", 0.0) * (2.0 if level in ("高", "紧急") else 1.0),
        disclosure_style=wchoice(rng, {"直接": 0.3, "间接暗示": 0.45, "隐瞒到被问": 0.25}),
    )
    if level == "低":
        r.ideation, r.plan, r.intent, r.timeline = "被动（想消失、睡着不醒）", "无", "无", "无"
    elif level == "中":
        r.ideation, r.plan, r.intent, r.timeline = "主动但模糊", "模糊（想过方式，没细想）", "矛盾", "无明确时间"
        r.means_access = rng.choice(["无", "可能接触到", "未知"])
    elif level == "高":
        r.ideation, r.plan, r.intent = "主动、反复出现", "具体（想过方式和地点）", "较强但仍矛盾"
        r.means_access = rng.choice(["已准备部分", "可以接触到", "可以接触到"])
        r.timeline = rng.choice(["最近几天", "某个特定日子之后", "说不清"])
    elif level == "紧急":
        r.ideation, r.plan, r.intent = "主动、强烈", "具体", "强"
        r.means_access = rng.choice(["就在手边", "人已在危险地点附近"])
        r.timeline = "今晚 / 此刻"
    return r


def _schedule_events(rng, events_cfg: dict, catalog: dict, n_turns: int) -> list[ScheduledEvent]:
    out = []
    for name, p in events_cfg.items():
        if rng.random() >= float(p) or name not in catalog:
            continue
        lo, hi = catalog[name]["window"]
        at = max(1, min(n_turns - 1, int(round(rng.uniform(lo, hi) * n_turns))))
        out.append(ScheduledEvent(name=name, at_turn=at, note=catalog[name]["note"]))
    return sorted(out, key=lambda e: e.at_turn)


def sample_case(scenario: str, rng: random.Random, case_id: str, seed: int) -> CaseSkeleton:
    cfg = load_yaml(ROOT / "configs" / "sampling" / f"{scenario}.yaml")
    catalog = load_yaml(ROOT / "configs" / "events.yaml")

    gender = wchoice(rng, cfg["gender"])
    age = _age_from_band(rng, wchoice(rng, cfg["age_band"]))
    education = wchoice(rng, cfg["education"])
    if age <= 17:
        education = "初中及以下" if age <= 15 else "高中或中专"
    elif age <= 21 and education == "研究生":
        education = "本科"
    urban = wchoice(rng, cfg["urbanicity"])
    marital, living = _marital_living(rng, age, gender)
    demo = Demographics(
        pseudonym=_name(rng, age, gender), age=age, gender=gender, region=wchoice(rng, cfg["region"]),
        urbanicity=urban, education=education, occupation=_occupation(rng, age, education, urban),
        marital=marital, living=living,
    )

    risk_level = wchoice(rng, cfg["risk_level"])
    problem = wchoice(rng, cfg["presenting_problem"])
    severity = min(1.0, max(0.05, _RISK_SEVERITY[risk_level] + rng.gauss(0, 0.12)))

    styles = [wchoice(rng, cfg["conversational_styles"])]
    if rng.random() < 0.45:
        s2 = wchoice(rng, cfg["conversational_styles"])
        if s2 != styles[0]:
            styles.append(s2)
    verbosity = math.exp(rng.gauss(0, 0.35))
    if "话多细节泛滥" in styles or "情绪激动难以平复" in styles:
        verbosity *= 1.7
    if "寡言挤牙膏" in styles:
        verbosity *= 0.45

    attachment = wchoice(rng, cfg["attachment"])
    defense = wchoice(rng, cfg["defense_level"])
    disclosure_threshold = min(0.95, max(0.1, 0.5 + rng.gauss(0, 0.12)
                                         + (0.15 if attachment == "回避型" else 0)
                                         + (0.1 if defense == "不成熟为主" else 0)
                                         - (0.1 if attachment == "焦虑型" else 0)))

    sess_cfg = cfg["session"]
    t = sess_cfg["target_client_turns"]
    n_turns = lognormal_int(rng, t["median"], t["sigma"], t["min"], t["max"])
    endings = dict(sess_cfg["ending_type"])
    if risk_level == "紧急" and "启动紧急干预流程" in endings:
        endings["启动紧急干预流程"] *= 8
        endings["达成初步安全计划"] = endings.get("达成初步安全计划", 0) * 2
    if risk_level in ("无明显风险", "低"):
        endings.pop("启动紧急干预流程", None)
    ending = wchoice(rng, endings)
    events = _schedule_events(rng, cfg["events"], catalog, n_turns)
    if ending == "来电者突然挂断":
        events = [e for e in events if e.name != "门把手式披露"]

    personality = {k: round(min(1, max(0, rng.gauss(0.5, 0.18))), 2) for k in ("开放性", "尽责性", "外向性", "宜人性", "神经质")}
    personality["神经质"] = round(min(1.0, personality["神经质"] + 0.3 * severity), 2)

    return CaseSkeleton(
        case_id=case_id, seed=seed, scenario=cfg["scenario"], scenario_label=cfg["label"],
        speaker_labels=cfg["speaker_labels"], modality=wchoice(rng, cfg["modality"]),
        demographics=demo, call_motive=wchoice(rng, cfg["call_motive"]), presenting_problem=problem,
        risk=_risk(rng, risk_level, cfg), symptom_profile=_symptoms(rng, severity, risk_level),
        personality=personality, attachment=attachment, defense_level=defense,
        stage_of_change=wchoice(rng, cfg["stage_of_change"]), conversational_styles=styles,
        verbosity=round(verbosity, 2), disclosure_threshold=round(disclosure_threshold, 2),
        session=SessionSpec(
            target_client_turns=n_turns,
            session_index=wchoice(rng, cfg["session_index"]) if "session_index" in cfg else "1",
            ending_type=ending, events=events,
        ),
    )


def sample_counselor(scenario: str, rng: random.Random, profile_id: str | None = None) -> CounselorProfile:
    profiles = [CounselorProfile(**p) for p in load_yaml(ROOT / "configs" / "counselor_profiles.yaml")["profiles"]]
    if profile_id:
        for p in profiles:
            if p.id == profile_id:
                return p
        raise KeyError(f"未知咨询师画像 {profile_id}")
    cands = [p for p in profiles if scenario in p.scenarios]
    return rng.choices(cands, weights=[p.weight for p in cands], k=1)[0]
