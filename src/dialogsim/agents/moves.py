"""话轮层面的"分布控制"：把"咨询师这一轮做什么""来访者怎么接上一句"从 LLM 手里拿出来，在代码里按分布抽样。

为什么：三轮实测里最顽固的两类破绽都是结构性的，靠提示词说"不要这样"压不住——
  * 咨询师每轮都是「复述 + 正常化 + 提问」三段式（8/8 个案例被判别器指出）。
    真实咨询师的话轮多数只做一件事：嗯一声、重复一个词、问一句、或者沉默。
  * 来访者每轮都精确回答咨询师刚问的问题，共情总被接住（6/8）。
    真实来访者常常只接一半、接着自己的话头说、纠正对方的说法、敷衍、反问。
LLM 自己选的时候总是选"最合作"的那个。所以和个案骨架一样，这里先在代码里按分布抽，再让 LLM 去实现。

⚠ 各权重是按临床经验给的占位值，需要用真实逐字稿标注（例如 Hill 助人技术分类）后校准。
"""
from __future__ import annotations

import random

# ---------------------------------------------------------------- 咨询师：单一功能的话轮
COUNSELOR_MOVES: dict[str, dict] = {
    "最小鼓励": {"desc": "只说「嗯」「是」「然后呢」「你说」这一类，让对方接着说", "question": False, "short": True},
    "复述": {"desc": "只重复对方刚才用过的一两个词或半句话，不加解释、不加评价", "question": False, "short": True},
    "情感反映": {"desc": "用平常话试探地说出你听到的对方的感受，一句话，可以说错", "question": False},
    "内容简述": {"desc": "用自己的话简单说回对方刚讲的事里的一个点（只挑一个，不要把几件事并排念一遍），不加感受和道理", "question": False},
    "开放式提问": {"desc": "只问一个开放的问题（怎么、什么样、后来呢），不铺垫", "question": True},
    "封闭式提问": {"desc": "只问一个具体的、能简单回答的问题（几点、多久、是不是、在哪）", "question": True},
    "澄清": {"desc": "问对方刚用的某个词具体是什么意思，或者确认你有没有听对", "question": True},
    "沉默等待": {"desc": "不说话，或者只说「嗯……」「不着急」，等对方", "question": False, "short": True},
    "正常化": {"desc": "一句话说这种反应/处境很多人都会有，不展开", "question": False},
    "提供信息": {"desc": "说明一个事实性的东西（服务怎么回事、流程、资源、怎么联系），说完就停", "question": False},
    "鼓励肯定": {"desc": "简单肯定对方做的某件具体的事，一句话，不夸张", "question": False},
    "建议": {"desc": "提一个具体的建议或办法", "question": False},
    "聚焦当下": {"desc": "把话题拉到此刻、今晚、接下来几个小时", "question": True},
    "自我暴露": {"desc": "很简短地说一句你自己的感受或经历，然后把话题还给对方", "question": False},
    "简短总结": {"desc": "用你自己的话把对方说过的两件事连起来说一句（只连两件，不要逐项罗列、不要用顿号并列），不下结论", "question": False},
    "面质": {"desc": "温和地指出对方前后说法不太一样，或者说的和表现的不一样", "question": False},
    "解释": {"desc": "试探性地说出你的一个理解（「我在想……会不会……」），说完等对方反应", "question": False},
    "此时此地": {"desc": "说你注意到的此刻你们之间的事（「你刚才说到这儿停了一下」）", "question": False},
    "结构化": {"desc": "安排一下今天怎么谈、回顾一下上次的作业或议程", "question": False},
}

# 各画像的默认分布（若 counselor_profiles.yaml 里给了 moves 就用那个）
DEFAULT_MOVES: dict[str, dict[str, float]] = {
    "hotline_novice": {"最小鼓励": .14, "复述": .10, "情感反映": .10, "内容简述": .06, "开放式提问": .15, "封闭式提问": .12,
                       "澄清": .05, "沉默等待": .03, "正常化": .08, "提供信息": .05, "鼓励肯定": .05, "建议": .05, "聚焦当下": .02},
    "hotline_experienced": {"最小鼓励": .22, "复述": .14, "情感反映": .10, "内容简述": .05, "开放式提问": .12, "封闭式提问": .08,
                            "澄清": .08, "沉默等待": .08, "正常化": .03, "提供信息": .03, "聚焦当下": .05, "鼓励肯定": .02},
    "crisis_senior": {"最小鼓励": .24, "复述": .14, "情感反映": .08, "开放式提问": .10, "封闭式提问": .08, "澄清": .08,
                      "沉默等待": .10, "聚焦当下": .10, "提供信息": .03, "面质": .03, "自我暴露": .02},
    "counselor_person_centered_mid": {"最小鼓励": .18, "复述": .14, "情感反映": .22, "内容简述": .08, "开放式提问": .10,
                                      "澄清": .08, "沉默等待": .10, "正常化": .03, "封闭式提问": .03, "简短总结": .04},
    "counselor_cbt_mid": {"最小鼓励": .12, "复述": .08, "情感反映": .08, "开放式提问": .16, "封闭式提问": .12, "澄清": .08,
                          "内容简述": .06, "简短总结": .06, "提供信息": .08, "结构化": .08, "建议": .05, "鼓励肯定": .03},
    "counselor_psychodynamic_senior": {"最小鼓励": .22, "沉默等待": .16, "复述": .12, "情感反映": .10, "澄清": .10,
                                       "开放式提问": .08, "解释": .08, "面质": .06, "此时此地": .08},
    "counselor_integrative_novice": {"最小鼓励": .12, "复述": .08, "情感反映": .12, "内容简述": .08, "开放式提问": .16,
                                     "封闭式提问": .10, "正常化": .07, "简短总结": .07, "建议": .06, "鼓励肯定": .06,
                                     "提供信息": .04, "自我暴露": .02},
}
FALLBACK_MOVES = DEFAULT_MOVES["hotline_experienced"]
# 少用的做法：用过之后要隔几轮才能再用（判别器：「同一段摘要模板重放了三次」）
COOLDOWN = {"简短总结": 8, "自我暴露": 10, "建议": 8, "解释": 5, "面质": 5, "结构化": 8, "正常化": 8, "鼓励肯定": 3,
            "提供信息": 6}
INTERPRETIVE = {"情感反映", "解释", "面质", "此时此地", "正常化", "简短总结"}


def _wchoice(rng: random.Random, weights: dict[str, float]) -> str:
    items = [(k, w) for k, w in weights.items() if w > 0]
    r = rng.random() * sum(w for _, w in items)
    acc = 0.0
    for k, w in items:
        acc += w
        if r < acc:
            return k
    return items[-1][0]


SHORT_SCALE = 0.85     # v4：咨询师极简话轮占 36–47%（参照约 20–25%），判别器指出「空话轮占近一半」「语言能力忽高忽低」
EARLY_BOOST = {"开放式提问": 2.0, "封闭式提问": 1.3, "结构化": 1.5, "提供信息": 1.3, "建议": 0.2, "自我暴露": 0.0,
               "最小鼓励": 0.6, "复述": 0.4, "沉默等待": 0.5, "解释": 0.0, "面质": 0.0, "此时此地": 0.0, "简短总结": 0.0}


def sample_counselor_move(rng: random.Random, weights: dict[str, float] | None, history: list[str],
                          client_asked: bool, client_minimal: bool = False, early: bool = False) -> str:
    """抽本轮咨询师动作。history 是此前各轮的动作（最近的在最后）。

    约束：同一动作不连用三次；最近三轮里已有两次提问，提问类降权；对方刚问了问题，多半先回答。
    """
    if client_asked and rng.random() < 0.75:
        return "回答对方的问题"
    w = dict(weights or FALLBACK_MOVES)
    for k in w:
        if COUNSELOR_MOVES.get(k, {}).get("short"):
            w[k] *= SHORT_SCALE
    if not early and "提供信息" in w:
        w["提供信息"] *= 0.25   # 对方没问也不是开头，凭空"说明一个事实"很突兀（子 agent 试跑：只能现编会谈剩余时间、朋友圈机制）
    if early:   # 刚开始：真实咨询师/接线员先要了解情况，主要在问；不会一上来就复读、解释、面质
        for k, f in EARLY_BOOST.items():
            if k in w:
                w[k] *= f
    if len(history) >= 2 and history[-1] == history[-2] and history[-1] in w:
        w[history[-1]] = 0.0
    for m, gap in COOLDOWN.items():
        if m in w and m in history[-gap:]:
            w[m] = 0.0
    if client_minimal:   # 对方只回了个「嗯」：再回一个「嗯」就成了互相嗯来嗯去（v4 实测连着三轮）
        for k in w:
            if COUNSELOR_MOVES.get(k, {}).get("short"):
                w[k] *= 0.5
    recent_q = sum(1 for m in history[-3:] if COUNSELOR_MOVES.get(m, {}).get("question"))
    if recent_q >= 2:
        for k in w:
            if COUNSELOR_MOVES.get(k, {}).get("question"):
                w[k] *= 0.3
    return _wchoice(rng, w)


SPECIAL_MOVES = {
    "回答对方的问题": "对方刚问了你一个问题：先简短回答它（可以只答一部分、可以说不方便说），不要绕开",
    "接过话头": "对方在等你问、不知道从哪说起：你来起个头，问一个具体好答的问题（比如从最近一次的事、从为什么现在来问起）",
    "等对方回复": "对方好几分钟没回你上一条：发一句很短的话（问还在不在、说不着急慢慢想、或者把刚才的问题换个容易答的说法），不要接着往下谈别的",
    "回应对方的不满": "对方刚才对你的回应方式有意见：简单认一下或解释一句（不要长篇道歉、不要分析对方），然后把话题还给对方",
}


def move_desc(move: str) -> str:
    if move in SPECIAL_MOVES:
        return SPECIAL_MOVES[move]
    return COUNSELOR_MOVES.get(move, {}).get("desc", "")


def is_question_move(move: str) -> bool:
    return bool(COUNSELOR_MOVES.get(move, {}).get("question"))


# ---------------------------------------------------------------- 来访者：怎么接上一句
UPTAKES: dict[str, str] = {
    "直接接": "顺着对方刚才的话回应（回答问题、接住那个词）",
    "只接一半": "只回应对方话里的一部分，另一部分（尤其是你不想碰的）直接跳过不提",
    "接自己的话头": "基本不接对方这句，接着说你自己前面没说完的、或者心里一直惦记的事",
    "不认同": "觉得对方说得不对、说重了或者没懂你，用你自己的方式表达出来（针对对方说的内容，不是去点评对方的说话技巧）",
    "听岔": "你理解偏了对方的意思，按你以为的意思去回应（你自己没意识到）",
    "敷衍": "随口应付一下：「嗯」「可能吧」「不知道」「还行」，不展开",
    "反问": "不直接回答，反过来问对方一句（「你问这个干嘛」「那你觉得呢」「那咋办嘛」）",
    "绕开": "岔开话题，说点别的（可能是无关的琐事），回避对方这句",
}
BASE_UPTAKE = {"直接接": .42, "只接一半": .14, "接自己的话头": .12, "不认同": .08, "听岔": .04, "敷衍": .10, "反问": .05, "绕开": .05}
STYLE_UPTAKE = {
    "绕圈跑题": {"接自己的话头": 2.0, "绕开": 1.5},
    "讨好顺从": {"直接接": 1.3, "不认同": 0.4, "反问": 0.5},
    "防御带刺": {"不认同": 2.0, "反问": 2.0, "直接接": 0.8},
    "寡言挤牙膏": {"敷衍": 2.2, "接自己的话头": 0.5},
    "话多细节泛滥": {"接自己的话头": 1.8, "敷衍": 0.4},
    "理智化讲道理": {"不认同": 1.3, "接自己的话头": 1.2},
    "自嘲轻描淡写": {"敷衍": 1.3, "绕开": 1.3},
    "情绪激动难以平复": {"接自己的话头": 1.6, "听岔": 1.3},
    "混乱前后矛盾": {"听岔": 2.0, "接自己的话头": 1.4},
    "平铺直叙": {"直接接": 1.2},
}


def sample_uptake(rng: random.Random, styles: list[str], state: dict, counselor_move: str | None,
                  counselor_text: str) -> str:
    w = dict(BASE_UPTAKE)
    for s in styles or []:
        for k, f in STYLE_UPTAKE.get(s, {}).items():
            w[k] *= f
    trust = state.get("trust", 5)
    if isinstance(trust, (int, float)):
        if trust <= 3:
            for k, f in {"敷衍": 1.6, "绕开": 1.5, "不认同": 1.3, "反问": 1.4, "直接接": 0.8}.items():
                w[k] *= f
        elif trust >= 7:
            w["直接接"] *= 1.2
    if counselor_move in INTERPRETIVE:
        w["不认同"] *= 1.8          # 共情和解释并不总被接住
    if counselor_move in ("最小鼓励", "沉默等待", "复述"):
        w["接自己的话头"] *= 1.5    # 对方只是嗯了一声，本来就该自己接着说
        w["听岔"] *= 0.2
        w["反问"] *= 0.3
        w["不认同"] *= 0.25         # 对方只嗯了一声，没什么可不认同的；否则就成了「你光嗯一声是啥意思」（v4 202 连着 7 轮）
    if len(counselor_text) < 8:
        w["听岔"] *= 0.3
    if counselor_text.count("？") + counselor_text.count("?") >= 2:
        w["只接一半"] *= 3.0        # 一口气被问了好几个，真人一般只答其中一个（Claude 评审：三问三答、按顺序）
    return _wchoice(rng, w)


def uptake_desc(u: str) -> str:
    return UPTAKES.get(u, "")
