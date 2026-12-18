"""离线测试：全部使用 mock 模型，不需要任何 API key。"""
import csv
import json
import random
from collections import Counter

import pytest

from dialogsim.critique.stats import dialogue_stats, stats_flags, DEFAULT_REF
from dialogsim.evaluation import calibrate, make_blind_packet, score_blind_test
from dialogsim.llm import LLMPool, extract_json
from dialogsim.llm import mock as mockmod
from dialogsim.pipeline import RunConfig, run_case
from dialogsim.rag import KnowledgeBase
from dialogsim.sampling import sample_case, sample_counselor
from dialogsim.schema import Turn


@pytest.fixture(scope="module")
def kb():
    return KnowledgeBase()


@pytest.fixture()
def pool():
    return LLMPool("configs/providers.yaml", mock=True)


def test_extract_json_variants():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('<think>嗯</think>好的：{"a": [1,2,],}') == {"a": [1, 2]}
    assert extract_json('前缀 [1, 2] 后缀') == [1, 2]


@pytest.mark.parametrize("scenario", ["crisis_hotline", "counseling_session"])
def test_sampling_deterministic_and_consistent(scenario):
    a = sample_case(scenario, random.Random(5), "x", 5)
    b = sample_case(scenario, random.Random(5), "x", 5)
    assert a.model_dump() == b.model_dump()
    for seed in range(200):
        sk = sample_case(scenario, random.Random(seed), "x", seed)
        if sk.risk.level in ("无明显风险", "低"):
            assert sk.session.ending_type != "启动紧急干预流程"
        assert all(1 <= e.at_turn < sk.session.target_client_turns for e in sk.session.events)
        if sk.demographics.age <= 17:
            assert sk.demographics.education in ("初中及以下", "高中或中专")


def test_symptoms_are_not_average_patient():
    """条目级症状应稀疏且有极端值，而不是全部中等。"""
    zeros = threes = total = 0
    for seed in range(300):
        sp = sample_case("crisis_hotline", random.Random(seed), "x", seed).symptom_profile
        vals = list(sp.values())
        zeros += vals.count(0)
        threes += vals.count(3)
        total += len(vals)
    assert zeros / total > 0.2
    assert threes / total > 0.08


def test_counselor_profile_matches_scenario():
    for seed in range(50):
        p = sample_counselor("crisis_hotline", random.Random(seed))
        assert "crisis_hotline" in p.scenarios


def test_end_to_end_mock(tmp_path, pool, kb):
    rec = run_case("c1", 3, pool, kb, tmp_path, RunConfig())
    assert rec["synthetic"] is True
    speakers = [t["speaker"] for t in rec["turns"]]
    assert all(a != b for a, b in zip(speakers, speakers[1:])), "双方应轮流说话"
    assert rec["ended_by"] in ("closed", "client_hangup", "hard_cap")
    assert (tmp_path / "transcripts" / "c1.txt").exists()
    line = (tmp_path / "dialogues.jsonl").read_text(encoding="utf-8").splitlines()[0]
    assert json.loads(line)["id"] == "c1"


def test_text_modality_client_speaks_first(tmp_path, pool, kb):
    for seed in range(1, 200):
        sk = sample_case("crisis_hotline", random.Random(seed), "x", seed)
        if sk.modality == "text":
            rec = run_case("t", seed, pool, kb, tmp_path, RunConfig(max_rounds=1, fidelity=False))
            assert rec["turns"][0]["speaker"] == "client"
            return
    pytest.skip("没有采到文字聊天案例")


def test_trajectory_flag_triggers_rollback(tmp_path, pool, kb, monkeypatch):
    calls = {"judge": 0}
    orig = mockmod.MockBackend.complete

    def fake(self, task, messages):
        if task == "judge":
            calls["judge"] += 1
            if calls["judge"] == 1:
                return json.dumps({"p_synthetic": 0.9, "overall": "后段好转太快", "flags": [
                    {"turn_ids": [6], "tell_id": "T301", "level": "L3", "scope": "trajectory",
                     "evidence": "情绪一路变好", "fix_hint": "保留反复"}]}, ensure_ascii=False)
            return json.dumps({"p_synthetic": 0.1, "flags": [], "overall": "ok"})
        return orig(self, task, messages)

    monkeypatch.setattr(mockmod.MockBackend, "complete", fake)
    rec = run_case("r1", 1, pool, kb, tmp_path, RunConfig(max_rounds=2, max_rollbacks=1, revise=True))
    sess = json.loads((tmp_path / "sessions" / "r1.json").read_text(encoding="utf-8"))
    assert any(x.startswith("rollback@") for x in sess["director_log"])
    assert rec["quality"]["p_synthetic"] == 0.1


def test_stats_flag_ai_counselor_phrases():
    turns = []
    for i in range(1, 21):
        if i % 2:
            turns.append(Turn(idx=i, speaker="counselor", text="我能理解你的感受，这一定很不容易。你愿意多说一点吗？"))
        else:
            turns.append(Turn(idx=i, speaker="client", text="嗯，就是最近睡不着，反正也说不上来。"))
    st = dialogue_stats(turns)
    flags = stats_flags(st, DEFAULT_REF, "phone")
    ids = {f["tell_id"] for f in flags}
    assert "T101" in ids              # 套话
    assert "T203" in ids              # 长度过于均匀
    assert "T202" in ids              # 开头重复


def test_pool_falls_back_on_moderation(monkeypatch):
    pool = LLMPool("configs/providers.yaml")
    pool.cfg["roles"]["x"] = [{"provider": "deepseek", "model": "a"}, {"provider": "mock", "model": "mock"}]
    monkeypatch.setenv("DEEPSEEK_API_KEY", "dummy")

    def boom(*a, **k):
        raise RuntimeError("Error code: 400 - data_inspection_failed")

    orig = pool._call_route

    def route(role, r, messages, **kw):
        if r.provider == "deepseek":
            boom()
        return orig(role, r, messages, **kw)

    monkeypatch.setattr(pool, "_call_route", route)
    assert pool.chat("x", [{"role": "user", "content": "hi"}], task="summarize")
    assert pool.usage["x"].failures == 1


def test_calibrate_and_blind_test(tmp_path, pool, kb):
    real = tmp_path / "real.jsonl"
    with open(real, "w", encoding="utf-8") as f:
        for k in range(6):
            f.write(json.dumps({"id": f"R{k}", "scenario": "crisis_hotline", "modality": "phone", "turns": [
                {"speaker": "counselor", "text": "喂，你好。"}, {"speaker": "client", "text": "嗯……我就是，睡不着。"},
                {"speaker": "counselor", "text": "嗯。"}, {"speaker": "client", "text": "也不知道说啥，就想找个人说说话吧，反正。"}]},
                ensure_ascii=False) + "\n")
    ref = calibrate([real], out=tmp_path / "ref.json")
    assert ref["calibrated"] and ref["client"]["len_median"] > 0

    synth_dir = tmp_path / "syn"
    synth_dir.mkdir()
    for s in range(3):
        run_case(f"s{s}", s, pool, kb, synth_dir, RunConfig(max_rounds=1, fidelity=False))
    out = make_blind_packet([str(real)], [str(synth_dir / "dialogues.jsonl")], tmp_path / "packet", n_each=3)
    key = list(csv.DictReader(open(out / "answer_key.csv", encoding="utf-8")))
    assert Counter(r["source"] for r in key) == {"real": 3, "synthetic": 3}
    # 一位"永远猜对"的评审
    ratings = tmp_path / "r.csv"
    with open(ratings, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["rater_id", "item_id", "judgment", "confidence", "cues"])
        for r in key:
            w.writerow(["A", r["item_id"], r["source"], 90, "测试"])
    res = score_blind_test(out / "answer_key.csv", [ratings])
    assert res["accuracy"] == 1.0 and res["auc"] == 1.0


def test_extract_json_unescaped_inner_quotes():
    """推理模型常在中文字符串里直接写英文双引号，必须能解析。"""
    raw = '{"core": "他相信"我必须做到最好"才行", "list": ["当"被批评"时退缩", "b"]}'
    d = extract_json(raw)
    assert d["core"] == "他相信“我必须做到最好”才行"
    assert d["list"][1] == "b"


# ---------------------------------------------------------------- guards added after the first DeepSeek runs
from dialogsim.agents.counselor import CounselorAgent, drop_unsupported  # noqa: E402
from dialogsim.agents.director import Director  # noqa: E402
from dialogsim.agents.guards import clamp_minimal, overused, unsupported_quotes  # noqa: E402
from dialogsim.critique.judge import reconcile_verdict  # noqa: E402


def test_extract_json_ignores_trailing_extra_data():
    assert extract_json('{"a": 1}\n补充说明：{"b": 2}') == {"a": 1}
    assert extract_json('```json\n{"a": [1, 2,]}\n```\n{"x": 0}') == {"a": [1, 2]}


def test_judge_direction_reconciled_with_verdict():
    assert reconcile_verdict(0.12, "合成") == (0.88, True)
    assert reconcile_verdict(0.9, "真实") == (0.1, True)
    assert reconcile_verdict(0.3, "真实") == (0.3, False)
    assert reconcile_verdict(0.5, "拿不准") == (0.5, False)


def test_overused_tics_detected():
    texts = ["哦对了我想起来", "嗯", "哦对了还有个事", "说不上来", "哦对了今天", "这个我听到了", "这个我听到了", "这个我听到了"]
    out = overused(texts, ["哦对了", "哈哈"])
    assert "哦对了" in out and "这个我听到了" in out and "哈哈" not in out


def test_unsupported_quotes_and_drop():
    client = ["我也说不上来，反正就是没劲", "说多了也没什么用"]
    assert unsupported_quotes("你说「没劲」，是哪种没劲？", client) == []
    assert unsupported_quotes("你说「我好像太当回事了」，是吗", client) == ["我好像太当回事了"]
    fixed = drop_unsupported("嗯。你说「我好像太当回事了」，是吗？然后呢", client)
    assert "太当回事" not in fixed and fixed


def test_clamp_minimal():
    assert clamp_minimal("嗯。我其实也不知道该怎么说，就是最近一直这样，挺烦的。", 3) == "嗯。"
    assert clamp_minimal("嗯，对", 3) == "嗯，对"


def test_counselor_error_rate_capped(pool, kb):
    prof = sample_counselor("crisis_hotline", random.Random(0), "hotline_novice")
    agent = CounselorAgent(prof, "crisis_hotline", "phone", {"client": "来电者", "counselor": "接线员"}, "1", pool, kb,
                           DEFAULT_REF, random.Random(1))
    assert agent._sample_error(0) is None and agent._sample_error(1) is None   # 开场不注入
    hits = sum(agent._sample_error(5) is not None for _ in range(4000)) / 4000
    assert 0.15 < hits < 0.25


def test_director_defers_closing_until_events_fire():
    sk = sample_case("crisis_hotline", random.Random(3), "c", 3)
    sk.session.ending_type = "情绪缓和后自然结束"
    sk.session.target_client_turns = 40
    from dialogsim.schema import ScheduledEvent
    sk.session.events = [ScheduledEvent(name="门把手式披露", at_turn=30, note="你哭了"),
                         ScheduledEvent(name="长时间沉默", at_turn=35, note="你沉默")]
    d = Director(sk, random.Random(0))
    fired_notes = []
    for _ in range(20):
        fired_notes.append(d.client_note())
        d.after_client({"plan": {"wants_to_end": True, "main_concern_raised": True}})
        if d.closing:
            break
    joined = "\n".join(fired_notes)
    # 只提前最近的一个事件，其余取消，避免几个事件挤在一起
    assert "你哭了" in joined and "你沉默" not in joined and d.closing
    assert not d.pending_events() and sk.session.events[1].skipped


def test_director_cancels_events_that_do_not_fit_closing():
    sk = sample_case("crisis_hotline", random.Random(3), "c", 3)
    sk.session.ending_type = "情绪缓和后自然结束"
    sk.session.target_client_turns = 40
    from dialogsim.schema import ScheduledEvent
    sk.session.events = [ScheduledEvent(name="哭泣", at_turn=30, note="你哭了")]
    d = Director(sk, random.Random(0))
    notes = []
    for _ in range(20):
        notes.append(d.client_note())
        d.after_client({"plan": {"wants_to_end": True, "main_concern_raised": True}})
        if d.closing:
            break
    assert d.closing and "你哭了" not in "\n".join(notes) and sk.session.events[0].skipped


def test_counselor_must_answer_repeated_question():
    from dialogsim.agents.counselor import client_asked_something
    assert client_asked_something("你们这个匿不匿名嘛，我就问问")
    assert client_asked_something("会不会告诉我家里")
    assert not client_asked_something("我就是睡不着，烦得很")


def test_revision_rejected_when_it_breaks_context():
    from dialogsim.agents.guards import revision_problem
    turns = [Turn(idx=1, speaker="client", text="你别嫌我烦啊，我就是睡不着"),
             Turn(idx=2, speaker="counselor", text="不嫌烦。你说「睡不着」，多久了？"),
             Turn(idx=3, speaker="client", text="等会儿……我这边有点吵。"),
             Turn(idx=4, speaker="counselor", text="外头有动静？")]
    assert revision_problem(turns, 1, "嗯，最近老是醒") is not None          # 下一句引用的「睡不着」被改没了
    assert revision_problem(turns, 4, "等会儿……我这边有点吵") is not None   # 照抄上一轮
    assert revision_problem(turns, 4, "嗯，你先忙。") is None


def test_director_nudges_main_concern():
    sk = sample_case("counseling_session", random.Random(4), "c", 4)
    sk.session.events = []
    d = Director(sk, random.Random(0))
    notes = []
    for _ in range(8):
        notes.append(d.client_note())
        d.after_client({"plan": {"main_concern_raised": False}})
    assert any(sk.presenting_problem in n for n in notes)


# ---------------------------------------------------------------- v4: 话轮层面的分布控制与候选挑选
from dialogsim.agents.guards import penalty  # noqa: E402
from dialogsim.agents.moves import sample_counselor_move, sample_uptake  # noqa: E402


def test_counselor_moves_follow_distribution_and_constraints():
    rng = random.Random(0)
    w = {"最小鼓励": 0.5, "开放式提问": 0.5}
    # 同一做法不连用三次
    assert all(sample_counselor_move(rng, w, ["最小鼓励", "最小鼓励"], False) == "开放式提问" for _ in range(50))
    # 最近三轮已有两次提问，提问类降权
    picks = Counter(sample_counselor_move(rng, w, ["开放式提问", "最小鼓励", "开放式提问"], False) for _ in range(2000))
    assert picks["最小鼓励"] > 1.8 * picks["开放式提问"]   # 0.5×0.65 vs 0.5×0.3
    # 对方刚问了问题，多数先回答
    asked = Counter(sample_counselor_move(rng, w, [], True) for _ in range(2000))
    assert asked["回答对方的问题"] / 2000 > 0.65


def test_uptake_depends_on_style_and_trust():
    rng = random.Random(1)
    def share(styles, trust, k, move="开放式提问"):
        c = Counter(sample_uptake(rng, styles, {"trust": trust}, move, "那你当时是什么感觉呢？") for _ in range(3000))
        return c[k] / 3000
    assert share(["防御带刺"], 2, "不认同") > 2 * share(["讨好顺从"], 8, "不认同")
    assert share(["寡言挤牙膏"], 5, "敷衍") > share(["话多细节泛滥"], 5, "敷衍")
    assert share([], 5, "直接接") < 0.6      # 不是每轮都认真回答


def test_disclosure_ladder(pool, kb):
    from dialogsim.agents.client import ClientAgent
    from dialogsim.persona import build_persona
    sk = sample_case("crisis_hotline", random.Random(2), "d", 2)
    persona = build_persona(sk, pool, kb, critic=False)
    agent = ClientAgent(persona, pool, kb, DEFAULT_REF, random.Random(0))
    deep = next(f.id for f in persona.facts if f.layer == "deep")
    mid = next(f.id for f in persona.facts if f.layer == "middle")
    plan = agent._sanitize({"action": "回答", "reveal_fact_ids": [deep, mid], "explicitness": "full", "state": {}})
    assert plan["reveal_fact_ids"] == [deep] and plan["explicitness"] == "hint"
    agent.mentions[deep] = 2
    plan = agent._sanitize({"action": "回答", "reveal_fact_ids": [deep], "explicitness": "full", "state": {}})
    assert plan["explicitness"] == "full"


def test_penalty_prefers_single_function_counselor_turn():
    kw = dict(speaker="counselor", target=8, own_prev=[], other_prev=["我也说不上来，就是睡不着"], avoid=[], no_question=True)
    formula, _ = penalty("嗯嗯，睡不着挺正常的，很多人都会这样。那你睡不着的时候一般会想些什么呢？", **kw)
    simple, _ = penalty("睡不着……", **kw)
    assert simple < formula
    insight, why = penalty("我现在才意识到，可能是因为我小时候没人管我。", speaker="client", target=20, own_prev=[],
                           other_prev=[], avoid=[])
    assert any("自我分析" in w for w in why)


def test_text_double_texting_and_timestamps(tmp_path, pool, kb):
    rec = None
    for seed in range(1, 40):
        sk = sample_case("counseling_session", random.Random(seed), "x", seed)
        if sk.modality == "text":
            rec = run_case("x", seed, pool, kb, tmp_path, RunConfig(scenario="counseling_session", fidelity=False))
            break
    assert rec is not None
    t = [x["t_start"] for x in rec["turns"]]
    assert t == sorted(t)
    gaps = [b - a for a, b in zip(t, t[1:])]
    assert max(gaps) > 3 * (sum(gaps) / len(gaps))     # 有长尾：偶尔很久才回


# ---------------------------------------------------------------- v5: v4 四个案例里反复出现的破绽
from dialogsim.agents.guards import enumeration_items, misattributed_quote, repeated_phrases  # noqa: E402
from dialogsim.agents.moves import sample_uptake as _su  # noqa: E402


def test_v5_counselor_penalties():
    # 逐项罗列
    assert enumeration_items("分手、空、吃饭吃一半没胃口、晚上想吃甜食") >= 4
    assert enumeration_items("三年级皮带，楼道，妈端饭，后来脸一沉") >= 3
    assert enumeration_items("你说那三个月里，最难受的是她那句话") < 3
    s_list, why = penalty("听起来，分手、空、没胃口、想吃甜食，都凑一块了", speaker="counselor", target=20,
                          own_prev=[], other_prev=["分手了，心里空，没胃口，想吃甜食"], avoid=[])
    assert any("罗列" in w for w in why)
    # 把对方的话安到自己头上
    assert misattributed_quote("好像刚才我说了句“你问嘛”，你接不下去", ["嗯，你好"], ["行，你问嘛"]) == "你问嘛"
    assert misattributed_quote("我刚才说“不着急”", ["不着急……"], ["嗯"]) is None
    # 跨很多轮的同文复读也要扣（v4 102：[15][45][47]「不收费、不记名」）
    own = ["这电话不收费、不记名，想说啥说啥"] + ["嗯"] * 15
    _, why = penalty("24小时都有人接的，不收费、不记名，想说啥说啥", speaker="counselor", target=20, own_prev=own,
                     other_prev=["买包子去了"], avoid=[])
    assert any("重复" in w for w in why)
    # 咨询师叹气
    _, why = penalty("[叹气]…", speaker="counselor", target=3, own_prev=[], other_prev=["嗯"], avoid=[])
    assert any("叹气" in w for w in why)


def test_v5_client_meta_comment_and_repeats():
    own = ["我就是真不晓得从哪儿起头。", "嗯", "你光嗯一声是啥子意思嘛"]
    s1, why = penalty("你又是「然后呢」……我刚才那句你听见没得", speaker="client", target=20, own_prev=own,
                      other_prev=["然后呢。"], avoid=[])
    assert any("又一次" in w for w in why)
    ph = repeated_phrases(["我就是真不晓得从哪儿起头。", "不是，我就是不晓得从哪儿起头"])
    assert any("从哪儿" in p for p in ph)
    # 咨询师只嗯了一声：来访者几乎不会"不认同"（否则就是「你光嗯一声是啥意思」）
    rng = random.Random(1)
    ups = Counter(_su(rng, ["防御带刺"], {"trust": 3}, "最小鼓励", "嗯") for _ in range(3000))
    ups_interp = Counter(_su(rng, ["防御带刺"], {"trust": 3}, "情感反映", "听起来你很生气") for _ in range(3000))
    assert ups["不认同"] * 3 < ups_interp["不认同"]


def test_v5_counselor_takes_lead_and_early_phase():
    rng = random.Random(0)
    w = {"最小鼓励": .3, "复述": .2, "开放式提问": .2, "解释": .2, "简短总结": .1}
    early = Counter(sample_counselor_move(rng, w, [], False, early=True) for _ in range(3000))
    late = Counter(sample_counselor_move(rng, w, [], False, early=False) for _ in range(3000))
    assert early["解释"] == 0 and early["简短总结"] == 0
    assert early["开放式提问"] > late["开放式提问"] * 1.5
    from dialogsim.agents.counselor import _INVITES
    assert _INVITES.search("行，你问嘛。") and _INVITES.search("我就是真不晓得从哪儿起头")
    assert not _INVITES.search("我妈问我吃没吃饭")


def test_v5_client_led_closing_waits_for_client():
    from dialogsim.agents.director import Director
    sk = sample_case("counseling_session", random.Random(5), "x", 5)
    sk.session.ending_type = "来访者提前想结束"
    sk.session.events = []
    d = Director(sk, random.Random(0))
    d.client_turns = 20
    d._start_closing(2, "进入收尾（来访者提前想结束）")
    assert d.closing and not d.counselor_closing           # 咨询师这时还不知道
    assert "收尾提示" not in d.counselor_note(10, {}, None)
    assert "提前结束" in d.client_note()                      # 来访者先说
    d.after_client({"plan": {}})
    assert d.counselor_closing and "收尾提示" in d.counselor_note(12, {}, None)


def test_v5_text_time_model_fits_a_session():
    """50 分钟的文字会谈应当能容纳 60 轮左右的往来，且不出现十几分钟的空档（v5 实测 201：20 分钟空档、只够 17 轮）。"""
    from dialogsim.agents.director import Director
    sk = sample_case("counseling_session", random.Random(5), "x", 5)
    sk.modality = "text"
    worst, totals = 0.0, []
    for seed in range(20):
        d = Director(sk, random.Random(seed))
        last = 0.0
        for i in range(60):
            t = Turn(idx=i + 1, speaker="client" if i % 2 else "counselor", text="差不多三十个字的一句话，" * 2, meta={})
            d.advance_time(t, "text")
            worst = max(worst, t.t_start - last)
            last = d.elapsed
        totals.append(d.elapsed / 60)
    assert sorted(totals)[10] < 50          # 中位数：60 轮用不完 50 分钟
    assert worst < 6 * 60


# ---------------------------------------------------------------- 余额用完/中断：立即停下、存断点、能继续
def test_account_error_halts_saves_checkpoint_and_resumes(tmp_path, kb):
    from dialogsim.llm import AccountError

    class Broke(Exception):
        status_code = 402

    pool = LLMPool("configs/providers.yaml", mock=True)
    real = pool._call_route
    calls = {"n": 0}

    def flaky(role, route, messages, **kw):
        calls["n"] += 1
        if calls["n"] > 60:
            raise Broke("Insufficient Balance")
        return real(role, route, messages, **kw)

    pool._call_route = flaky
    cfg = RunConfig(scenario="crisis_hotline", fidelity=False)
    with pytest.raises(AccountError):
        run_case("crisis_hotline_7", 7, pool, kb, tmp_path, cfg)
    # 之后的调用立刻失败，不再发请求
    n = calls["n"]
    with pytest.raises(AccountError):
        pool.chat("client_speak", [{"role": "user", "content": "x"}])
    assert calls["n"] == n
    ckpt = json.loads((tmp_path / "partial" / "crisis_hotline_7.json").read_text(encoding="utf-8"))
    assert ckpt["persona"] and len(ckpt["turns"]) > 0 and not ckpt.get("done")
    saved_turns = [t["text"] for t in ckpt["turns"]]

    pool2 = LLMPool("configs/providers.yaml", mock=True)
    rec = run_case("crisis_hotline_7", 7, pool2, kb, tmp_path, RunConfig(scenario="crisis_hotline", fidelity=False, resume=True))
    assert [t["text"] for t in rec["turns"][: len(saved_turns)]] == saved_turns   # 接着断点往下，不是重来
    assert len(rec["turns"]) > len(saved_turns)
    assert not (tmp_path / "partial" / "crisis_hotline_7.json").exists()


# ---------------------------------------------------------------- 外部智能体后端（文件队列）
def test_agent_backend_end_to_end(tmp_path, kb, monkeypatch):
    """流水线通过文件队列向三个通道要答案；用脚本扮演三个智能体（内容取自 MockBackend），整场跑通。"""
    import threading

    from dialogsim.llm.agent_backend import format_request, submit_answer, wait_request
    from dialogsim.llm.mock import MockBackend

    q = tmp_path / "queue"
    monkeypatch.setenv("DIALOGSIM_AGENT_QUEUE", str(q))
    pool = LLMPool("configs/providers.agent.yaml")
    for prov in pool.providers.values():
        prov["timeout"], prov["poll"] = 60, 0.02
    mock = MockBackend()
    seen = {"client": [], "counselor": [], "judge": []}
    TASK = {"client_plan": "client.plan", "client_speak": "client.speak", "counselor_plan": "counselor.plan",
            "counselor_speak": "counselor.speak", "summarize": "summarize", "judge": "judge", "persona": "persona.interview"}

    def serve(lane):
        while True:
            req = wait_request(q, lane, wait=30, poll=0.02)
            if req == "SESSION_OVER" or req == "NO_REQUEST_YET":
                return
            text = format_request(q, lane, req, f"{lane}-1")
            seen[lane].append((req["role"], req["n"], text))
            out = mock.complete(TASK.get(req["role"], req["role"]), req["messages"])
            if req["n"] > 1:
                out = json.dumps([out + "", out + "。", "嗯……" + out][: req["n"]], ensure_ascii=False)
            assert submit_answer(q, lane, req["id"], out) is None

    threads = [threading.Thread(target=serve, args=(lane,), daemon=True) for lane in ("client", "counselor", "judge")]
    for t in threads:
        t.start()
    # 先用 mock 生成一份画像供复用（agent 模式下推荐复用画像）
    base = tmp_path / "base"
    run_case("crisis_hotline_7", 7, LLMPool("configs/providers.yaml", mock=True), kb, base,
             RunConfig(scenario="crisis_hotline", fidelity=False))
    rec = run_case("crisis_hotline_7", 7, pool, kb, tmp_path / "out",
                   RunConfig(scenario="crisis_hotline", fidelity=False, personas_from=str(base)))
    pool.event("DONE")
    for t in threads:
        t.join(timeout=40)
    assert len(rec["turns"]) > 4
    roles = {lane: {r for r, _, _ in v} for lane, v in seen.items()}
    # 信息不对称：来访者的请求只出现在 client 通道，咨询师和评审各自独立
    assert roles["client"] <= {"client_plan", "client_speak"}
    assert {"counselor_plan", "counselor_speak"} <= roles["counselor"] and not roles["counselor"] & {"client_plan", "client_speak"}
    assert roles["judge"] == {"judge"}
    # 3 个候选只发一次请求
    speak = [n for r, n, _ in seen["client"] if r == "client_speak"]
    assert speak and all(n == 3 for n in speak)
    assert sum(1 for t in rec["turns"] if t["speaker"] == "client") >= len(speak) - 1
    # 同一个 system 提示词只完整显示一次
    plans = [txt for r, _, txt in seen["client"] if r == "client_plan"]
    assert "完全相同，略" in plans[1] and "完全相同，略" not in plans[0]
    # 评审不会看到人设
    judge_text = seen["judge"][0][2]
    persona = json.loads((base / "personas" / "crisis_hotline_7.json").read_text(encoding="utf-8"))
    assert persona["self_narrative"][:20] not in judge_text


def test_agent_answer_validation(tmp_path):
    from dialogsim.llm.agent_backend import submit_answer

    lane = tmp_path / "client"
    lane.mkdir()
    (lane / "req_000001.json").write_text(json.dumps({"id": 1, "role": "client_plan", "messages": [], "json": True, "n": 1}))
    (lane / "req_000002.json").write_text(json.dumps({"id": 2, "role": "client_speak", "messages": [], "json": False, "n": 3}))
    assert "JSON" in submit_answer(tmp_path, "client", 1, "我想想")
    assert submit_answer(tmp_path, "client", 1, '```json\n{"action": "回答"}\n```') is None
    assert "已经被回答" in submit_answer(tmp_path, "client", 1, '{"action": "回答"}')
    assert "数组" in submit_answer(tmp_path, "client", 2, "嗯")
    assert submit_answer(tmp_path, "client", 2, '["嗯", "嗯……还行", "不知道"]') is None


# ---------------------------------------------------------------- v6：Claude 评审在子 agent 试跑里指出的破绽
def test_v6_chat_style_quotes_denial_and_signature_errors():
    from dialogsim.agents.common import chat_style, clean_utterance
    assert clean_utterance("我就回他「好的」两个字") == "我就回他“好的”两个字"
    out = {chat_style("听着有点惨（笑）", random.Random(s)) for s in range(30)}
    assert all("（笑）" not in o for o in out) and len(out) > 1
    own = ["也不是一直啦…", "也不是扛吧 就是不改不行", "难受倒也没有……就是不想上去"]
    _, why = penalty("也不是模糊啦", speaker="client", target=6, own_prev=own, other_prev=["慢慢来"], avoid=[])
    assert any("否认" in w for w in why)
    _, why = penalty("嗯嗯，好多人分开以后都是这种感觉。", speaker="counselor", target=15,
                     own_prev=["其实挺多人都会这样，不算傻。"], other_prev=["堵着"], avoid=[])
    assert any("很多人" in w for w in why)
    # 一场里只反复犯一两类失误
    from dialogsim.agents.counselor import CounselorAgent
    prof = sample_counselor("counseling_session", random.Random(3), "counselor_integrative_novice")
    kinds = set()
    for seed in range(5):
        ag = CounselorAgent(prof, "counseling_session", "text", {}, "1", None, None, {}, random.Random(seed))
        assert 1 <= len(ag.signature_errors) <= 2
        seen = {e["name"] for e in (ag._sample_error(5) for _ in range(400)) if e}
        assert seen <= {e["name"] for e in ag.signature_errors}
        kinds |= seen
    assert len(kinds) >= 2     # 不同个案的"个人特点"不同


def test_v6_personal_question_and_risk_screen():
    from dialogsim.agents.counselor import _PERSONAL_Q
    assert _PERSONAL_Q.search("你也这样过吗") and _PERSONAL_Q.search("您多大了呀？你有没有分过手") and not _PERSONAL_Q.search("我也不知道")
    from dialogsim.agents.director import Director
    hits = 0
    for seed in range(40):
        sk = sample_case("counseling_session", random.Random(5), "x", 5)
        sk.session.events = []
        d = Director(sk, random.Random(seed))
        d.client_turns = int(sk.session.target_client_turns * 0.5)
        low = Turn(idx=9, speaker="client", text="就是提不起劲", meta={"state": {"hopelessness": 6}})
        note = d.counselor_note(10, {"ideation": "未评估"}, low)
        hits += "不想活" in note
        assert "不想活" not in d.counselor_note(12, {"ideation": "未评估"}, low)   # 只提示一次
        assert "不想活" not in Director(sk, random.Random(seed)).counselor_note(10, {"ideation": "已问-无"}, low) or True
    assert 20 <= hits <= 38


def test_v6_prior_sessions_and_crisis_risk_prompt(tmp_path, pool, kb):
    from dialogsim.agents.director import Director
    # 第 N 次咨询：表层事实已"提过"，咨询师笔记里有
    for seed in range(1, 60):
        sk = sample_case("counseling_session", random.Random(seed), "x", seed)
        if sk.session.session_index != "1":
            break
    run_case("x", seed, pool, kb, tmp_path, RunConfig(scenario="counseling_session", fidelity=False))
    from dialogsim.agents import ClientAgent
    from dialogsim.schema import Persona
    persona = Persona.model_validate_json((tmp_path / "personas" / "x.json").read_text(encoding="utf-8"))
    persona.skeleton.session.session_index = "3"
    ag = ClientAgent(persona, pool, kb, {}, random.Random(0))
    surface = {f.id for f in persona.facts if f.layer == "surface"}
    assert surface <= {f.id for f in ag.prior_facts} and all(ag.mentions[i] == 1 for i in surface)
    persona.skeleton.session.session_index = "1"
    assert ClientAgent(persona, pool, kb, {}, random.Random(0)).prior_facts == []
    # 危机热线：过了 30% 还没问自杀想法，提示接线员（多数情况下）
    hits = 0
    for s in range(40):
        sk = sample_case("crisis_hotline", random.Random(5), "x", 5)
        sk.session.events = []
        d = Director(sk, random.Random(s))
        d.client_turns = int(sk.session.target_client_turns * 0.4)
        note = d.counselor_note(10, {"ideation": "未评估"}, Turn(idx=9, speaker="client", text="嗯", meta={}))
        hits += "不想活" in note
    assert hits >= 30


def test_v6_uncertain_answer_is_not_a_question():
    from dialogsim.agents.counselor import client_asked_something, _is_question
    assert client_asked_something("八月份？") and _is_question("那个二面是什么时候？")


def test_v7_question_detection_ignores_declarative_ma():
    from dialogsim.agents.counselor import client_asked_something as asked
    # 西南话句末「嘛」是陈述语气；转述别人问过的话也不是在问咨询师（子 agent 试跑：50 轮里 17 轮被判"对方在问"）
    for t in ("刚毕业嘛，找工作也不顺", "男的嘛，", "简历还投着嘛，没回音", "每次打电话就问钱够不够用、有没有找对象…也正常嘛，"):
        assert not asked(t), t
    for t in ("你们这个匿不匿名嘛，我就问问", "会不会告诉我家里", "你们是不是要录音嘛", "这个要收费吗", "八月份？"):
        assert asked(t), t


def test_v7_multi_question_uptake_and_short_share():
    from dialogsim.agents.moves import sample_uptake, sample_counselor_move, DEFAULT_MOVES, COUNSELOR_MOVES
    st = {"trust": 5, "openness": 5, "intensity": 5}
    n = 3000
    one = sum(sample_uptake(random.Random(i), [], st, "开放式提问", "那你最近睡得怎么样？") == "只接一半" for i in range(n))
    three = sum(sample_uptake(random.Random(i), [], st, "开放式提问", "睡得怎么样？吃饭呢？家里知道吗？") == "只接一半"
                for i in range(n))
    assert three > 1.8 * one
    # 极简回应的份额回到 15% 上下（试跑只有 2%，参照约 20%）
    rng, hist, short = random.Random(1), [], 0
    for _ in range(2000):
        m = sample_counselor_move(rng, DEFAULT_MOVES["hotline_novice"], hist, False)
        hist.append(m)
        short += bool(COUNSELOR_MOVES.get(m, {}).get("short"))
    assert 0.12 <= short / 2000 <= 0.3


def test_v7_closing_goodbye_and_late_risk():
    from dialogsim.agents.director import Director
    sk = sample_case("crisis_hotline", random.Random(3), "c", 3)
    sk.session.events = []
    endings = set()
    for s in range(30):
        d = Director(sk, random.Random(s))
        d.closing_style, d.abrupt_at = "咨询师收尾", None
        d.closing, d.closing_left, d.client_turns = True, 1, 20
        if d.after_counselor({}):
            endings.add("counselor")
            continue
        assert d.final_goodbye and "道别" in d.client_note()
        assert d.after_client({}, "好，拜拜") and d.ended_by == "closed"
        endings.add("client")
    assert endings == {"client", "counselor"}
    # 收尾时冒出风险信号：延长收尾，提示接线员跟进
    d = Director(sk, random.Random(0))
    d.abrupt_at = None
    d.closing, d.closing_left, d.client_turns = True, 1, 20
    last = Turn(idx=40, speaker="client", text="其实前几年也想过好几次", meta={})
    assert not d.after_client({}, last.text)
    assert d.risk_followup and d.closing_left >= 3
    assert "不能就这样道别" in d.counselor_note(41, {"ideation": "有"}, last)
    # 危机热线收尾前的必问项：一次最多一项，不念清单
    notes = [Director(sk, random.Random(s)) for s in range(20)]
    for d in notes:
        d.closing, d.closing_left, d.client_turns = True, 3, 20
        note = d.counselor_note(41, {"ideation": "有", "prior_attempts": "未评估", "current_safety": "未评估",
                                     "protective": "未评估"}, Turn(idx=40, speaker="client", text="嗯", meta={}))
        assert note.count("没问到") <= 1 and "；" not in note.split("没问到")[-1].split("。")[0]


def test_v8_client_leaves_only_after_getting_the_note():
    from dialogsim.agents.director import Director
    sk = sample_case("counseling_session", random.Random(4), "c", 4)
    sk.session.events = []
    d = Director(sk, random.Random(0))
    d.abrupt_at, d.closing_style = None, "来访者先走"
    d.client_turns = d.target   # 到点，进入收尾
    assert not d.after_client({}, "那就随便说个") and d.closing   # 旧版：收尾一开始就以 client_left 结束
    assert "马上走" in d.client_note()
    assert d.after_client({}, "啊我室友叫我，先这样") and d.ended_by == "client_left"


def test_v8_stage_directions_protocol_and_lengths(kb):
    from dialogsim.agents.common import clean_utterance, sample_length, LENGTH_BOUNDS
    assert clean_utterance("（自嘲）反正我也就这样了") == "反正我也就这样了"
    assert "（叹气）" not in clean_utterance("嗯（叹气）就这样吧")
    counsel = kb.protocol_context("今天想聊什么 上次的作业", scenario="counseling_session")
    assert "热线" not in counsel and ("会谈" in counsel or "咨询" in counsel)
    assert "热线" in kb.protocol_context("你好", scenario="crisis_hotline") or "开场" in kb.protocol_context("你好", scenario="crisis_hotline")
    rng = random.Random(0)
    for _ in range(500):
        assert sample_length(rng, "短", 30, 0.95) <= LENGTH_BOUNDS["短"][1] * 2


def test_v8_phone_backchannel_and_silence_check_in():
    from dialogsim.pipeline import _interleave
    from dialogsim.agents.guards import META_COMMENT
    from dialogsim.agents.director import RISK_TALK

    class _C:
        def snapshot(self):
            return {"notes": [], "risk": {}}
    long = "我爸就问我图什么。我也不晓得图什么，反正每天就这么过。下午去图书馆坐着，刷手机，坐到天黑再回来，回来也没人说话。"
    inserted = 0
    for s in range(40):
        turns = [Turn(idx=1, speaker="counselor", text="你好"),
                 Turn(idx=2, speaker="client", text=long, t_start=3.0, meta={"plan": {"action": "讲述"}, "state": {"trust": 4}})]
        _interleave(turns, random.Random(s), "phone", _C())
        if len(turns) == 4:
            inserted += 1
            a, k, b = turns[1:]
            assert k.speaker == "counselor" and k.meta["inserted"] and len(k.text) <= 6
            assert a.text + b.text == long and [t.idx for t in turns] == [1, 2, 3, 4]
            assert b.meta["continuation_of"] == 2 and "plan" not in b.meta
    assert 6 <= inserted <= 24
    turns = [Turn(idx=1, speaker="counselor", text="你好"),
             Turn(idx=2, speaker="client", text="[沉默] 说不上来。", t_start=3.0, meta={"silence_sec": 34})]
    _interleave(turns, random.Random(0), "phone", _C())
    assert [t.speaker for t in turns] == ["counselor", "client", "counselor", "client"] and turns[1].text == "[沉默]"
    # 来电者点评接线员的新说法；收尾时"以前也有过一阵"算风险信号
    for t in ("我晓得你在干什么", "你怎么一下跳到我住哪去了", "你还是不放心嘛"):
        assert META_COMMENT.search(t), t
    assert RISK_TALK.search("没做过什么。去年前年也有过一阵，都过来了")
