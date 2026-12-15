"""命令行入口。

  dialogsim sample   --scenario crisis_hotline -n 5            # 只看采样出的个案骨架（不调用模型）
  dialogsim persona  --scenario crisis_hotline --seed 7        # 只构建一个人设
  dialogsim run      --scenario crisis_hotline -n 20 -j 4      # 完整流程，输出到 output/run_时间戳/
  dialogsim check                                              # 检查各模型 API 能否连通
  dialogsim report   output/run_xxx/dialogues.jsonl            # 数据集层面报告（多样性、分布）
  dialogsim calibrate knowledge/exemplars/real/*.jsonl         # 用真实转录稿校准参照分布
  dialogsim blindtest make  --real ... --synthetic ... --out eval/packet_01
  dialogsim blindtest score --key eval/packet_01/answer_key.csv --ratings r1.csv r2.csv
  加 --mock 可在没有任何 API key 的情况下跑通流程（输出是占位内容）。
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]


def _pool(args):
    from .llm import LLMPool

    cfg = Path(args.config) if getattr(args, "config", None) else ROOT / "configs" / "providers.yaml"
    return LLMPool(cfg, mock=args.mock)


def cmd_sample(args):
    from .sampling import sample_case, sample_counselor

    for i in range(args.n):
        seed = args.seed + i
        rng = random.Random(seed)
        sk = sample_case(args.scenario, rng, f"case_{seed}", seed)
        prof = sample_counselor(args.scenario, rng)
        print(json.dumps({"skeleton": sk.model_dump(), "counselor": prof.id}, ensure_ascii=False, indent=1))


def cmd_persona(args):
    from .persona import build_persona
    from .rag import KnowledgeBase
    from .sampling import sample_case

    rng = random.Random(args.seed)
    sk = sample_case(args.scenario, rng, f"case_{args.seed}", args.seed)
    p = build_persona(sk, _pool(args), KnowledgeBase(), critic=not args.no_critic)
    print(p.model_dump_json(indent=1))


def cmd_run(args):
    from .evaluation import dataset_report
    from .pipeline import RunConfig, run_case
    from .rag import KnowledgeBase

    pool, kb = _pool(args), KnowledgeBase()
    cfg = RunConfig(scenario=args.scenario, counselor_profile=args.counselor, persona_critic=not args.no_critic,
                    max_rounds=max(args.rounds, 2 if args.polish else 0), accept_p=args.accept_p,
                    fidelity=not args.no_fidelity, revise=args.polish, max_rollbacks=1 if args.polish else 0,
                    personas_from=args.personas)
    out = Path(args.out) if args.out else ROOT / "output" / f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_config.json").write_text(json.dumps({**cfg.__dict__, "n": args.n, "seed": args.seed, "mock": args.mock},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")
    seeds = [args.seed + i for i in range(args.n)]
    ok = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(run_case, f"{args.scenario}_{s}", s, pool, kb, out, cfg): s for s in seeds}
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                rec = fut.result()
                ok += 1
                print(f"[ok] seed={s} turns={len(rec['turns'])} p_synthetic={rec['quality']['p_synthetic']:.2f} ({rec['seconds']}s)")
            except Exception as e:  # noqa: BLE001
                logging.exception("seed=%s 失败", s)
                print(f"[fail] seed={s}: {e}", file=sys.stderr)
    (out / "usage.json").write_text(json.dumps(pool.usage_report(), ensure_ascii=False, indent=1), encoding="utf-8")
    if ok:
        rep = dataset_report([out / "dialogues.jsonl"])
        (out / "dataset_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=dict), encoding="utf-8")
    print(f"完成 {ok}/{args.n}，输出目录：{out}")


def cmd_check(args):
    """逐个检查 providers.yaml 里配置的模型能否连通（各发一条很短的请求）。"""
    import os

    pool = _pool(args)
    seen = set()
    for role, routes in pool.cfg.get("roles", {}).items():
        for r in routes:
            key = (r["provider"], r["model"])
            if key in seen:
                continue
            seen.add(key)
            prov = pool.providers.get(r["provider"], {})
            env = prov.get("api_key_env", "")
            if prov.get("enabled") is False:
                print(f"[跳过] {r['provider']}:{r['model']}  （enabled: false）")
                continue
            if not os.environ.get(env):
                print(f"[跳过] {r['provider']}:{r['model']}  （.env 里没有 {env}）")
                continue
            from .llm.pool import Route

            route = Route(r["provider"], r["model"], {k: v for k, v in r.items() if k not in ("provider", "model")})
            route.params["max_tokens"] = 1000 if "reasoner" in r["model"] else 20  # 推理模型的思考过程也计入 max_tokens
            try:
                out = pool._call_route("check", route, [{"role": "user", "content": "只回复两个字：收到"}],
                                       task="check", json_mode=False, overrides={})
                print(f"[通过] {r['provider']}:{r['model']}  → {out.strip()[:20]}")
            except Exception as e:  # noqa: BLE001
                print(f"[失败] {r['provider']}:{r['model']}  → {str(e)[:160]}")


def cmd_report(args):
    from .evaluation import dataset_report

    print(json.dumps(dataset_report(args.paths), ensure_ascii=False, indent=1, default=dict))


def cmd_calibrate(args):
    from .evaluation import calibrate

    print(json.dumps(calibrate(args.paths), ensure_ascii=False, indent=1))


def cmd_compare(args):
    from .evaluation import compare_runs, flag_tally

    res = compare_runs(_pool(args), args.a, args.b)
    res["flags_A"], res["flags_B"] = flag_tally(args.a), flag_tally(args.b)
    text = json.dumps(res, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("pairs", "B_more_real", "A_more_real", "tie", "A", "B")}, ensure_ascii=False, indent=1))
    for c in res["cases"]:
        print(f"- {c['id']}: {c['result']}  （两次投票 {c['votes']}）")


def cmd_blindtest(args):
    from .evaluation import make_blind_packet, score_blind_test

    if args.action == "make":
        p = make_blind_packet(args.real, args.synthetic, Path(args.out), n_each=args.n, seed=args.seed)
        print(f"盲测包已生成：{p}（answer_key.csv 不要发给评审专家）")
    else:
        print(json.dumps(score_blind_test(args.key, args.ratings), ensure_ascii=False, indent=1))


def main(argv=None):
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser(prog="dialogsim", description="心理危机/咨询对话合成工作流")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--mock", action="store_true", help="使用离线假模型跑通流程（无需 API key）")
    common.add_argument("-v", "--verbose", action="store_true")
    common.add_argument("--config", default=None, help="模型池配置文件，默认 configs/providers.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("sample", parents=[common])
    p.add_argument("--scenario", default="crisis_hotline")
    p.add_argument("-n", type=int, default=3)
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("persona", parents=[common])
    p.add_argument("--scenario", default="crisis_hotline")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--no-critic", action="store_true")
    p.set_defaults(func=cmd_persona)

    p = sub.add_parser("run", parents=[common])
    p.add_argument("--scenario", default="crisis_hotline", choices=["crisis_hotline", "counseling_session"])
    p.add_argument("-n", type=int, default=1)
    p.add_argument("-j", "--jobs", type=int, default=2)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--counselor", default=None, help="指定咨询师画像 id（见 configs/counselor_profiles.yaml）")
    p.add_argument("--rounds", type=int, default=0, help="评审-修订轮数（默认 0：只做最终评审打分）")
    p.add_argument("--polish", action="store_true",
                   help="打开评审-修订-回滚循环（贵 2-3 倍；逐句修订可能让上下文接不上）")
    p.add_argument("--accept-p", type=float, default=0.35)
    p.add_argument("--no-critic", action="store_true")
    p.add_argument("--no-fidelity", action="store_true")
    p.add_argument("--personas", help="复用某次运行输出目录里的来访者画像（同 seed 对比用）")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("check", parents=[common], help="检查各模型能否连通")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("report", parents=[common])
    p.add_argument("paths", nargs="+")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("calibrate", parents=[common])
    p.add_argument("paths", nargs="+")
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("compare", parents=[common], help="同一 seed 的两个版本两两对比：哪个更像真实会谈")
    p.add_argument("--a", nargs="+", required=True, help="旧版本的输出目录")
    p.add_argument("--b", nargs="+", required=True, help="新版本的输出目录")
    p.add_argument("--out", default=None, help="把完整结果（含每对的理由）写到这个 JSON 文件")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("blindtest", parents=[common])
    p.add_argument("action", choices=["make", "score"])
    p.add_argument("--real", nargs="*", default=[])
    p.add_argument("--synthetic", nargs="*", default=[])
    p.add_argument("--out", default="eval/packet")
    p.add_argument("-n", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--key")
    p.add_argument("--ratings", nargs="*", default=[])
    p.set_defaults(func=cmd_blindtest)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
