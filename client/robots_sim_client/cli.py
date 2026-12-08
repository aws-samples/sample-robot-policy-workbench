"""rs: start, watch and compare runs; run autoresearch experiments.

    rs run so101 --scene S --task T --controller smolvla --model M --episodes 10 [--wait]
    rs suite so101:m1@smolvla=a so101:m2@smolvla=b --scene S --task T --episodes 10
    rs watch <runId | suiteId>
    rs costs [--json] | rs cancel --mine        your calls' estimates and costs; cancel those still running
    rs diff <runIdA> <runIdB>
    rs dataset --runs R1 R2 --name my_demos [--wait]
    rs dataset --mix D1 D2:40 --name mixed [--wait]      D2's first 40 episodes, all of D1
    rs model import --hub owner/name [--revision R] --robot so101 [--name m] [--wait]
    rs train --list | rs train smolvla_base --dataset D --model-name m --set steps=2000 [--wait]
    rs train component --component ./my_recipe --dataset D --model-name m --wait      a trainer from a folder
    rs get /v1/catalog | rs post /v1/runs '{...}'      any API route
    rs new autoresearch <folder>
    rs experiment run [folder] [--sealed]
    rs local run <component> [--episodes N]      the laptop tier: MuJoCo on this machine, no cloud
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .api import Client, RsError, parse_variant
from .sources import is_source
from .experiment import EXIT_SPEC, Store, default_store, run_experiment, write_metrics

TEMPLATES = {"": Path(__file__).parent / "templates" / "autoresearch",
             "locomotion": Path(__file__).parent / "templates" / "autoresearch-locomotion"}
TEMPLATE = TEMPLATES[""]


def _kv(items: list[str]) -> dict:
    return dict(p.split("=", 1) for p in items)


def _show_suite(s: dict) -> None:
    print(f"suite {s.get('suiteId')} {s.get('status')} cost ${s.get('costUsd')}")
    for r in s.get("runs", []):
        m = r.get("metrics") or {}
        print(f"  {r['label']:<24} {r.get('status'):<10} {m.get('done')}/{m.get('total')} success {m.get('successes')}"
              f" ({m.get('successRate')})")
    for p in s.get("pairs", []):
        print("  pair", json.dumps(p, default=str))


def _estimate(d: dict) -> str:
    e = d.get("estimate") or {}
    return f"(estimate ${e['usd']:.2f})" if e.get("usd") is not None else ""


def cmd_costs(c: Client, a: argparse.Namespace) -> int:
    """Your calls that spend money: each one's estimate and, when it has finished, its cost (GET /v1/costs)."""
    d = c.get("/v1/costs" + (f"?since={a.since}" if a.since else ""))
    if a.json:
        print(json.dumps(d, indent=1, default=str))
        return 0
    for i in d["items"]:
        cost = f"${i['costUsd']:.2f}" if i.get("costUsd") is not None else "-"
        est = f"${i['estimateUsd']:.2f}" if i.get("estimateUsd") is not None else "-"
        print(f"{i['createdAt'] or '':<21} {i['kind']:<8} {i['id']:<26} {i['status'] or '':<10} estimate {est:>8}  cost {cost:>8}")
    print(f"{d['user']}: finished ${d['finalUsd']:.2f}, still running (estimate or cost so far) ${d['activeUsd']:.2f}")
    return 0


CANCEL_PATHS = {"run": "/v1/runs/{id}/cancel", "training": "/v1/trainings/{id}/cancel"}


def cmd_cancel(c: Client, a: argparse.Namespace) -> int:
    """Cancel runs and trainings: the ones named, or every one of yours still running (``--mine``; dataset and model
    jobs are short and are left to finish)."""
    if a.mine:
        todo = [(i["kind"], i["id"]) for i in c.get("/v1/costs")["items"] if not i["final"] and i["kind"] in CANCEL_PATHS]
    else:
        todo = [("training" if a.training else "run", t) for t in a.ids]
    failed = 0
    for kind, rid in todo:
        try:
            c.post(CANCEL_PATHS[kind].format(id=rid))
            print(f"cancelled {kind} {rid}")
        except RsError as e:
            failed += 1
            print(f"{kind} {rid}: {e}", file=sys.stderr)
    if not todo:
        print("nothing to cancel")
    return 1 if failed else 0


def cmd_push(c: Client, a: argparse.Namespace) -> int:
    r = c.push(a.source)
    print(f"{r['bundle']}  {r['name']}  {'uploaded' if r['uploaded'] else 'already there'}  {r['git'].get('commit', '')[:10]}"
          f"{' (uncommitted changes)' if r['git'].get('dirty') else ''}")
    return 0


def component_variant(c: Client, v: str) -> dict:
    """``<component folder or git+url>[=label]`` is a component variant; anything else is ``robot:model@stack...``."""
    src, label = (v.rsplit("=", 1) if "=" in v and not v.rsplit("=", 1)[1].startswith("/") else (v, ""))
    if src.startswith("git+") and "#path=" in v and "=" not in v.split("#path=", 1)[1]:
        src, label = v, ""                                   # the only "=" is the one in #path=
    if is_source(src):
        return {"component": c.component(src), **({"label": label} if label else {})}
    return parse_variant(v)


def cmd_run(c: Client, a: argparse.Namespace) -> int:
    body = {"robot": a.robot, "scene": a.scene, "task": a.task, "episodes": a.episodes, "seed": a.seed,
            **{k: v for k, v in (("controller", a.controller), ("model", a.model)) if v}}
    if a.component:
        body["component"] = c.component(a.component)
    if a.param:
        body["params"] = _kv(a.param)
    run = c.start_run(**body)
    print(run["runId"], run.get("status"), _estimate(run))
    if a.wait:
        run = c.wait_run(run["runId"], on_update=lambda r: print(r.get("status"), (r.get("metrics") or {}).get("done"), flush=True))
        print(json.dumps(run.get("metrics"), default=str))
        if run.get("status") == "failed":
            print(run.get("failureReason") or "", file=sys.stderr)
            return 1
    return 0


def cmd_suite(c: Client, a: argparse.Namespace) -> int:
    variants = [component_variant(c, v) for v in a.variants]
    robots = {v["robot"] for v in variants if "robot" in v}
    robot = a.robot or (robots.pop() if len(robots) == 1 and all("robot" in v for v in variants) else None)
    body = {"scene": a.scene, "task": a.task, "episodes": a.episodes, "seed": a.seed, "variants": variants,
            "name": a.name or "rs suite", **({"robot": robot} if robot else {})}
    s = c.start_suite(**body)
    print("suite", s["suiteId"], _estimate(s))
    if not a.no_wait:
        _show_suite(c.wait_suite(s["suiteId"]))
    return 0


def is_suite_id(i: str) -> bool:
    """Suite ids are ``YYYYMMDD-HHMMSS-xxxx``, run ids ``YYYYMMDD-HHMMSS-xxxxxx``."""
    parts = i.split("-")
    return len(parts) == 3 and parts[0].isdigit() and len(parts[2]) == 4


def cmd_watch(c: Client, a: argparse.Namespace) -> int:
    if is_suite_id(a.id):
        _show_suite(c.wait_suite(a.id, on_update=lambda s: print(s.get("status"), s.get("costUsd"), flush=True)))
    else:
        r = c.wait_run(a.id, on_update=lambda r: print(r.get("status"), (r.get("metrics") or {}).get("done"), flush=True))
        print(json.dumps(r.get("metrics"), default=str))
    return 0


def _progress(d: dict) -> None:
    stage = (d.get("stages") or {}).get(d.get("stage") or "", {})
    print(time.strftime("%H:%M:%S"), d.get("status"), d.get("phase") or d.get("stage") or "",
          (d.get("progress") or {}).get("done", ""), stage.get("message") or d.get("waitingReason") or "", flush=True)


def parse_mix(items: list[str]) -> list[dict]:
    """``ID`` or ``ID:N`` (the dataset's first N episodes) -> the ``mix`` of POST /v1/datasets."""
    out = []
    for it in items:
        ds, _, n = it.partition(":")
        if not ds or (n and not n.isdigit()):
            raise RsError(f"--mix {it!r}: expected DATASET or DATASET:EPISODES")
        out.append({"dataset": ds, **({"episodes": int(n)} if n else {})})
    return out


def cmd_dataset(c: Client, a: argparse.Namespace) -> int:
    body = {"runs": a.runs} if a.runs else {"mix": parse_mix(a.mix)} if a.mix else {"hub": a.hub}
    body.update({k: v for k, v in (("name", a.name), ("fps", a.fps)) if v})
    if a.only_success:
        body["onlySuccess"] = True
    d = c.start_dataset(**body)
    print(d["datasetId"], d.get("status"), _estimate(d))
    if a.wait:
        d = c.wait_for(lambda: c.dataset(d["datasetId"]), poll_s=30, on_update=_progress)
        print(json.dumps(d.get("summary"), default=str))
    return 0 if d.get("status") != "failed" else 1


def cmd_model(c: Client, a: argparse.Namespace) -> int:
    body = {"hub": a.hub, "robot": a.robot, **{k: v for k, v in (("revision", a.revision), ("name", a.name),
                                                                 ("task", a.task)) if v}}
    m = c.import_model(**body)
    print(m["name"], m.get("status"), m["source"]["commit"][:10], f"{m.get('bytes', 0) / 1e9:.2f} GB", _estimate(m))
    if a.wait:
        m = c.wait_for(lambda: c.model_import(m["name"]), poll_s=20, on_update=_progress)
        print(m.get("status"), m.get("failureReason") or "")
    return 0 if m.get("status") != "failed" else 1


def cmd_train(c: Client, a: argparse.Namespace) -> int:
    if a.list:
        for r in c.recipes():
            print(f"{r.get('name', r.get('recipe')):<32} {r.get('kind', ''):<5} {r.get('displayName') or r.get('display_name') or ''}")
        return 0
    body = {"recipe": a.recipe, **({"dataset": a.dataset} if a.dataset else {}),
            **({"component": c.component(a.component, json.loads(a.component_params) if a.component_params else None)}
               if a.component else {}),
            **({"hyperparameters": _typed(a.hp)} if a.hp else {}),
            **({"modelName": a.model_name} if a.model_name else {}), **_typed(a.set)}
    t = c.start_training(**body)
    print(t["trainingId"], t.get("status"), _estimate(t))
    if a.wait:
        t = c.wait_for(lambda: c.training(t["trainingId"]), on_update=_progress)
        print(t.get("status"), json.dumps(t.get("result"), default=str), "cost", (t.get("cost") or {}).get("usd"))
    return 0 if t.get("status") != "failed" else 1


def _typed(items: list[str]) -> dict:
    """``K=V`` pairs with JSON values where they parse (``steps=2000``, ``spot=true``), strings otherwise."""
    out = {}
    for p in items:
        k, _, v = p.partition("=")
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def cmd_api(c: Client, a: argparse.Namespace) -> int:
    data = c.get(a.path) if a.method == "get" else c.post(a.path, json.loads(a.body or "{}"))
    print(json.dumps(data, indent=1, default=str))
    return 0


def cmd_diff(c: Client, a: argparse.Namespace) -> int:
    d = c.compare(a.a, a.b)
    print(json.dumps({k: d.get(k) for k in ("verdict", "paired", "discordant", "pMcNemar", "pFisher", "differs", "a", "b")},
                     indent=1, default=str))
    return 0


def cmd_new(_: Client | None, a: argparse.Namespace) -> int:
    dest = Path(a.folder)
    if dest.exists() and any(dest.iterdir()):
        print(f"{dest} is not empty", file=sys.stderr)
        return EXIT_SPEC
    template = TEMPLATES[a.template]
    for src in template.rglob("*"):
        if src.is_file() and "__pycache__" not in src.parts and src.suffix != ".pyc":
            t = dest / src.relative_to(template)
            t.parent.mkdir(parents=True, exist_ok=True)
            t.write_text(src.read_text().replace("{{name}}", dest.resolve().name))
            t.chmod(src.stat().st_mode)
    print(f"created {dest}; edit experiment.yaml, then `git init && git add . && git commit` and run `rs experiment run {dest}`")
    return 0


SEALED_PARAMETER = "/robots-sim/sealed-seed-secret"


def sealed_secret(c: Client) -> str | None:
    """The platform's sealed-seed secret: ``RS_SEALED_SECRET``, else the SecureString parameter
    ``/robots-sim/sealed-seed-secret`` (created once with ``aws ssm put-parameter --type SecureString``); only the
    evaluator's credentials should read it."""
    if os.environ.get("RS_SEALED_SECRET"):
        return os.environ["RS_SEALED_SECRET"]
    try:
        import boto3

        return boto3.client("ssm", region_name=c.region).get_parameter(Name=SEALED_PARAMETER, WithDecryption=True)["Parameter"]["Value"]
    except Exception:  # noqa: BLE001 - missing parameter or no permission: the stage refuses to run
        return None


def cmd_local(_: Client | None, a: argparse.Namespace) -> int:
    from .local import run_local

    r = run_local(Path(a.component), Path(a.packages), scene=a.scene, task=a.task, robot=a.robot, episodes=a.episodes,
                  seed=a.seed)
    print(f"{r['successes']}/{r['total']} lifted (seed {r['seed']}; MuJoCo on this machine: not a platform result)")
    return 0


def cmd_experiment(c: Client | None, a: argparse.Namespace) -> int:
    project = Path(a.folder)
    if a.screen:
        c = Client(transport=lambda *_: (503, {"error": "the screen stage needs no platform"}))
    store = Store(a.store or str(project / ".rs")) if a.screen else (default_store(c) if not a.store else Store(a.store))
    stage = "sealed" if a.sealed else "screen" if a.screen else "development"
    code, result = run_experiment(project, c, store, stage=stage,
                                  secret=sealed_secret(c) if a.sealed else None, poll_s=a.poll,
                                  train_wait=None if a.train_wait is None else a.train_wait * 60,
                                  train_only=a.action == "train", timeout_s=None if a.eval_wait is None else a.eval_wait * 60)
    out = Path(a.out) if a.out else project / "metrics.json"
    write_metrics(result, out)
    print(f"{result.get('status')}: {result.get('metric')} ({result.get('metric_name')}), gain {result.get('gain')}, "
          f"cost {result.get('cost_usd')}; {out}; {result.get('notes') or ''}")
    return code


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="rs")
    ap.add_argument("--stack", default=os.environ.get("ROBOTS_SIM_STACK", "RobotsSimPlatform"))
    ap.add_argument("--region", default=os.environ.get("ROBOTS_SIM_REGION", "eu-west-2"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("robot")
    for k in ("scene", "task"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--controller")
    p.add_argument("--model")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--param", action="append", default=[])
    p.add_argument("--wait", action="store_true")
    p.add_argument("--component", help="a folder or git+url#path=dir@ref (instead of --controller and --model)")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("costs", help="your calls that spend money, with their estimates and costs")
    p.add_argument("--since", help="ISO date or time")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_costs)
    p = sub.add_parser("cancel", help="cancel runs or trainings (--mine: every one of yours still running)")
    p.add_argument("ids", nargs="*")
    p.add_argument("--mine", action="store_true")
    p.add_argument("--training", action="store_true", help="the ids are training jobs")
    p.set_defaults(fn=cmd_cancel)
    p = sub.add_parser("push", help="validate a component folder and upload it as a bundle")
    p.add_argument("source")
    p.set_defaults(fn=cmd_push)
    p = sub.add_parser("suite")
    p.add_argument("variants", nargs="+")
    for k in ("scene", "task"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--name")
    p.add_argument("--robot", help="the robot of every variant (needed when a variant is a component)")
    p.add_argument("--no-wait", action="store_true")
    p.set_defaults(fn=cmd_suite)
    p = sub.add_parser("watch")
    p.add_argument("id")
    p.set_defaults(fn=cmd_watch)
    p = sub.add_parser("diff")
    p.add_argument("a")
    p.add_argument("b")
    p.set_defaults(fn=cmd_diff)
    p = sub.add_parser("dataset", help="turn finished runs (or a Hugging Face dataset, or a mix of datasets) into a "
                                       "LeRobot v3 dataset")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--runs", nargs="+")
    g.add_argument("--hub", help="owner/name on the Hugging Face Hub")
    g.add_argument("--mix", nargs="+", metavar="DATASET[:EPISODES]", help="finished datasets (their first N episodes)")
    p.add_argument("--name")
    p.add_argument("--fps", type=int)
    p.add_argument("--only-success", action="store_true")
    p.add_argument("--wait", action="store_true")
    p.set_defaults(fn=cmd_dataset)
    p = sub.add_parser("model", help="import a LeRobot checkpoint from the Hugging Face Hub as a model")
    msub = p.add_subparsers(dest="model_cmd", required=True)
    q = msub.add_parser("import")
    q.add_argument("--hub", required=True, help="owner/name (or its URL) on the Hugging Face Hub")
    q.add_argument("--revision", help="branch, tag or commit (default main)")
    q.add_argument("--robot", required=True)
    q.add_argument("--name", help="the model's package name (default: from the repository)")
    q.add_argument("--task")
    q.add_argument("--wait", action="store_true")
    q.set_defaults(fn=cmd_model)
    p = sub.add_parser("train", help="start a training job (rs train --list shows the recipes)")
    p.add_argument("recipe", nargs="?")
    p.add_argument("--list", action="store_true")
    p.add_argument("--dataset")
    p.add_argument("--model-name")
    p.add_argument("--component", help="recipe 'component': the folder (kind recipe) whose train() runs the job")
    p.add_argument("--component-params", help="the plugin's parameters, as JSON ('{\"beta\": 0.5}')")
    p.add_argument("--hp", action="append", default=[],
                   help="a training override K=V of a Sprout or Isaac Lab recipe (agent.algorithm.lam=0.9, "
                        "env.rewards.foot_clearance.weight=2.0)")
    p.add_argument("--set", action="append", default=[], help="a request field K=V (steps=2000, instanceType=...)")
    p.add_argument("--wait", action="store_true")
    p.set_defaults(fn=cmd_train)
    for m in ("get", "post"):
        p = sub.add_parser(m, help=f"{m.upper()} any API path (the API reference is in the design document)")
        p.add_argument("path")
        if m == "post":
            p.add_argument("body", nargs="?")
        p.set_defaults(fn=cmd_api, method=m)
    p = sub.add_parser("new")
    p.add_argument("kind", choices=["autoresearch"])
    p.add_argument("folder")
    p.add_argument("--template", choices=sorted(TEMPLATES), default="",
                   help="locomotion: a Sprout walking-policy project (engine fauna); default: a component project")
    p.set_defaults(fn=cmd_new, offline=True)
    p = sub.add_parser("local", help="run a component against the seeded episodes in MuJoCo on this machine")
    p.add_argument("action", choices=["run"])
    p.add_argument("component")
    p.add_argument("--packages", default=os.environ.get("ROBOTS_SIM_PACKAGES", "packages"))
    p.add_argument("--scene", default="so101_table_lift")
    p.add_argument("--task", default="lift_cube")
    p.add_argument("--robot", default="so101")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(fn=cmd_local, offline=True)
    p = sub.add_parser("experiment")
    p.add_argument("action", choices=["run", "train"],
                   help="train: only start the candidate's training (or look at it); exit 76 while it is running")
    p.add_argument("folder", nargs="?", default=".")
    p.add_argument("--sealed", action="store_true", help="the platform's confirmation stage (sealed seeds)")
    p.add_argument("--screen", action="store_true", help="the candidate on this machine (MuJoCo): seconds, free")
    p.add_argument("--out")
    p.add_argument("--store", help="result cache and ledger: a directory or s3://bucket/prefix")
    p.add_argument("--poll", type=float, default=30)
    p.add_argument("--train-wait", type=float, metavar="MIN",
                   help="wait this many minutes for the candidate's training, then exit 76 (0: start it and return); "
                        "run the same command again later: the training is not repeated")
    p.add_argument("--eval-wait", type=float, metavar="MIN",
                   help="wait this many minutes for the evaluation, then exit 76; the same command again finds the "
                        "suite it started and waits for it")
    p.set_defaults(fn=cmd_experiment)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    if getattr(a, "offline", False) or getattr(a, "screen", False):
        return a.fn(None, a)
    with Client(a.stack, a.region) as c:
        try:
            return a.fn(c, a)
        except RsError as e:
            print(e, file=sys.stderr)
            return 1


if __name__ == "__main__":
    sys.exit(main())
