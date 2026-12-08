"""An experiment whose score is the evaluation of a policy a training job produced (``engine: fauna`` in experiment.yaml).

The Sprout's walking policies are trained by reinforcement learning, and the training job scores the bundle it exports on
seeded velocity-tracking episodes through the Fauna bundle runtime (images/rl/trainer/fauna_evaluate.py): the harness is in
the image, the candidate cannot change it. So an experiment here is: train the candidate's block (or take a model that was
trained), read the evaluation of its training job, read the baseline model's, check both were scored by the same harness,
compare them episode by episode, and write ``metrics.json``.

    # experiment.yaml (read-only for the agent)
    name: sprout-walk-tune
    robot: sprout
    engine: fauna
    candidate: candidate.yaml              # training: {recipe: fauna_sprout_walk, iterations: ..., overrides: ..., agent: ...}
    baseline: {model: sprout_walk_ref}     # a model whose training job has an evaluation
    metric: tracking_score                 # | fall_rate | rms_lin | rms_ang | peak_current_a (lower is better)
    limits: {iterations: 1500, numEnvs: 4096}      # a training block above them is refused before anything starts
    constraints: {peak_current_a: {max: 20}}       # a candidate that breaks one is invalid, with the reason
    budget: {usd: 175}

Exit codes as ``rs experiment run``.
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable

from .api import Client, RsError

EXIT_OK, EXIT_CANDIDATE, EXIT_SPEC, EXIT_BUDGET, EXIT_INFRA, EXIT_TRAINING = 0, 1, 2, 3, 75, 76

# metric -> (field of the evaluation's ``ours``, lower is better); tracking_score is {"mean", "ci95"}
TRAIN_METRICS = {"tracking_score": ("tracking_score", False), "fall_rate": ("fall_rate", True),
                 "rms_lin": ("rms_lin", True), "rms_ang": ("rms_ang", True), "peak_current_a": ("peak_current_a", True)}
LIMIT_KEYS = ("iterations", "numEnvs")
WALL_LIMIT = "train_wall_min"          # a limit of the experiment: the platform cuts a training at this many minutes
PER_EPISODE = {"tracking_score": "tracking_score", "rms_lin": "rms_lin", "rms_ang": "rms_ang", "peak_current_a": "peak_current_a"}


def _scalar(v: Any) -> float | None:
    if isinstance(v, dict):
        v = v.get("mean")
    return None if v is None else float(v)


def sign_test(a: list[float], b: list[float]) -> dict[str, Any]:
    """Exact two-sided sign test of paired values (ties dropped): the candidate's ``a`` against the baseline's ``b``."""
    wins = sum(x > y for x, y in zip(a, b))
    losses = sum(x < y for x, y in zip(a, b))
    n = wins + losses
    if n == 0:
        return {"n": 0, "wins": 0, "losses": 0, "ties": len(a), "p": 1.0}
    k = min(wins, losses)
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"n": n, "wins": wins, "losses": losses, "ties": len(a) - n, "p": round(p, 6)}


def check_limits(spec: dict[str, Any], training: dict[str, Any] | None) -> str | None:
    """Why a training block (or the record of a training that produced a named model) is over the experiment's limits, or None.
    A record without ``trainWallMin`` was not cut, so it is over any wall-clock limit."""
    if not training:
        return None
    limits = spec.get("limits") or {}
    for k in LIMIT_KEYS:
        if k in limits and training.get(k) is not None and training[k] > limits[k]:
            return f"limits: training.{k} is {training[k]}, the experiment allows at most {limits[k]}"
    cap = limits.get(WALL_LIMIT)
    if cap is not None and (training.get("trainWallMin") or 10 ** 9) > cap:
        return f"limits: the training's wall-clock limit is {training.get('trainWallMin') or 'none'} min, the experiment allows at most {cap}"
    return None


def with_wall_limit(spec: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    """The candidate with the experiment's wall-clock limit as its training's ``trainWallMin`` (so the platform enforces it)."""
    cap = (spec.get("limits") or {}).get(WALL_LIMIT)
    t = cand.get("training")
    if cap is None or not t:
        return cand
    return {**cand, "training": {**t, "trainWallMin": t.get("trainWallMin") or cap}}


def estimate_usd(training: dict[str, Any]) -> float | None:
    """What a training block costs at most, from the recipe's measured speed and the instance price (None: unknown)."""
    from robots_sim_contracts.pricing import hourly
    from robots_sim_contracts.training import RL_RECIPES, rl_estimate_hours

    r = RL_RECIPES.get(str(training.get("recipe")))
    if not r:
        return None
    inst = training.get("instanceType") or (r["instance_types"] or [None])[0]
    hours = rl_estimate_hours(training["recipe"], inst, int(training.get("iterations") or r["defaults"]["iterations"]))
    wall = training.get("trainWallMin")
    if hours is not None and wall:
        hours = min(hours, (wall * 60 + 1200) / 3600)
    price = hourly(inst)
    return None if hours is None or price is None else round(hours * price, 2)


def evaluation_of(client: Client, model: str) -> tuple[dict | None, str | None, str | None]:
    """(evaluation ``ours`` + harness + the training record, training id, why not) of the newest finished training job that
    produced ``model``."""
    try:
        items = (client.get("/v1/trainings") or {}).get("items") or []
    except RsError as e:
        return None, None, f"cannot list trainings: {e}"
    mine = [t for t in items if t.get("modelName") == model and t.get("status") == "succeeded"]
    if not mine:
        return None, None, f"no finished training job produced a model called {model!r}"
    t = sorted(mine, key=lambda x: x.get("finishedAt") or "")[-1]
    detail = client.training(t["trainingId"])
    ev = ((detail.get("media") or {}).get("evaluation")) or {}
    if not ev.get("ours"):
        return None, t["trainingId"], f"training {t['trainingId']} ({model}) has no evaluation"
    return {"ours": ev["ours"], "harness": ev.get("harness"), "seed": ev.get("seed"), "record": detail}, t["trainingId"], None


def run_training_experiment(spec: dict[str, Any], cand: dict[str, Any], client: Client, store, *, prepare, git: dict[str, Any],
                            started: float, log: Callable[[str], None] = print, poll_s: float = 60,
                            train_wait: float | None = None, train_only: bool = False) -> tuple[int, dict]:
    name = spec["name"]

    def fail(code: int, notes: str, **extra: Any) -> tuple[int, dict]:
        return code, {"metric": None, "status": "invalid", "metrics": {}, "notes": notes, **extra}

    metric = spec.get("metric", "tracking_score")
    if metric not in TRAIN_METRICS:
        return fail(EXIT_SPEC, f"experiment.yaml: for engine fauna the metric is one of {sorted(TRAIN_METRICS)}")
    field, lower = TRAIN_METRICS[metric]
    budget = spec.get("budget") or {}
    ledger = store.read(f"{name}/ledger.json") or {"usd": 0.0, "experiments": 0}
    if budget.get("usd") is not None and ledger["usd"] >= budget["usd"]:
        return fail(EXIT_BUDGET, f"budget: {ledger['usd']:.2f} USD spent of {budget['usd']}")
    cand = with_wall_limit(spec, cand)
    if why := check_limits(spec, cand.get("training")):
        return fail(EXIT_CANDIDATE, why)
    est = estimate_usd(cand["training"]) if cand.get("training") else None
    if est is not None and budget.get("usd") is not None and ledger["usd"] + est > budget["usd"]:
        return fail(EXIT_BUDGET, f"budget: {ledger['usd']:.2f} USD spent and this training would cost up to {est:.2f}, "
                                 f"of {budget['usd']}")

    prep = prepare(spec["_project"], spec, cand, client, store, log=log, poll_s=max(poll_s, 1.0), train_wait=train_wait)
    if prep.usd:
        ledger = {**ledger, "usd": round(ledger["usd"] + prep.usd, 2)}
        store.write(f"{name}/ledger.json", ledger)
    if prep.error:
        return fail(EXIT_INFRA if prep.infra else EXIT_CANDIDATE, prep.error)
    if prep.pending:
        return EXIT_TRAINING, {"metric": None, "status": "training", "metrics": {}, "cost_usd": round(ledger["usd"], 2),
                               "notes": f"not finished: {prep.pending}; run the same command again later"}
    if train_only:
        return EXIT_OK, {"metric": None, "status": "trained", "metrics": {}, "cost_usd": round(ledger["usd"], 2),
                         "notes": f"the training is done: model {prep.model}" if prep.training_id else "nothing to train"}
    model = prep.model or cand.get("model")
    if not model:
        return fail(EXIT_CANDIDATE, "the candidate names no model and trains none")
    cev, ctid, why = evaluation_of(client, model)
    if why:
        return fail(EXIT_CANDIDATE, f"the candidate's evaluation is missing: {why}")
    if not prep.training_id and (why := check_limits(spec, cev["record"])):      # a model named, not trained here
        return fail(EXIT_CANDIDATE, f"the model {model!r} was not trained within the limits: {why}")
    bmodel = (spec.get("baseline") or {}).get("model")
    bev, btid, why = evaluation_of(client, bmodel) if bmodel else (None, None, "experiment.yaml: baseline.model is required")
    if why:
        return fail(EXIT_SPEC, f"the baseline's evaluation is missing: {why}")
    if cev["harness"] != bev["harness"]:
        return fail(EXIT_SPEC, "the candidate and the baseline were scored by different harnesses "
                               f"({cev['harness']} against {bev['harness']}): retrain the baseline with the current image")

    co, bo = cev["ours"], bev["ours"]
    value, base = _scalar(co.get(field)), _scalar(bo.get(field))
    if value is None or base is None:
        return fail(EXIT_CANDIDATE, f"the evaluation has no {field}")
    broken = []
    for k, rule in (spec.get("constraints") or {}).items():
        v = _scalar(co.get(k))
        if v is None:
            broken.append(f"{k}: not measured")
        elif "max" in rule and v > rule["max"]:
            broken.append(f"{k} {v:.3g} is above {rule['max']}")
        elif "min" in rule and v < rule["min"]:
            broken.append(f"{k} {v:.3g} is below {rule['min']}")
    per = PER_EPISODE.get(metric)
    pair = sign_test([e[per] for e in co["per_episode"]], [e[per] for e in bo["per_episode"]]) if per and \
        len(co.get("per_episode") or []) == len(bo.get("per_episode") or []) else None
    ledger = {**ledger, "experiments": ledger.get("experiments", 0) + 1}
    store.write(f"{name}/ledger.json", ledger)
    result = {
        "metric": None if broken else value, "status": "invalid" if broken else "ok", "metric_name": metric,
        "metric_direction": "lower_is_better" if lower else "higher_is_better",
        "notes": ("constraint broken: " + "; ".join(broken)) if broken else "",
        "metrics": {"candidate": co, "baseline": bo}, "value": value, "baseline_metric": base,
        "gain": round(value - base, 4), "ci95": (co.get(field) or {}).get("ci95") if isinstance(co.get(field), dict) else None,
        "baseline_ci95": (bo.get(field) or {}).get("ci95") if isinstance(bo.get(field), dict) else None,
        "paired": pair, "episodes": co.get("episodes"), "harness": cev["harness"], "model": model, "baseline_model": bmodel,
        "training_id": ctid, "baseline_training_id": btid, "cost_usd": round(ledger["usd"], 2),
        **({"training_estimate_usd": est} if est is not None else {}),
        "wall_s": round(time.time() - started, 1), "commit": git["commit"], "dirty": git["dirty"], "project_spend": ledger,
        "engine": "fauna",
    }
    return (EXIT_CANDIDATE if broken else EXIT_OK), result
