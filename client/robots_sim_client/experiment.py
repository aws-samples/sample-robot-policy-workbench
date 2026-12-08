"""``rs experiment run``: one experiment of an autoresearch project, scored by the platform.

The project is a folder in git with ``experiment.yaml``. This module reads it, refuses what exceeds the budget, runs
the suite (candidate and baseline on the same seeded episodes), and writes ``metrics.json`` in the autoresearch result
contract (``metric``, ``status``, ``metrics``, ``notes``) plus the platform's fields. Exit codes:

    0   scored (``status`` ok)               2  the project or its experiment.yaml is wrong
    1   the candidate crashed (invalid)      3  a budget would be exceeded: nothing was started
    75  infrastructure failure, retried and still failing: never a score
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import yaml

from robots_sim_contracts.component import ComponentError
from robots_sim_contracts.stats import compare_runs

from .api import Client, RsError
from .candidate import CandidateError, load_candidate, prepare, run_side

EXIT_OK, EXIT_CANDIDATE, EXIT_SPEC, EXIT_BUDGET, EXIT_INFRA = 0, 1, 2, 3, 75
EXIT_TRAINING = 76          # the training (--train-wait) or the evaluation (--eval-wait) is still running: run the command again
STAGES = ("screen", "development", "sealed")
# screen: the candidate alone on this machine (MuJoCo, rs local run), free and in seconds; development: the candidate and
# the baseline on the platform (Isaac) on the development seed; sealed: the same on the platform's sealed seeds
# items_placed: the mean number of items in the container at the end of an episode (a task with items: PickOrange's
# oranges), far more sensitive than success_rate when success needs every item and the policy places some
METRICS = {"success_rate": "successRate", "items_placed": "itemsPlacedMean", "falls": "falls", "collisions": "collisions",
           "duration_s": "meanDurationS"}
LOWER_IS_BETTER = {"falls", "collisions", "duration_s"}
INFRA_RETRIES = 2


class SpecError(Exception):
    pass


def load_spec(project: Path) -> dict[str, Any]:
    f = project / "experiment.yaml"
    if not f.exists():
        raise SpecError(f"{f} not found")
    spec = yaml.safe_load(f.read_text()) or {}
    if spec.get("engine") == "fauna":      # scored by a training job's evaluation (experiment_train.py): no scene or episodes
        for k in ("robot", "candidate", "baseline"):
            if k not in spec:
                raise SpecError(f"experiment.yaml: '{k}' is required")
        if not isinstance(spec["baseline"], dict) or not spec["baseline"].get("model"):
            raise SpecError("experiment.yaml: for engine fauna the baseline is a model: {model: <name>}")
        spec.setdefault("name", project.resolve().name)
        spec.setdefault("metric", "tracking_score")
        spec.setdefault("budget", {})
        spec.setdefault("seeds", {"development": 4242})
        return spec
    for k in ("scene", "task", "robot", "candidate", "baseline", "episodes"):
        if k not in spec:
            raise SpecError(f"experiment.yaml: '{k}' is required")
    if not isinstance(spec["baseline"], dict) or not (spec["baseline"].get("controller") or spec["baseline"].get("model")
                                                      or spec["baseline"].get("component")):
        raise SpecError("experiment.yaml: 'baseline' needs a controller, a model or a component")
    if not isinstance(spec["candidate"], (dict, str)):
        raise SpecError("experiment.yaml: 'candidate' is a mapping or the name of a file of the project (candidate.yaml)")
    spec.setdefault("name", project.resolve().name)
    spec.setdefault("metric", "success_rate")
    if spec["metric"] not in METRICS:
        raise SpecError(f"experiment.yaml: metric must be one of {sorted(METRICS)}")
    if not isinstance(spec["episodes"], int) or spec["episodes"] < 1:
        raise SpecError("experiment.yaml: episodes must be a positive integer")
    if not isinstance(spec.setdefault("params", {}), dict):
        raise SpecError("experiment.yaml: params must be a mapping of run parameters shared by both sides")
    seeds = spec.setdefault("seeds", {})
    seeds.setdefault("development", 42)
    spec.setdefault("budget", {})
    return spec


def git_state(project: Path) -> dict[str, Any]:
    def git(*a: str) -> str:
        return subprocess.run(["git", "-C", str(project), *a], capture_output=True, text=True, check=True).stdout.strip()
    try:
        commit = git("rev-parse", "HEAD")
        # what the experiment itself writes (metrics.json, run.log) is not a change to the candidate
        dirty = bool(git("status", "--porcelain", "--", ".", ":(exclude)metrics.json", ":(exclude)run.log"))
        remote = ""
        try:
            remote = git("remote", "get-url", "origin")
        except subprocess.CalledProcessError:
            pass
        return {"commit": commit, "dirty": dirty, "remote": remote}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": None, "dirty": True, "remote": ""}


def sealed_seed(secret: str, project: str, index: int = 0) -> int:
    """A seed only the holder of ``secret`` can compute; the candidate sees neither the secret nor the seed."""
    mac = hmac.new(secret.encode(), f"{project}:sealed:{index}".encode(), hashlib.sha256).digest()
    return int.from_bytes(mac[:4], "big") & 0x7FFFFFFF


def experiment_hash(spec: dict[str, Any], stage: str) -> str:
    """Everything that decides the result except the candidate's files (those are the commit)."""
    body = {k: spec[k] for k in ("scene", "task", "robot", "baseline", "episodes", "metric", "params")}
    body["engine"] = spec.get("engine", "isaac")
    body["stage"] = stage
    body["seed"] = spec["seeds"].get("development") if stage == "development" else "sealed"
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:16]


class Store:
    """Result cache and spend ledger: JSON files under a directory, or an S3 prefix (``s3://bucket/prefix``)."""

    def __init__(self, where: str):
        self.where = where.rstrip("/")
        self._s3 = None
        if where.startswith("s3://"):
            import boto3
            self._s3 = boto3.client("s3")
            self.bucket, _, self.prefix = where[5:].partition("/")

    def read(self, name: str) -> Any:
        if self._s3 is not None:
            try:
                return json.loads(self._s3.get_object(Bucket=self.bucket, Key=f"{self.prefix}/{name}")["Body"].read())
            except self._s3.exceptions.NoSuchKey:
                return None
        p = Path(self.where) / name
        return json.loads(p.read_text()) if p.exists() else None

    def write(self, name: str, data: Any) -> None:
        raw = json.dumps(data, indent=1, default=str)
        if self._s3 is not None:
            self._s3.put_object(Bucket=self.bucket, Key=f"{self.prefix}/{name}", Body=raw.encode())
            return
        p = Path(self.where) / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(raw)


def _run_params(side: dict[str, Any], client: Client, project: Path, engine: str = "isaac",
                shared: dict[str, Any] | None = None) -> dict[str, Any]:
    """A variant of the suite: a catalog stack and model, or a ``component`` folder (relative to the project); the
    experiment's engine as the run parameter ENGINE and its shared run parameters (episode timeout scale, stall stop...)."""
    run = {**(shared or {}), **({"ENGINE": engine} if engine != "isaac" else {})}
    if side.get("component"):
        return {**({"params": run} if run else {}),
                "component": client.component(str(project / side["component"]), side.get("params") or None)}
    out = {k: side[k] for k in ("controller", "model") if side.get(k)}
    if side.get("params") or run:
        out["params"] = {**run, **(side.get("params") or {})}
    return out


def _scored(run: dict[str, Any]) -> int:
    m = run.get("metrics") or {}
    return int(m.get("done") or 0) - int(m.get("infrastructureFailures") or 0)


def run_experiment(project: Path, client: Client, store: Store, *, stage: str = "development",
                   secret: str | None = None, out: Path | None = None, retries: int = INFRA_RETRIES,
                   log: Callable[[str], None] = print, poll_s: float = 30, timeout_s: float | None = None,
                   train_wait: float | None = None, train_only: bool = False) -> tuple[int, dict]:
    started = time.time()
    try:
        spec = load_spec(project)
    except SpecError as e:
        return EXIT_SPEC, {"metric": None, "status": "invalid", "metrics": {}, "notes": str(e)}
    if stage not in STAGES:
        return EXIT_SPEC, {"metric": None, "status": "invalid", "metrics": {}, "notes": f"stage must be one of {STAGES}"}
    name, git = spec["name"], git_state(project)
    try:
        cand = load_candidate(project, spec)            # the agent's file: a malformed one is the candidate's failure
    except (CandidateError, yaml.YAMLError) as e:
        return EXIT_CANDIDATE, {"metric": None, "status": "invalid", "metrics": {}, "notes": f"the candidate is invalid: {e}"}
    spec = {**spec, "candidate": cand}
    if spec.get("engine") == "fauna":
        from .experiment_train import run_training_experiment

        if stage != "development":
            return EXIT_SPEC, {"metric": None, "status": "invalid", "metrics": {},
                               "notes": "an engine fauna experiment has the development stage only (the harness is fixed in the image)"}
        return run_training_experiment({**spec, "_project": project}, cand, client, store, prepare=prepare, git=git,
                                       started=started, log=log, poll_s=poll_s, train_wait=train_wait, train_only=train_only)
    if stage == "screen":
        return screen(project, spec, git, started, log)
    ehash = experiment_hash(spec, stage)
    key = f"{name}/results/{git['commit']}-{ehash}.json" if git["commit"] and not git["dirty"] else None
    if key and (hit := store.read(key)):
        log(f"cached result for {git['commit'][:10]} / {ehash}")
        return EXIT_OK, {**hit, "cached": True}

    if stage == "sealed":
        if not secret:
            return EXIT_SPEC, {"metric": None, "status": "invalid", "metrics": {},
                               "notes": "the sealed stage needs the platform's sealed-seed secret (RS_SEALED_SECRET)"}
        seed = sealed_seed(secret, name)
    else:
        seed = int(spec["seeds"]["development"])

    budget, ledger = spec["budget"], store.read(f"{name}/ledger.json") or {"episodes": 0, "usd": 0.0, "experiments": 0}
    # the baseline is the same in every experiment (its model, the seeded episodes, the engine): score it once
    bkey = f"{name}/baselines/{ehash}.json"
    cached_base = store.read(bkey) or None
    need = spec["episodes"] * (1 if cached_base else 2)      # the candidate, and the baseline unless it is known
    for k, used, want in (("episodes", ledger["episodes"], need),):
        cap = budget.get(k)
        if cap is not None and used + want > cap:
            return EXIT_BUDGET, {"metric": None, "status": "invalid", "metrics": {},
                                 "notes": f"budget: {used} + {want} {k} would exceed the cap of {cap}"}
    if budget.get("usd") is not None and ledger["usd"] >= budget["usd"]:
        return EXIT_BUDGET, {"metric": None, "status": "invalid", "metrics": {},
                             "notes": f"budget: {ledger['usd']:.2f} USD spent of {budget['usd']}"}
    log(f"experiment {name}: {stage} stage, seed {'sealed' if stage == 'sealed' else seed}, {need} episodes"
        + (" (the baseline's score is cached)" if cached_base else ""))

    def fail(code: int, notes: str) -> tuple[int, dict]:
        return code, {"metric": None, "status": "invalid", "metrics": {}, "notes": notes}

    # a candidate with a training block: train (or reuse the cached training) first, then evaluate its model
    prep = prepare(project, spec, cand, client, store, log=log, poll_s=max(poll_s, 1.0), train_wait=train_wait)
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
    side = {**run_side(cand), **({"model": prep.model} if prep.model else {}),
            **({"controller": prep.controller} if prep.controller else {})}
    trained = {k: v for k, v in (("training_id", prep.training_id), ("dataset_id", prep.dataset_id),
                                 ("trained_model", prep.model if prep.training_id else None)) if v}

    # a suite this same experiment (commit, hash, stage) started before its caller was stopped: wait for it again
    # instead of paying for new runs (an evaluation can outlast its caller's timeout)
    pending = f"{name}/pending/{git['commit']}-{ehash}.json" if key else None
    resumed = (store.read(pending) or {}).get("suite") if pending else None
    engine, shared = spec.get("engine", "isaac"), dict(spec.get("params") or {})
    if resumed:
        suite = resumed
        log(f"resuming suite {suite['suiteId']} started by an earlier attempt of this experiment")
    else:
        try:
            variants = [{"label": "candidate", **_run_params(side, client, project, engine, shared)}]
            if not cached_base:
                variants.append({"label": "baseline", **_run_params(spec["baseline"], client, project, engine, shared)})
            body = {"scene": spec["scene"], "task": spec["task"], "robot": spec["robot"], "episodes": spec["episodes"],
                    "seed": seed, "name": f"{name} {git['commit'] and git['commit'][:8]} {stage}", "variants": variants}
            suite = client.start_suite(**body)
        except ComponentError as e:             # the candidate's folder does not validate: its failure, not the platform's
            return fail(EXIT_CANDIDATE, f"the component is invalid: {e}")
        except RsError as e:
            return fail(EXIT_SPEC if 400 <= e.code < 500 else EXIT_INFRA,
                        f"{'refused by' if e.code < 500 else 'error of'} the platform: {e}")
        if pending:
            store.write(pending, {"suite": {"suiteId": suite["suiteId"], "runs": suite["runs"]}})
    run_ids: list[str] = [r["runId"] for r in suite["runs"]]
    for attempt in range(retries + 1):
        try:
            final = client.wait_suite(suite["suiteId"], poll_s=poll_s, timeout_s=timeout_s or budget.get("wall_min", 90) * 60,
                                      on_update=_reporter(log))
        except TimeoutError as e:
            if timeout_s is not None:             # asked to come back: the suite is kept (pending) and found again
                return EXIT_TRAINING, {"metric": None, "status": "evaluating", "metrics": {}, "run_ids": run_ids,
                                       "notes": f"the evaluation is not finished ({e}); run the same command again"}
            return EXIT_INFRA, {"metric": None, "status": "invalid", "metrics": {}, "notes": str(e)}
        bad = [r for r in final["runs"] if (r.get("metrics") or {}).get("infrastructureFailures")
               or (r.get("status") == "failed" and not _scored(r) and not _candidate_crash(client, r))]
        if not bad:
            break
        if attempt == retries:
            spent = {**ledger, "usd": round(ledger["usd"] + (final.get("costUsd") or 0.0), 2)}   # never scored, still paid
            store.write(f"{name}/ledger.json", spent)
            if pending:
                store.write(pending, {})
            return EXIT_INFRA, {"metric": None, "status": "invalid", "metrics": {}, "run_ids": run_ids,
                                "notes": f"infrastructure failures in {[r['label'] for r in bad]} after {retries} retries"}
        log(f"infrastructure failure in {[r['label'] for r in bad]}: retry {attempt + 1}")
        for r in bad:
            try:
                client.post(f"/v1/runs/{r['runId']}/retry")
            except RsError as e:
                return EXIT_INFRA, {"metric": None, "status": "invalid", "metrics": {}, "notes": f"retry refused: {e}"}

    by = {r["label"]: r for r in final["runs"]}
    cand, base = by["candidate"], by.get("baseline")
    if base is None and not cached_base:
        return fail(EXIT_INFRA, "the suite has no baseline run and none is cached")
    cm, bm = cand.get("metrics") or {}, (base.get("metrics") or {}) if base else cached_base["metrics"]
    ran = spec["episodes"] * len(final["runs"])
    ledger = {"episodes": ledger["episodes"] + ran, "usd": round(ledger["usd"] + (final.get("costUsd") or 0.0), 2),
              "experiments": ledger["experiments"] + 1}
    store.write(f"{name}/ledger.json", ledger)
    if pending:
        store.write(pending, {})                # finished: a new attempt of this experiment starts a new suite
    field = METRICS[spec["metric"]]
    direction = "lower_is_better" if spec["metric"] in LOWER_IS_BETTER else "higher_is_better"
    value = cm.get(field)
    status = "ok" if _scored(cand) > 0 and value is not None else "invalid"
    pair = next((p for p in final.get("pairs", [])), None)
    if base is not None and status == "ok" and _scored(base) > 0 and not cached_base:
        eps = _episodes(client, base["runId"])              # the baseline is scored once: keep its episodes
        if eps:
            store.write(bkey, {"run_id": base["runId"], "metrics": bm, "episodes": eps, "scored_at": started})
    elif base is None and cached_base and status == "ok":   # pair the candidate with the cached baseline's episodes
        res = compare_runs(_episodes(client, cand["runId"]), cached_base["episodes"])
        pair = {"a": "candidate", "b": "baseline", **{k: res.get(k) for k in (
            "verdict", "paired", "discordant", "pMcNemar", "pFisher", "meanDurationBothS", "episodesNeeded", "items")}}
    result = {
        "metric": value, "status": status, "metric_name": spec["metric"], "metric_direction": direction,
        "metrics": {"candidate": cm, "baseline": bm},
        "notes": "" if status == "ok" else "the candidate produced no scored episode (it crashed or never acted)",
        "stage": stage, "engine": engine,
        "ci95": cm.get("itemsPlacedCI95") if spec["metric"] == "items_placed" else cm.get("successRateCI95"),
        "baseline_metric": bm.get(field),
        "gain": None if value is None or bm.get(field) is None else round(value - bm[field], 4),
        "success_rate": cm.get("successRate"), "success_ci95": cm.get("successRateCI95"),
        "items_placed": cm.get("itemsPlacedMean"), "items_total": cm.get("itemsTotal"),
        "baseline_items_placed": bm.get("itemsPlacedMean"),
        "paired": pair, "paired_items": (pair or {}).get("items"), "baseline_cached": bool(cached_base and base is None),
        "cost_usd": final.get("costUsd"), "wall_s": round(time.time() - started, 1),
        "run_ids": run_ids, "suite_id": suite["suiteId"], "commit": git["commit"], "dirty": git["dirty"],
        "repository": git["remote"], "experiment_hash": ehash, "project_spend": ledger, **trained,
        **({"training_cost_usd": round(prep.usd, 2)} if prep.usd else {}),
    }
    if status == "ok" and key:
        store.write(key, result)
    return (EXIT_OK if status == "ok" else EXIT_CANDIDATE), result


def _episodes(client: Client, run_id: str) -> list[dict[str, Any]]:
    """A run's scored episodes as ``compare_runs`` takes them: ``{index, verdict}``."""
    try:
        d = client.run(run_id)
    except RsError:
        return []
    return [{"index": (e.get("instance") or {}).get("index"), "verdict": e["verdict"]} for e in d.get("episodes", [])
            if e.get("status") in ("succeeded", "failed") and e.get("verdict")]


def _reporter(log: Callable[[str], None]) -> Callable[[dict], None]:
    """Log each run's progress when it changes, and say so when a run waits for capacity (several experiments at once
    share the account's GPU quota: the platform queues them)."""
    last: dict[str, Any] = {}

    def report(s: dict) -> None:
        for r in s.get("runs", []):
            m = r.get("metrics") or {}
            state = (r.get("status"), m.get("done"))
            if last.get(r["label"]) != state:
                last[r["label"]] = state
                wait = " (waiting for a GPU instance: other runs hold the fleet)" if r.get("phase") == "capacity_wait" else ""
                log(f"{time.strftime('%H:%M:%S')} {r['label']}: {r.get('status')} {m.get('done') or 0}/{m.get('total')}{wait}")
    return report


def screen(project: Path, spec: dict[str, Any], git: dict[str, Any], started: float,
           log: Callable[[str], None]) -> tuple[int, dict]:
    """The candidate component on this machine (``rs local run``): no baseline, no cost, not a platform result."""
    cand = spec["candidate"]
    if not cand.get("component"):
        return EXIT_SPEC, {"metric": None, "status": "invalid", "metrics": {},
                           "notes": "the screen stage runs a component candidate on this machine; this candidate is a catalog entry"}
    from .local import run_local

    packages = Path(os.environ.get("ROBOTS_SIM_PACKAGES", Path(__file__).resolve().parents[2] / "packages"))
    try:
        r = run_local(project / cand["component"], packages, scene=spec["scene"], task=spec["task"], robot=spec["robot"],
                      episodes=int(spec.get("screen_episodes", spec["episodes"])), seed=int(spec["seeds"]["development"]),
                      log=log)
    except FileNotFoundError as e:
        return EXIT_SPEC, {"metric": None, "status": "invalid", "metrics": {}, "notes": str(e)}
    except (ComponentError, ImportError) as e:
        return EXIT_CANDIDATE, {"metric": None, "status": "invalid", "metrics": {}, "notes": f"the component failed: {e}"}
    except Exception as e:  # noqa: BLE001 - the candidate's code raised
        return EXIT_CANDIDATE, {"metric": None, "status": "invalid", "metrics": {}, "notes": f"the candidate raised {e!r}"[:500]}
    rate = r["successes"] / r["total"] if r["total"] else None
    return EXIT_OK, {"metric": rate, "status": "ok", "metric_name": "success_rate", "metric_direction": "higher_is_better",
                     "metrics": {"candidate": {"successes": r["successes"], "total": r["total"]}, "episodes": r["episodes"]},
                     "notes": "screen: MuJoCo on this machine, candidate only; confirm on the platform",
                     "stage": "screen", "engine": "mujoco", "cost_usd": 0.0, "wall_s": round(time.time() - started, 1),
                     "commit": git["commit"], "dirty": git["dirty"]}


def _candidate_crash(client: Client, run: dict) -> bool:
    """A failed run whose episodes ended with a controller error (not a task or platform error) is the candidate's."""
    try:
        d = client.run(run["runId"])
    except RsError:
        return False
    reasons = " ".join(str(e.get("failureReason") or "") for e in d.get("episodes", [])).lower()
    return "controller" in reasons or "policy" in reasons or "exception" in reasons


def write_metrics(result: dict, out: Path) -> None:
    out.write_text(json.dumps(result, indent=1, default=str))


def default_store(client: Client) -> Store:
    """``RS_EXPERIMENT_STORE``; else the platform's ``experiments/`` prefix for a client with AWS credentials; else (a
    named user, which has no AWS rights on the platform) a local folder. The project's spending cap then lives with
    the caller (for an AI Researcher: its autoresearch budget)."""
    where = os.environ.get("RS_EXPERIMENT_STORE")
    if where:
        return Store(where)
    bucket = client.outputs.get("DataBucketName")
    if bucket and not client._named:
        return Store(f"s3://{bucket}/experiments")
    return Store(str(Path.home() / ".cache" / "robots-sim" / "experiments"))
