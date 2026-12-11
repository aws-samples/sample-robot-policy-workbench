"""rs: the SDK client and the autoresearch experiment runner, against a fake platform."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from robots_sim_client import Client
from robots_sim_client.api import parse_variant
from robots_sim_client.cli import main
from robots_sim_client.experiment import (EXIT_BUDGET, EXIT_CANDIDATE, EXIT_INFRA, EXIT_OK, EXIT_SPEC, EXIT_TRAINING, Store,
                                          SpecError, experiment_hash, load_spec, run_experiment, sealed_seed)

SPEC = """name: lift
scene: s
task: t
robot: so101
candidate: {controller: smolvla, model: new}
baseline: {controller: smolvla, model: old}
episodes: 4
budget: {episodes: 20, usd: 10}
"""


class FakePlatform:
    """A suite API: run metrics come from ``scores``; ``infra_once`` fails the candidate for infrastructure until retried."""

    def __init__(self, scores=(0.75, 0.5), infra_once=False, crash=False, stuck=False):
        self.scores, self.infra_once, self.crash, self.stuck = scores, infra_once, crash, stuck
        self.calls: list[tuple[str, str]] = []
        self.retried: list[str] = []

    def __call__(self, method, path, body=None):
        self.calls.append((method, path))
        if path == "/v1/suites" and method == "POST":
            self.body = body
            return 202, {"suiteId": "20260101-000000-abcd",
                         "runs": [{"label": "candidate", "runId": "r1"}, {"label": "baseline", "runId": "r2"}]}
        if path.startswith("/v1/suites/"):
            infra = self.stuck or (self.infra_once and not self.retried)
            runs = []
            for label, rid, score in (("candidate", "r1", self.scores[0]), ("baseline", "r2", self.scores[1])):
                if self.crash and label == "candidate":
                    runs.append({"label": label, "runId": rid, "status": "failed",
                                 "metrics": {"done": 0, "total": 4, "infrastructureFailures": 0, "successRate": None}})
                    continue
                runs.append({"label": label, "runId": rid, "status": "succeeded",
                             "metrics": {"done": 4, "total": 4, "successRate": score, "successes": int(4 * score),
                                         "infrastructureFailures": 4 if (infra and label == "candidate") else 0}})
            return 200, {"suiteId": "x", "status": "done", "costUsd": 1.5, "runs": runs,
                         "pairs": [{"a": "candidate", "b": "baseline", "pMcNemar": 0.3}]}
        if path.startswith("/v1/runs/") and path.endswith("/retry"):
            self.retried.append(path)
            return 202, {"status": "queued"}
        if path.startswith("/v1/runs/"):
            return 200, {"episodes": [{"failureReason": "controller exception: boom"}] if self.crash else []}
        return 404, {"error": path}


def project(tmp_path: Path, spec: str = SPEC) -> Path:
    p = tmp_path / "proj"
    p.mkdir()
    (p / "experiment.yaml").write_text(spec)
    for cmd in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@x", "commit", "-qm", "c"]):
        subprocess.run(["git", "-C", str(p), *cmd], check=True)
    return p


def run(tmp_path, platform, p=None, **kw):
    p = p or project(tmp_path)
    store = Store(str(tmp_path / "store"))
    code, res = run_experiment(p, Client(transport=platform), store, poll_s=0, log=lambda *_: None, **kw)
    return code, res, store


def test_scored_experiment(tmp_path):
    plat = FakePlatform()
    code, res, store = run(tmp_path, plat)
    assert code == EXIT_OK and res["status"] == "ok"
    assert res["metric"] == 0.75 and res["gain"] == 0.25 and res["cost_usd"] == 1.5
    assert res["commit"] and not res["dirty"]
    assert plat.body["seed"] == 42 and [v["label"] for v in plat.body["variants"]] == ["candidate", "baseline"]
    assert store.read("lift/ledger.json")["episodes"] == 8


def test_repeat_of_a_scored_commit_is_cached(tmp_path):
    p = project(tmp_path)
    plat = FakePlatform()
    run(tmp_path, plat, p)
    n = len(plat.calls)
    code, res, _ = run(tmp_path, plat, p)
    assert code == EXIT_OK and res["cached"] and len(plat.calls) == n


def test_dirty_tree_is_not_cached(tmp_path):
    p = project(tmp_path)
    (p / "new.py").write_text("x")
    plat = FakePlatform()
    run(tmp_path, plat, p)
    _, res, _ = run(tmp_path, plat, p)
    assert not res.get("cached") and res["dirty"]


def test_infrastructure_failure_is_retried_not_scored(tmp_path):
    plat = FakePlatform(infra_once=True)
    code, res, _ = run(tmp_path, plat)
    assert plat.retried == ["/v1/runs/r1/retry"] and code == EXIT_OK and res["metric"] == 0.75


def test_persistent_infrastructure_failure_is_exit_75_never_zero(tmp_path):
    code, res, _ = run(tmp_path, FakePlatform(stuck=True), retries=1)
    assert code == EXIT_INFRA and res["metric"] is None


def test_candidate_crash_is_exit_1(tmp_path):
    code, res, _ = run(tmp_path, FakePlatform(crash=True))
    assert code == EXIT_CANDIDATE and res["status"] == "invalid"


def test_budget_refuses_before_starting(tmp_path):
    p = project(tmp_path, SPEC.replace("episodes: 20", "episodes: 6"))
    plat = FakePlatform()
    code, res, _ = run(tmp_path, plat, p)
    assert code == EXIT_BUDGET and not [c for c in plat.calls if c[0] == "POST"]
    assert "budget" in res["notes"]


def test_ledger_caps_total_spend(tmp_path):
    p = project(tmp_path, SPEC.replace("episodes: 20", "episodes: 12"))
    store, c = Store(str(tmp_path / "store")), Client(transport=FakePlatform())
    assert run_experiment(p, c, store, poll_s=0, log=lambda *_: None)[0] == EXIT_OK
    (p / "x").write_text("1")                              # a second, different candidate (dirty tree: not cached)
    assert run_experiment(p, c, store, poll_s=0, log=lambda *_: None)[0] == EXIT_BUDGET


def test_spec_errors(tmp_path):
    assert run(tmp_path, FakePlatform(), project(tmp_path, "scene: s\n"))[0] == EXIT_SPEC
    with pytest.raises(SpecError):
        load_spec(tmp_path / "nowhere")


def test_sealed_stage_needs_the_secret_and_hides_the_seed(tmp_path):
    p = project(tmp_path)
    plat = FakePlatform()
    assert run(tmp_path, plat, p, stage="sealed")[0] == EXIT_SPEC
    code, res, _ = run(tmp_path, plat, p, stage="sealed", secret="s3cret")
    assert code == EXIT_OK and plat.body["seed"] == sealed_seed("s3cret", "lift")
    assert str(plat.body["seed"]) not in json.dumps(res)
    assert sealed_seed("a", "p") != sealed_seed("b", "p") and sealed_seed("a", "p", 0) != sealed_seed("a", "p", 1)


def test_hash_changes_with_the_experiment_not_the_candidate(tmp_path):
    spec = load_spec(project(tmp_path))
    h = experiment_hash(spec, "development")
    assert experiment_hash({**spec, "candidate": {"controller": "other"}}, "development") == h
    assert experiment_hash({**spec, "episodes": 5}, "development") != h
    assert experiment_hash(spec, "sealed") != h


def test_new_autoresearch_scaffold(tmp_path):
    dest = tmp_path / "mine"
    assert main(["new", "autoresearch", str(dest)]) == 0
    cfg = json.loads((dest / "auto-research.json").read_text())
    assert cfg["evaluation_command"].startswith("rs experiment run") and "experiment.yaml" in cfg["read_only_files"]
    assert load_spec(dest)["name"] == "mine"
    assert main(["new", "autoresearch", str(dest)]) == EXIT_SPEC


def test_parse_variant():
    assert parse_variant("so101:m@smolvla+RANDOMISATION=0.5=half") == {
        "robot": "so101", "model": "m", "controller": "smolvla", "label": "half", "params": {"RANDOMISATION": "0.5"}}


def test_files_the_experiment_writes_do_not_make_the_tree_dirty(tmp_path):
    p = project(tmp_path)
    plat = FakePlatform()
    run(tmp_path, plat, p)
    (p / "metrics.json").write_text("{}")
    (p / "run.log").write_text("x")
    n = len(plat.calls)
    _, res, _ = run(tmp_path, plat, p)
    assert res["cached"] and len(plat.calls) == n


def test_suite_variants_are_components_or_catalog_entries(tmp_path):
    from robots_sim_client.cli import component_variant

    class C:
        def component(self, src):
            return {"bundle": src}

    folder = tmp_path / "pol"
    folder.mkdir()
    (folder / "component.yaml").write_text("name: x\n")
    assert component_variant(C(), f"{folder}=mine") == {"component": {"bundle": str(folder)}, "label": "mine"}
    assert component_variant(C(), str(folder)) == {"component": {"bundle": str(folder)}}
    g = "git+https://h/o/r.git#path=p/q@main"
    assert component_variant(C(), g) == {"component": {"bundle": g}}
    assert component_variant(C(), g + "=theirs") == {"component": {"bundle": g}, "label": "theirs"}
    assert component_variant(C(), "so101:m@smolvla=ref") == {"robot": "so101", "model": "m", "controller": "smolvla", "label": "ref"}


def test_lift_judge_needs_the_lift_held():
    from robots_sim_client.local import LiftJudge

    j = LiftJudge(0.0125, 0.04, 1.0)
    assert not j.update(0.0, 0.0125) and not j.update(1.0, 0.06)         # lifted at t=1: the hold starts
    assert not j.update(1.5, 0.06) and not j.update(1.6, 0.02)           # dropped: the hold restarts
    assert not j.update(2.0, 0.06) and j.update(3.0, 0.06) and j.peak > 0.047


def test_local_tier_runs_the_seeded_episodes_in_mujoco(tmp_path):
    pytest.importorskip("mujoco")
    pytest.importorskip("strands_robots")
    from robots_sim_client.local import run_local

    comp = tmp_path / "hold"
    (comp / "hold").mkdir(parents=True)
    (comp / "component.yaml").write_text("name: hold\nentrypoint: hold.policy:make_policy\nrobots: [so101]\n")
    (comp / "hold" / "__init__.py").write_text("")
    (comp / "hold" / "policy.py").write_text(
        "from strands_robots import Policy\nclass P(Policy):\n    hz = 30.0\n    def act(self, obs, *, instruction):\n"
        "        return None\ndef make_policy(robot, params, instruction):\n    return P()\n")
    out = run_local(comp, Path(__file__).resolve().parents[1] / "packages", episodes=2, log=lambda *_: None)
    assert out["total"] == 2 and out["successes"] == 0
    assert all(e["sim_s"] >= 20 and e["wall_s"] < 60 for e in out["episodes"])


def test_train_and_dataset_commands(capsys):
    import robots_sim_client.cli as cli

    calls = []

    def transport(method, path, body=None):
        calls.append((method, path, body))
        if path == "/v1/trainings":
            return 202, {"trainingId": "t1", "status": "queued"}
        if path == "/v1/datasets":
            return 202, {"datasetId": "d1", "status": "queued"}
        return 200, {"items": [{"name": "smolvla_base", "kind": "vla"}]}

    orig = cli.Client
    cli.Client = lambda *a, **k: orig(transport=transport)
    try:
        assert main(["train", "smolvla_base", "--dataset", "d1", "--model-name", "m1", "--set", "steps=2000",
                     "--set", "spot=true"]) == 0
        assert main(["dataset", "--runs", "r1", "r2", "--name", "demos", "--only-success"]) == 0
        assert main(["train", "--list"]) == 0
    finally:
        cli.Client = orig
    assert calls[0] == ("POST", "/v1/trainings", {"recipe": "smolvla_base", "dataset": "d1", "modelName": "m1",
                                                  "steps": 2000, "spot": True})
    assert calls[1] == ("POST", "/v1/datasets", {"runs": ["r1", "r2"], "name": "demos", "onlySuccess": True})
    assert "smolvla_base" in capsys.readouterr().out


def test_screen_stage_runs_the_candidate_locally(tmp_path):
    pytest.importorskip("mujoco")
    pytest.importorskip("strands_robots")
    import shutil

    root = Path(__file__).resolve().parents[1]
    p = tmp_path / "proj"
    shutil.copytree(root / "client/robots_sim_client/templates/autoresearch", p)
    for f in p.rglob("*"):
        if f.is_file():
            f.write_text(f.read_text().replace("{{name}}", "proj"))
    (p / "experiment.yaml").write_text((p / "experiment.yaml").read_text().replace("episodes: 10", "episodes: 2"))
    code, res = run_experiment(p, Client(transport=lambda *_: (503, {})), Store(str(tmp_path / "s")), stage="screen",
                               log=lambda *_: None)
    assert code == EXIT_OK and res["stage"] == "screen" and res["metric"] == 0.0 and res["cost_usd"] == 0.0
    assert res["metrics"]["candidate"]["total"] == 2


def test_suite_and_run_ids_are_told_apart():
    from robots_sim_client.cli import is_suite_id

    assert is_suite_id("20261126-201929-0155") and not is_suite_id("20261126-201930-a17d5d")


def test_a_named_user_signs_in_from_the_environment_and_again_on_401(monkeypatch):
    """An AI Researcher's user: the API address, user-pool client and password come from the environment (the password
    from SSM), no CloudFormation or Cognito admin call is made, and an expired token is replaced once."""
    import boto3

    from robots_sim_client import api as rs_api

    calls: list[tuple] = []

    class FakeIdp:
        class exceptions:
            class NotAuthorizedException(Exception):
                pass

        def initiate_auth(self, **kw):
            calls.append(("auth", kw["ClientId"], kw["AuthParameters"]["USERNAME"], kw["AuthParameters"]["PASSWORD"]))
            return {"AuthenticationResult": {"IdToken": f"tok{len([c for c in calls if c[0] == 'auth'])}"}}

    class FakeSsm:
        def get_parameter(self, Name, WithDecryption):
            calls.append(("ssm", Name, WithDecryption))
            return {"Parameter": {"Value": "s3cret"}}

    def client(service, **_kw):
        assert service in ("cognito-idp", "ssm"), f"a named user makes no {service} call"
        return FakeIdp() if service == "cognito-idp" else FakeSsm()

    answers = iter([(401, {"message": "Unauthorized"}), (200, {"user": "ar-demo"}), (200, {"user": "ar-demo"})])
    seen: list[tuple] = []

    def http(api, token, method, path, body=None):
        seen.append((api, token, path))
        return next(answers)

    monkeypatch.setattr(boto3, "client", client)
    monkeypatch.setattr(rs_api, "_http", http)
    for k in ("ROBOTS_SIM_TOKEN", "ROBOTS_SIM_PASSWORD"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ROBOTS_SIM_USER", "ar-demo")
    monkeypatch.setenv("ROBOTS_SIM_PASSWORD_PARAM", "/auto-research/projects/demo/ext/robots-sim/password")
    monkeypatch.setenv("ROBOTS_SIM_API_URL", "https://api.example/")
    monkeypatch.setenv("ROBOTS_SIM_CLIENT_ID", "pool-client")
    c = rs_api.Client()
    assert c.get("/v1/me") == {"user": "ar-demo"} and c.user == "ar-demo"
    assert seen[0] == ("https://api.example", "tok1", "/v1/me") and seen[1][1] == "tok2"    # 401 -> sign in again
    assert calls[0] == ("ssm", "/auto-research/projects/demo/ext/robots-sim/password", True)
    assert ("auth", "pool-client", "ar-demo", "s3cret") in calls
    c.get("/v1/me")
    assert seen[-1][1] == "tok2"                                    # a fresh token is reused
    c.close()                                                       # a named user is never deleted
    from robots_sim_client.experiment import default_store
    assert not default_store(c).where.startswith("s3://")          # no AWS rights: the experiment store is local


# ----------------------------------------------------------------------------- candidate.yaml and its training block

TRAIN_SPEC = """name: orange
scene: s
task: t
robot: so101
candidate: candidate.yaml
baseline: {controller: smolvla, model: smolvla_pickorange_15k}
episodes: 4
budget: {episodes: 40, usd: 50}
"""
CANDIDATE = """training:
  recipe: smolvla_base
  initFrom: smolvla_pickorange_15k
  dataset: {mix: [{dataset: expert}, {dataset: leisaac, episodes: 10}]}
  steps: 5000
  acceptLicence: true
inference: {action_steps: 25, instruction: Grab orange and place into plate}
"""


class TrainingPlatform(FakePlatform):
    def __init__(self, training_status="succeeded", reason=None, **kw):
        super().__init__(**kw)
        self.training_status, self.reason = training_status, reason
        self.posts: list[tuple[str, dict]] = []

    def __call__(self, method, path, body=None):
        if method == "POST" and path in ("/v1/datasets", "/v1/trainings"):
            self.posts.append((path, body))
            if path == "/v1/datasets":
                return 202, {"datasetId": "mix1", "status": "queued", "estimate": {"usd": 0.1}}
            return 202, {"trainingId": f"t{len(self.posts)}", "status": "running", "estimate": {"usd": 6.0}}
        if path.startswith("/v1/datasets/"):
            return 200, {"datasetId": "mix1", "status": "succeeded", "cost": {"usd": 0.05}}
        if path.startswith("/v1/trainings/"):
            return 200, {"trainingId": path.rsplit("/", 1)[1], "status": self.training_status, "stage": "train",
                         "controlStacks": ["smolvla"], "cost": {"usd": 4.0}, "failureReason": self.reason}
        return super().__call__(method, path, body)


def train_project(tmp_path, candidate=CANDIDATE):
    p = project(tmp_path, TRAIN_SPEC)
    (p / "candidate.yaml").write_text(candidate)
    subprocess.run(["git", "-C", str(p), "add", "."], check=True)
    subprocess.run(["git", "-C", str(p), "-c", "user.name=t", "-c", "user.email=t@x", "commit", "-qm", "cand"], check=True)
    return p


def test_a_candidate_trains_from_a_mixture_then_is_evaluated(tmp_path):
    p = train_project(tmp_path)
    plat = TrainingPlatform()
    code, res, store = run(tmp_path, plat, p)
    assert code == EXIT_OK, res
    (dpath, dbody), (tpath, tbody) = plat.posts
    assert dbody["mix"] == [{"dataset": "expert"}, {"dataset": "leisaac", "episodes": 10}]
    assert tbody["dataset"] == "mix1" and tbody["initFrom"] == "smolvla_pickorange_15k" and tbody["robot"] == "so101"
    assert tbody["modelName"].startswith("orange_") and tbody["steps"] == 5000
    cand = plat.body["variants"][0]
    assert cand["model"] == tbody["modelName"] and cand["controller"] == "smolvla"
    assert cand["params"] == {"ACTION_STEPS": 25, "INSTRUCTION": "Grab orange and place into plate"}
    assert res["trained_model"] == tbody["modelName"] and res["training_id"] == "t2" and res["dataset_id"] == "mix1"
    assert res["training_cost_usd"] == 4.05 and store.read("orange/ledger.json")["usd"] == round(4.05 + 1.5, 2)
    # a new commit with the same training block reuses the trained model (no new mixture, no new training)
    (p / "candidate.yaml").write_text(CANDIDATE.replace("action_steps: 25", "action_steps: 50"))
    subprocess.run(["git", "-C", str(p), "-c", "user.name=t", "-c", "user.email=t@x", "commit", "-qam", "steps"], check=True)
    code, res, store = run(tmp_path, plat, p)
    assert code == EXIT_OK and len(plat.posts) == 2 and plat.body["variants"][0]["params"]["ACTION_STEPS"] == 50
    assert "training_cost_usd" not in res and store.read("orange/ledger.json")["usd"] == round(4.05 + 3.0, 2)


def test_train_wait_returns_while_the_training_runs_and_resumes_it_later(tmp_path):
    p = train_project(tmp_path)
    plat = TrainingPlatform("running")
    code, res, store = run(tmp_path, plat, p, train_wait=0)
    assert code == EXIT_TRAINING and res["status"] == "training" and "again later" in res["notes"]
    assert [x for x, _ in plat.posts] == ["/v1/datasets", "/v1/trainings"] and not hasattr(plat, "body")
    code, res, _ = run(tmp_path, plat, p, train_wait=0)                      # still running: nothing is started twice
    assert code == EXIT_TRAINING and len(plat.posts) == 2
    plat.training_status = "succeeded"
    code, res, _ = run(tmp_path, plat, p, train_wait=0, train_only=True)       # done: train only reports it
    assert code == EXIT_OK and res["status"] == "trained" and not hasattr(plat, "body")
    code, res, _ = run(tmp_path, plat, p, train_wait=0)                      # and the evaluation then runs
    assert code == EXIT_OK and res["metric"] is not None and len(plat.posts) == 2


def test_eval_wait_returns_while_the_suite_runs_then_finds_it_again(tmp_path):
    p = project(tmp_path)
    plat = FakePlatform()
    client = Client(transport=plat)
    real = client.wait_suite
    client.wait_suite = lambda *a, **k: (_ for _ in ()).throw(TimeoutError("still running"))
    store = Store(str(tmp_path / "store"))
    code, res = run_experiment(p, client, store, poll_s=0, log=lambda *_: None, timeout_s=1)
    assert code == EXIT_TRAINING and res["status"] == "evaluating"
    client.wait_suite = real
    code, res = run_experiment(p, client, store, poll_s=0, log=lambda *_: None, timeout_s=1)
    assert code == EXIT_OK and [c for c in plat.calls if c == ("POST", "/v1/suites")] == [("POST", "/v1/suites")]


def test_a_failed_training_is_the_candidates_failure_and_capacity_is_infrastructure(tmp_path):
    p = train_project(tmp_path)
    plat = TrainingPlatform("failed", "loss diverged (nan)")
    code, res, _ = run(tmp_path, plat, p)
    assert code == EXIT_CANDIDATE and "loss diverged" in res["notes"]
    plat.training_status = "succeeded"                     # e.g. the platform fixed: the same block trains again
    code, res, _ = run(tmp_path, plat, p)
    assert code == EXIT_OK and [x for x, _ in plat.posts].count("/v1/trainings") == 2
    (tmp_path / "proj").rename(tmp_path / "proj1")
    plat = TrainingPlatform("failed", "InsufficientCapacityError: no ml.g6e.xlarge")
    code, res, store = run(tmp_path, plat, train_project(tmp_path))
    assert code == EXIT_INFRA
    key = next(k for k in (tmp_path / "store" / "orange" / "trainings").iterdir())
    assert json.loads(key.read_text()) == {}                            # not cached: the next attempt trains again


def test_a_malformed_candidate_file_is_the_candidates_failure(tmp_path):
    for bad, words in (("training: {recipe: smolvla_base}", "'dataset'"), ("training: {recipe: a, dataset: b, lr: 1}", "unknown"),
                       ("model: m\ninference: {chunk: 3}", "inference"), ("{}", "needs a controller")):
        p = train_project(tmp_path, bad)
        code, res, _ = run(tmp_path, TrainingPlatform(), p)
        assert code == EXIT_CANDIDATE and words in res["notes"], (bad, res)
        import shutil
        shutil.rmtree(p)


def test_mix_and_model_import_commands(capsys):
    import robots_sim_client.cli as cli

    calls = []

    def transport(method, path, body=None):
        calls.append((method, path, body))
        if path == "/v1/models":
            return 202, {"name": "m", "status": "queued", "source": {"commit": "c" * 40}, "bytes": 9e8}
        return 202, {"datasetId": "d1", "status": "queued"}

    orig = cli.Client
    cli.Client = lambda *a, **k: orig(transport=transport)
    try:
        assert main(["dataset", "--mix", "a", "b:20", "--name", "mixed"]) == 0
        assert main(["model", "import", "--hub", "wsagi/SmolVLA-PickOrange", "--revision", "ckpt-30k", "--robot", "so101"]) == 0
    finally:
        cli.Client = orig
    assert calls[0] == ("POST", "/v1/datasets", {"mix": [{"dataset": "a"}, {"dataset": "b", "episodes": 20}], "name": "mixed"})
    assert calls[1] == ("POST", "/v1/models", {"hub": "wsagi/SmolVLA-PickOrange", "robot": "so101", "revision": "ckpt-30k"})


def test_cancel_mine_cancels_only_what_is_still_running(capsys):
    import robots_sim_client.cli as cli

    calls = []

    def transport(method, path, body=None):
        calls.append((method, path))
        if path == "/v1/costs":
            return 200, {"items": [{"kind": "run", "id": "r1", "final": False}, {"kind": "run", "id": "r2", "final": True},
                                   {"kind": "training", "id": "t1", "final": False},
                                   {"kind": "dataset", "id": "d1", "final": False}]}
        return 200, {"status": "cancelled"}

    orig = cli.Client
    cli.Client = lambda *a, **k: orig(transport=transport)
    try:
        assert main(["cancel", "--mine"]) == 0
    finally:
        cli.Client = orig
    assert [c for c in calls if c[0] == "POST"] == [("POST", "/v1/runs/r1/cancel"), ("POST", "/v1/trainings/t1/cancel")]


def test_an_experiment_killed_while_waiting_resumes_its_suite_instead_of_starting_another(tmp_path):
    p = project(tmp_path)
    plat = FakePlatform()
    client = Client(transport=plat)
    real = client.wait_suite
    client.wait_suite = lambda *a, **k: (_ for _ in ()).throw(TimeoutError("caller's timeout"))
    store = Store(str(tmp_path / "store"))
    code, res = run_experiment(p, client, store, poll_s=0, log=lambda *_: None)
    assert code == EXIT_INFRA
    client.wait_suite = real                                   # the next attempt (e.g. a new dispatch)
    logs = []
    code, res = run_experiment(p, client, store, poll_s=0, log=logs.append)
    assert code == EXIT_OK and res["metric"] == 0.75
    assert [c for c in plat.calls if c == ("POST", "/v1/suites")] == [("POST", "/v1/suites")]
    assert any("resuming suite" in m for m in logs)
    # once scored, the pending suite is gone: a different experiment hash or commit starts fresh
    assert store.read("lift/pending/" + res["commit"] + "-" + res["experiment_hash"] + ".json") == {}


# ----------------------------------------------------------------------------- the baseline is scored once; dense metric


class ItemsPlatform(FakePlatform):
    """A platform whose runs place items: the candidate 1.2 per episode, the baseline 0.2 (10 of its 20 episodes: 1 item)."""

    def __init__(self):
        super().__init__(scores=(0.0, 0.0))
        self.variants: list[dict] = []

    def __call__(self, method, path, body=None):
        if method == "POST" and path == "/v1/suites":
            self.variants = body["variants"]
            self.body = body
            return 202, {"suiteId": "s1", "runs": [{"label": v["label"], "runId": f"r-{v['label']}"} for v in body["variants"]]}
        if method == "GET" and path.startswith("/v1/suites/"):
            runs = []
            for v in self.variants:
                cand = v["label"] == "candidate"
                runs.append({"label": v["label"], "runId": f"r-{v['label']}", "status": "succeeded",
                             "metrics": {"done": 4, "total": 4, "infrastructureFailures": 0, "successRate": 0.0,
                                         "successes": 0, "itemsPlacedMean": 1.25 if cand else 0.25, "itemsTotal": 3}})
            return 200, {"suiteId": "s1", "status": "done", "costUsd": 0.6 * len(runs), "runs": runs,
                         "pairs": [{"a": "candidate", "b": "baseline", "pMcNemar": 1.0, "items": {"meanDiff": 1.0}}]
                         if len(runs) == 2 else []}
        if method == "GET" and path.startswith("/v1/runs/r-"):
            cand = path.endswith("candidate")
            return 200, {"episodes": [{"itemId": f"ep-{i + 1:03d}", "status": "failed", "instance": {"index": i},
                                       "verdict": {"success": False, "itemsInContainer": (1 + i % 2) if cand else int(i == 0),
                                                   "itemsEverInContainer": []}} for i in range(4)]}
        return super().__call__(method, path, body)


ITEMS_SPEC = SPEC.replace("episodes: 4", "episodes: 4\nmetric: items_placed")


def test_items_placed_is_a_metric_and_the_baseline_is_scored_once(tmp_path):
    p = project(tmp_path, ITEMS_SPEC)
    plat = ItemsPlatform()
    code, res, store = run(tmp_path, plat, p)
    assert code == EXIT_OK, res
    assert [v["label"] for v in plat.variants] == ["candidate", "baseline"]
    assert res["metric_name"] == "items_placed" and res["metric"] == 1.25 and res["baseline_metric"] == 0.25
    assert res["gain"] == 1.0 and res["success_rate"] == 0.0 and not res["baseline_cached"]
    assert store.read("lift/ledger.json")["episodes"] == 8
    cached = store.read(f"lift/baselines/{res['experiment_hash']}.json")
    assert cached["metrics"]["itemsPlacedMean"] == 0.25 and len(cached["episodes"]) == 4
    # a new commit: the baseline is not run again, and its episodes pair with the candidate's
    (p / "note.txt").write_text("x")
    subprocess.run(["git", "-C", str(p), "add", "."], check=True)
    subprocess.run(["git", "-C", str(p), "-c", "user.name=t", "-c", "user.email=t@x", "commit", "-qm", "again"], check=True)
    code, res2, store = run(tmp_path, plat, p)
    assert code == EXIT_OK and [v["label"] for v in plat.variants] == ["candidate"]
    assert res2["baseline_cached"] and res2["baseline_metric"] == 0.25 and res2["gain"] == 1.0
    assert res2["paired_items"]["meanDiff"] == 1.25 and res2["paired_items"]["paired"] == 4      # computed from the episodes
    assert res2["cost_usd"] == 0.6 and store.read("lift/ledger.json")["episodes"] == 12


def test_shared_run_parameters_reach_both_sides_and_the_hash(tmp_path):
    spec = ITEMS_SPEC.replace("budget:", "params: {EPISODE_TIMEOUT_SCALE: 0.5, STALL_STOP_S: 20}\nbudget:")
    plat = ItemsPlatform()
    code, res, _ = run(tmp_path, plat, project(tmp_path, spec))
    assert code == EXIT_OK
    for v in plat.variants:
        assert v["params"]["EPISODE_TIMEOUT_SCALE"] == 0.5 and v["params"]["STALL_STOP_S"] == 20
    other = ITEMS_SPEC
    from robots_sim_client.experiment import experiment_hash, load_spec

    a, b = tmp_path / "a", tmp_path / "b"
    for d, t in ((a, spec), (b, other)):
        d.mkdir()
        (d / "experiment.yaml").write_text(t)
    assert experiment_hash(load_spec(a), "development") != experiment_hash(load_spec(b), "development")


def test_train_takes_a_plugin_with_parameters_and_overrides(capsys):
    import robots_sim_client.cli as cli
    from robots_sim_client.cli import main
    calls = []

    def transport(method, path, body=None):
        calls.append((method, path, body))
        return 202, {"trainingId": "t9", "status": "queued"}

    orig = cli.Client

    class Client(orig):
        def component(self, source, params=None):
            return {"bundle": "b" * 32, "git": {}, **({"params": params} if params else {})}
    cli.Client = lambda *a, **k: Client(transport=transport)
    try:
        assert main(["train", "fauna_sprout_walk", "--model-name", "m1", "--component", "components/sprout_ppo_kl",
                     "--component-params", '{"beta": 0.5}', "--hp", "agent.algorithm.class_name=HIMPPOKL",
                     "--hp", "agent.algorithm.lam=0.9", "--set", "iterations=150", "--set", "video=true"]) == 0
    finally:
        cli.Client = orig
    assert calls[0][2] == {"recipe": "fauna_sprout_walk", "component": {"bundle": "b" * 32, "git": {}, "params": {"beta": 0.5}},
                           "hyperparameters": {"agent.algorithm.class_name": "HIMPPOKL", "agent.algorithm.lam": 0.9},
                           "modelName": "m1", "iterations": 150, "video": True}


def test_experiment_item_names_carry_the_robots_sim_user():
    """A project made again gets a new robots-sim user: its models and mixtures must not take the names of those an
    earlier project made, which the new user cannot see (a 409 naming a hidden model)."""
    from robots_sim_client.candidate import _item_name
    from robots_sim_contracts.training import NAME_RE

    class C:
        def __init__(self, user):
            self.user = user

    h = "884c57158c45"
    old, new = _item_name(C("ar-sprout-walk-open-051c48"), "sprout-walk-open", h), _item_name(C("ar-sprout-walk-open-20a954"), "sprout-walk-open", h)
    assert old != new and old.startswith("sprout_walk_open_") and old.endswith("_" + h)
    assert _item_name(C(None), "sprout-walk-open", h) == "sprout_walk_open_" + h          # a fixed token: no user known
    assert _item_name(C("u"), "p", h, "mix_").endswith("_mix_" + h)
    longest = _item_name(C("ar-" + "x" * 40 + "-abcdef"), "x" * 80, h)
    assert NAME_RE.match(longest), longest
