"""Training experiments (client/robots_sim_client/experiment_train.py): the score is a training job's evaluation."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "contracts"), str(ROOT / "client")]
from robots_sim_client import experiment as X  # noqa: E402
from robots_sim_client import experiment_train as T  # noqa: E402

HARNESS = {"seed": 4242, "terrain": "flat", "steps": 1000}


def _ours(mean, falls=0.0, peak=12.0, n=8, shift=0.0):
    per = [{"tracking_score": min(1.0, max(0.0, mean + shift * (i - n / 2) / n)), "fell": False, "peak_current_a": peak,
            "rms_lin": 0.1, "rms_ang": 0.1} for i in range(n)]
    return {"episodes": n, "tracking_score": {"mean": mean, "ci95": 0.03}, "fall_rate": falls, "rms_lin": 0.1, "rms_ang": 0.1,
            "peak_current_a": peak, "per_episode": per}


class _Client:
    def __init__(self, evals):
        self.evals, self.started = evals, []

    def get(self, path):
        assert path == "/v1/trainings"
        return {"items": [{"trainingId": f"t_{m}", "modelName": m, "status": "succeeded", "finishedAt": "2026-12-08"}
                          for m in self.evals]}

    def training(self, tid):
        m = tid[2:]
        return {"media": {"evaluation": {"harness": HARNESS, "seed": 4242, "ours": self.evals[m]}}}

    def start_training(self, **body):
        self.started.append(body)
        self.evals["trained_model"] = _ours(0.7)
        return {"trainingId": "t_new"}

    def wait_for(self, fn, **kw):
        raise TimeoutError("still running")


class _Store:
    def __init__(self): self.d = {}
    def read(self, k): return self.d.get(k)
    def write(self, k, v): self.d[k] = v


def _project(tmp_path, cand, **spec):
    (tmp_path / "experiment.yaml").write_text(yaml.safe_dump({"name": "p", "robot": "sprout", "engine": "fauna",
                                                             "candidate": "candidate.yaml", "baseline": {"model": "ref"}, **spec}))
    (tmp_path / "candidate.yaml").write_text(yaml.safe_dump(cand))
    return tmp_path


def test_a_model_is_scored_against_the_baseline_episode_by_episode(tmp_path):
    proj = _project(tmp_path, {"model": "cand"}, limits={"iterations": 100})
    c = _Client({"ref": _ours(0.50), "cand": _ours(0.62, shift=0.0)})
    code, r = X.run_experiment(proj, c, _Store(), poll_s=0)
    assert code == 0 and r["status"] == "ok" and r["metric"] == pytest.approx(0.62) and r["gain"] == pytest.approx(0.12)
    assert r["paired"]["wins"] == 8 and r["paired"]["losses"] == 0 and r["paired"]["p"] == pytest.approx(2 / 256, abs=1e-5)
    assert r["baseline_model"] == "ref" and r["engine"] == "fauna"


def test_a_constraint_makes_the_result_invalid_with_the_reason(tmp_path):
    proj = _project(tmp_path, {"model": "cand"}, constraints={"peak_current_a": {"max": 20}})
    c = _Client({"ref": _ours(0.5), "cand": _ours(0.9, peak=31.0)})
    code, r = X.run_experiment(proj, c, _Store(), poll_s=0)
    assert code == 1 and r["status"] == "invalid" and "peak_current_a" in r["notes"] and r["metric"] is None


def test_different_harnesses_are_refused(tmp_path):
    proj = _project(tmp_path, {"model": "cand"})
    c = _Client({"ref": _ours(0.5), "cand": _ours(0.6)})
    orig = c.training
    c.training = lambda tid: ({"media": {"evaluation": {"harness": {**HARNESS, "seed": 1}, "ours": c.evals["cand"]}}}
                              if tid == "t_cand" else orig(tid))
    code, r = X.run_experiment(proj, c, _Store(), poll_s=0)
    assert code == 2 and "different harnesses" in r["notes"]


def test_limits_stop_a_long_training_before_it_starts(tmp_path):
    proj = _project(tmp_path, {"training": {"recipe": "fauna_sprout_walk", "iterations": 5000, "acceptLicence": True}},
                    limits={"iterations": 1500})
    c = _Client({"ref": _ours(0.5)})
    code, r = X.run_experiment(proj, c, _Store(), poll_s=0)
    assert code == 1 and "limits" in r["notes"] and not c.started


def test_a_training_block_trains_then_scores(tmp_path):
    proj = _project(tmp_path, {"training": {"recipe": "fauna_sprout_walk", "iterations": 100, "acceptLicence": True}},
                    limits={"iterations": 1500})
    c = _Client({"ref": _ours(0.5)})

    class TrainingClient(_Client):
        def training(self, tid):
            if tid == "t_new":
                return {"status": "succeeded", "cost": {"usd": 9.5}, "controlStacks": [],
                        "media": {"evaluation": {"harness": HARNESS, "ours": self.evals["trained_model"]}}}
            return super().training(tid)

        def get(self, path):
            d = super().get(path)
            d["items"].append({"trainingId": "t_new", "modelName": self.started[0]["modelName"] if self.started else "x",
                               "status": "succeeded", "finishedAt": "2027"})
            self.evals.setdefault(self.started[0]["modelName"] if self.started else "x", self.evals.get("trained_model", _ours(0.7)))
            return d

        def wait_for(self, fn, **kw): return fn()

    c = TrainingClient({"ref": _ours(0.5)})
    code, r = X.run_experiment(proj, c, _Store(), poll_s=0)
    assert c.started and c.started[0]["recipe"] == "fauna_sprout_walk" and c.started[0]["iterations"] == 100
    assert code == 0 and r["metric"] == pytest.approx(0.7)


def test_sign_test():
    r = T.sign_test([1, 2, 3, 4, 5, 6], [0, 0, 0, 0, 0, 7])
    assert r["wins"] == 5 and r["losses"] == 1 and r["p"] == pytest.approx(0.21875)
    assert T.sign_test([1, 1], [1, 1])["p"] == 1.0


def test_bad_spec_is_an_error_of_the_project(tmp_path):
    (tmp_path / "experiment.yaml").write_text(yaml.safe_dump({"robot": "sprout", "engine": "fauna", "candidate": {"model": "x"},
                                                             "baseline": {"controller": "c"}}))
    code, r = X.run_experiment(tmp_path, _Client({}), _Store(), poll_s=0)
    assert code == 2


# ----------------------------------------------------------------------------- the compute limit

def test_the_wall_clock_limit_goes_into_the_training_request(tmp_path):
    proj = _project(tmp_path, {"training": {"recipe": "fauna_sprout_walk", "iterations": 100, "acceptLicence": True}},
                    limits={"iterations": 1500, "train_wall_min": 60})
    c = _Client({"ref": _ours(0.5)})
    X.run_experiment(proj, c, _Store(), poll_s=0, train_wait=0)       # start it, look once, come back later (exit 76)
    assert c.started and c.started[0]["trainWallMin"] == 60


def test_a_candidate_cannot_ask_for_more_wall_clock_than_the_limit(tmp_path):
    proj = _project(tmp_path, {"training": {"recipe": "fauna_sprout_walk", "iterations": 100, "trainWallMin": 120,
                                            "acceptLicence": True}}, limits={"train_wall_min": 60})
    c = _Client({"ref": _ours(0.5)})
    code, r = X.run_experiment(proj, c, _Store(), poll_s=0)
    assert code == 1 and "wall-clock" in r["notes"] and not c.started


def test_the_estimate_comes_from_the_measured_speed_and_the_price_and_is_capped_by_the_wall_clock():
    full = T.estimate_usd({"recipe": "fauna_sprout_walk", "iterations": 700})
    cut = T.estimate_usd({"recipe": "fauna_sprout_walk", "iterations": 700, "trainWallMin": 30})
    assert 8.0 < full < 10.0 and cut < full and cut == pytest.approx((30 * 60 + 1200) / 3600 * 7.3066375, abs=0.01)
    assert T.estimate_usd({"recipe": "smolvla_base"}) is None


def test_an_estimate_over_the_budget_stops_before_anything_starts(tmp_path):
    proj = _project(tmp_path, {"training": {"recipe": "fauna_sprout_walk", "iterations": 700, "acceptLicence": True}},
                    budget={"usd": 5})
    c = _Client({"ref": _ours(0.5)})
    code, r = X.run_experiment(proj, c, _Store(), poll_s=0)
    assert code == 3 and "would cost up to" in r["notes"] and not c.started


def test_a_named_model_must_have_been_trained_within_the_limits(tmp_path):
    proj = _project(tmp_path, {"model": "cand"}, limits={"iterations": 700, "train_wall_min": 60})
    c = _Client({"ref": _ours(0.5), "cand": _ours(0.9)})
    orig = c.training

    def training(tid):
        d = orig(tid)
        return {**d, "iterations": 20000, "numEnvs": 4096} if tid == "t_cand" else d
    c.training = training
    code, r = X.run_experiment(proj, c, _Store(), poll_s=0)
    assert code == 1 and "not trained within the limits" in r["notes"]
    c.training = lambda tid: {**orig(tid), "iterations": 700, "numEnvs": 4096, "trainWallMin": 60}
    assert X.run_experiment(proj, c, _Store(), poll_s=0)[0] == 0
