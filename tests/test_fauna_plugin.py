"""Plugins of fauna-lab's trainer: the manifest, the platform-owned API object, the loader, the request and the candidate."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "contracts"), str(ROOT / "client"), str(ROOT / "images" / "rl" / "trainer"), str(ROOT / "tests")]
from robots_sim_contracts import component as cmp  # noqa: E402
import fauna_plugin as fp  # noqa: E402

EXAMPLE = ROOT / "examples" / "components" / "sprout_value_huber"


def _runner():
    return types.SimpleNamespace(PPOS={"HIMPPO": object}, ACTOR_CRITICS={"HIMActorCritic": object}, ROLLOUT_ENGINE_FACTORY=None,
                                 TRAINING_HOOK_FACTORY=None, SYMMETRY_MANAGER_CLASS=object)


# ----------------------------------------------------------------------------- the manifest

def test_the_example_validates():
    doc = cmp.validate(EXAMPLE)
    assert doc["engine"] == "fauna_lab" and doc["register"] == "sprout_value_huber.plugin:register"


@pytest.mark.parametrize("patch,needle", [
    ({"register": None}, "needs 'register' and/or 'train'"),
    ({"register": "no_colon"}, "register: 'package.module:function'"),
    ({"engine": "other"}, "engine: only"),
    ({"kind": "policy", "entrypoint": "a.b:c"}, "engine: only a recipe"),
])
def test_manifest_problems(patch, needle):
    doc = {"name": "p", "kind": "recipe", "engine": "fauna_lab", "register": "a.b:c", "robots": ["sprout"], "params": {}}
    doc.update(patch)
    doc = {k: v for k, v in doc.items() if v is not None}
    assert any(needle in x for x in cmp.check_manifest(doc))


def test_a_missing_module_and_a_stock_recipe_still_validate_as_before(tmp_path):
    (tmp_path / "component.yaml").write_text(yaml.safe_dump({"name": "pp", "kind": "recipe", "engine": "fauna_lab",
                                                             "register": "nope.mod:register", "robots": ["sprout"]}))
    with pytest.raises(cmp.ComponentError, match="module nope.mod is not in the folder"):
        cmp.validate(tmp_path)
    assert not cmp.check_manifest({"name": "bc", "kind": "recipe", "entrypoint": "a.b:train", "policy": "a.b:make",
                                   "robots": ["so101"]})


# ----------------------------------------------------------------------------- the API object and the loader

def test_registrations_are_logged_and_refuse_duplicates():
    rm, lines = _runner(), []
    api = fp.PluginAPI(rm, log=lines.append)
    api.register_ppo("MyPPO", int)
    api.register_actor_critic("MyCritic", str)
    api.set_rollout_engine(lambda runner: None)
    api.patch_env_cfg(lambda cfg: None)
    assert rm.PPOS["MyPPO"] is int and rm.ACTOR_CRITICS["MyCritic"] is str and rm.ROLLOUT_ENGINE_FACTORY is not None
    assert [r["what"] for r in api.registered] == ["algorithm", "actor-critic", "rollout engine", "environment patch"]
    assert any("[plugin] algorithm: MyPPO" in l for l in lines)
    with pytest.raises(fp.PluginError, match="exists already"):
        api.register_ppo("HIMPPO", int)
    with pytest.raises(fp.PluginError, match="letters, digits"):
        api.register_ppo("bad name", int)
    assert api.ppos["MyPPO"] is int and "HIMPPO" in api.ppos


def test_env_patches_run_in_order_on_the_cfg():
    api = fp.PluginAPI(_runner(), log=lambda *_: None)
    cfg = types.SimpleNamespace(trace=[])
    api.patch_env_cfg(lambda c: c.trace.append(1))
    api.patch_env_cfg(lambda c: c.trace.append(2))
    api.apply_env_patches(cfg)
    assert cfg.trace == [1, 2]


def test_the_loader_calls_register_with_the_params_and_reports_a_plugin_error(tmp_path):
    pkg = tmp_path / "plug_ok"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "m.py").write_text("def register(api, params):\n    api.register_ppo('FromPlugin' + str(params['n']), int)\n"
                              "def boom(api, params):\n    raise ValueError('bad idea')\n")
    api = fp.PluginAPI(_runner(), log=lambda *_: None)
    fp.load_plugin(tmp_path, "plug_ok.m:register", {"n": 3}, api)
    assert api.registered[0]["name"] == "FromPlugin3"
    with pytest.raises(fp.PluginError, match="plug_ok.m:boom failed: ValueError"):
        fp.load_plugin(tmp_path, "plug_ok.m:boom", {}, api)


def test_the_example_plugin_registers_a_huber_ppo(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    him = types.ModuleType("fauna_lab.rl.him.him_ppo")

    class HIMPPO:
        use_clipped_value_loss, clip_param = True, 0.2
    him.HIMPPO = HIMPPO
    for name in ("fauna_lab", "fauna_lab.rl", "fauna_lab.rl.him"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "fauna_lab.rl.him.him_ppo", him)
    rm = _runner()
    api = fp.PluginAPI(rm, log=lambda *_: None)
    fp.load_plugin(EXAMPLE, "sprout_value_huber.plugin:register", {"delta": 0.5}, api)
    cls = rm.PPOS["HIMPPOHuber"]
    assert issubclass(cls, HIMPPO)
    big = cls()._get_value_loss(torch.tensor([10.0]), torch.tensor([10.0]), torch.tensor([0.0]))
    assert float(big) == pytest.approx(0.5 * (10.0 - 0.25))      # linear beyond delta: a squared error would be 100


# ----------------------------------------------------------------------------- the request and the candidate

def test_class_names_are_allowed_overrides_and_checked():
    from robots_sim_contracts.training import rl_overrides
    assert rl_overrides({"agent.algorithm.class_name": "HIMPPOHuber"}, "fauna_sprout_walk") == ['agent.algorithm.class_name="HIMPPOHuber"']
    with pytest.raises(ValueError):
        rl_overrides({"agent.algorithm.class_name": "not a name!"}, "fauna_sprout_walk")


def test_the_candidate_pushes_the_plugin_and_trains_once_per_content(tmp_path):
    from robots_sim_client import candidate as C
    (tmp_path / "candidate.yaml").write_text(yaml.safe_dump({"training": {
        "recipe": "fauna_sprout_walk", "iterations": 50, "acceptLicence": True, "component": "components/p",
        "componentParams": {"delta": 2.0}, "agent": {"algorithm.class_name": "HIMPPOHuber"}}}))
    spec = {"name": "x", "robot": "sprout", "candidate": "candidate.yaml"}
    cand = C.load_candidate(tmp_path, spec)

    class Client:
        def __init__(self): self.started, self.commit = [], "aaa"
        def component(self, path, params=None):
            return {"bundle": "b" * 32, "git": {"commit": self.commit}, **({"params": params} if params else {})}
        def start_training(self, **body):
            self.started.append(body)
            return {"trainingId": "t1"}
        def training(self, tid): return {"status": "succeeded", "cost": {"usd": 1.0}, "controlStacks": []}
        def wait_for(self, fn, **kw): return fn()

    class Store:
        def __init__(self): self.d = {}
        def read(self, k): return self.d.get(k)
        def write(self, k, v): self.d[k] = v

    c, store = Client(), Store()
    p = C.prepare(tmp_path, spec, cand, c, store, log=lambda *_: None)
    assert p.error is None and c.started[0]["component"]["bundle"] == "b" * 32 and c.started[0]["component"]["params"] == {"delta": 2.0}
    assert c.started[0]["hyperparameters"] == {"agent.algorithm.class_name": "HIMPPOHuber"}
    c.commit = "bbb"                                    # pushed from another commit, same content: not another training
    C.prepare(tmp_path, spec, cand, c, store, log=lambda *_: None)
    assert len(c.started) == 1


def test_the_candidate_rejects_a_bad_component_field(tmp_path):
    from robots_sim_client import candidate as C
    for bad in ({"component": 3}, {"componentParams": {"a": 1}}):
        (tmp_path / "candidate.yaml").write_text(yaml.safe_dump({"training": {"recipe": "fauna_sprout_walk", **bad}}))
        with pytest.raises(C.CandidateError):
            C.load_candidate(tmp_path, {"name": "x", "robot": "sprout", "candidate": "candidate.yaml"})


def test_hyperparameter_quotes_are_removed_only_when_they_wrap_the_value():
    import importlib.util
    spec = importlib.util.spec_from_file_location("rl_job_q", ROOT / "images" / "rl" / "trainer" / "rl_job.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.unquote('"fauna_lab"') == "fauna_lab" and m.unquote("30") == "30"
    assert m.unquote('agent.algorithm.class_name="HIMPPOHuber"') == 'agent.algorithm.class_name="HIMPPOHuber"'
    assert m.unquote('"a=\\"X\\""') == 'a="X"'
    assert m.unquote('a="x" b="y"') == 'a="x" b="y"'
