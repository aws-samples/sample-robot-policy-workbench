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
    rm.PPOS["HIMPPO"] = HIMPPO
    api = fp.PluginAPI(rm, log=lambda *_: None)
    fp.load_plugin(EXAMPLE, "sprout_value_huber.plugin:register", {"delta": 0.5}, api)
    cls = rm.PPOS["HIMPPOHuber"]
    assert issubclass(cls, HIMPPO)
    big = cls()._get_value_loss(torch.tensor([10.0]), torch.tensor([10.0]), torch.tensor([0.0]))
    assert float(big) == pytest.approx(0.5 * (10.0 - 0.25))      # linear beyond delta: a squared error would be 100


def test_the_kl_plugin_adds_a_penalty_that_has_a_gradient(monkeypatch):
    torch = pytest.importorskip("torch")
    him = types.ModuleType("fauna_lab.rl.him.him_ppo")

    class HIMPPO:
        def _adapt_learning_rate(self, sigma, old_sigma, mu, old_mu):
            return None

        def _get_symmetry_loss(self, obs, critic_obs, mu, value):
            return torch.zeros(()), torch.zeros(())
    him.HIMPPO = HIMPPO
    for name in ("fauna_lab", "fauna_lab.rl", "fauna_lab.rl.him"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "fauna_lab.rl.him.him_ppo", him)
    rm = _runner()
    rm.PPOS["HIMPPO"] = HIMPPO
    api = fp.PluginAPI(rm, log=lambda *_: None)
    fp.load_plugin(ROOT / "examples" / "components" / "sprout_ppo_kl", "sprout_ppo_kl.plugin:register", {"beta": 2.0}, api)
    ppo = rm.PPOS["HIMPPOKL"]()
    mu = torch.tensor([[1.0, 0.0]], requires_grad=True)
    sigma = torch.ones(1, 2)
    ppo._adapt_learning_rate(sigma, sigma, mu, torch.zeros(1, 2))
    penalty, value = ppo._get_symmetry_loss(None, None, None, None)
    assert float(penalty.detach()) == pytest.approx(2.0 * 0.5, abs=1e-3)    # KL of unit Gaussians 1 apart in one mean: 0.5
    penalty.backward()
    assert float(mu.grad[0, 0]) == pytest.approx(2.0, abs=1e-3)
    assert float(value) == 0.0
    assert ppo._get_symmetry_loss(None, None, None, None)[0] == 0           # the penalty is added once per batch


def _fake_fauna(monkeypatch, torch, **modules):
    for name in ("fauna_lab", "fauna_lab.rl", "fauna_lab.rl.him"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    for name, attrs in modules.items():
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        monkeypatch.setitem(sys.modules, name, m)


def test_the_value_norm_plugin_scales_the_loss_by_the_returns_spread(monkeypatch):
    torch = pytest.importorskip("torch")

    class HIMPPO:
        use_clipped_value_loss = False

        def _get_value_loss(self, value, target, returns):
            return (returns - value).square().mean()
    _fake_fauna(monkeypatch, torch, **{"fauna_lab.rl.him.him_ppo": {"HIMPPO": HIMPPO}})
    rm = _runner()
    rm.PPOS["HIMPPO"] = HIMPPO
    api = fp.PluginAPI(rm, log=lambda *_: None)
    fp.load_plugin(ROOT / "examples" / "components" / "sprout_value_norm", "sprout_value_norm.plugin:register", {}, api)
    ppo = rm.PPOS["HIMPPOValueNorm"]()
    returns = torch.tensor([0.0, 100.0, 200.0, 300.0])
    big = float(ppo._get_value_loss(returns + 10.0, returns, returns))
    small_returns = returns / 100.0
    ppo2 = rm.PPOS["HIMPPOValueNorm"]()
    small = float(ppo2._get_value_loss(small_returns + 0.1, small_returns, small_returns))
    assert big == pytest.approx(small, rel=1e-4)                  # the same relative error gives the same loss at any scale
    with pytest.raises(fp.PluginError, match="momentum"):
        fp.load_plugin(ROOT / "examples" / "components" / "sprout_value_norm", "sprout_value_norm.plugin:register",
                       {"momentum": 0}, fp.PluginAPI(_runner(), log=lambda *_: None))


def test_the_layernorm_critic_plugin_builds_a_critic_with_layernorms(monkeypatch):
    torch = pytest.importorskip("torch")
    nn = torch.nn

    class HIMActorCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_critic_obs = 6
            self.cfg = types.SimpleNamespace(critic=types.SimpleNamespace(mlp_hidden_dims=[8, 4], activation_fn="elu"),
                                             num_value_heads=1)
            self.critic = nn.Linear(6, 1)

    def build_mlp(i, hidden, act, out, layer_norm=False):
        layers, last = [], i
        for h in hidden:
            layers += [nn.Linear(last, h)] + ([nn.LayerNorm(h)] if layer_norm else []) + [act]
            last = h
        return nn.Sequential(*layers, nn.Linear(last, out))
    _fake_fauna(monkeypatch, torch, **{"fauna_lab.rl.him.him_actor_critic": {"HIMActorCritic": HIMActorCritic},
                                       "fauna_lab.rl.utils": {"build_mlp": build_mlp, "get_activation": lambda n: nn.ELU()}})
    rm = _runner()
    api = fp.PluginAPI(rm, log=lambda *_: None)
    fp.load_plugin(ROOT / "examples" / "components" / "sprout_critic_layernorm", "sprout_critic_layernorm.plugin:register", {}, api)
    critic = rm.ACTOR_CRITICS["HIMActorCriticLN"]().critic
    assert sum(isinstance(m, nn.LayerNorm) for m in critic.modules()) == 2
    assert critic(torch.zeros(3, 6)).shape == (3, 1)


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


def test_the_toy_engine_collects_a_rollout_and_updates_once(monkeypatch):
    torch = pytest.importorskip("torch")
    rm = _runner()
    api = fp.PluginAPI(rm, log=lambda *_: None)
    fp.load_plugin(ROOT / "examples" / "components" / "sprout_single_step_engine",
                   "sprout_single_step_engine.plugin:register", {}, api)
    assert rm.ROLLOUT_ENGINE_FACTORY.__name__ == "SingleStepEngine"
    calls = []

    class Alg:
        num_learning_epochs, num_mini_batches = 5, 4

        def act(self, obs, critic_obs):
            calls.append("act")
            return torch.zeros(2, 3)

        def process_env_step(self, rewards, dones, infos):
            calls.append("step")

        def compute_returns(self, critic_obs):
            calls.append(("returns", critic_obs.shape[-1]))

        def update(self):
            calls.append(("update", self.num_learning_epochs, self.num_mini_batches))
            return {"value_function": 0.0}

    class Env:
        def step(self, actions):
            self.n = getattr(self, "n", 0) + 1
            dones = torch.tensor([1.0, 0.0]) if self.n == 2 else torch.zeros(2)       # env 0 finishes after two steps
            return torch.ones(2, 4), torch.ones(2), dones, {"observations": {"critic": torch.ones(2, 6)}, "log": {"a": 1}}
    from collections import deque
    runner = types.SimpleNamespace(alg=Alg(), env=Env(), num_steps_per_env=3, device="cpu",
                                   obs_normalizer=torch.nn.Identity(), critic_obs_normalizer=torch.nn.Identity(),
                                   cur_reward_sum=torch.zeros(2), cur_episode_length=torch.zeros(2),
                                   rewbuffer=deque(maxlen=100), lenbuffer=deque(maxlen=100))
    engine = rm.ROLLOUT_ENGINE_FACTORY(runner)
    ep_infos = []
    obs, critic_obs, _ = engine.collect(torch.zeros(2, 4), torch.zeros(2, 6), it=1, start_iter=0, ep_infos=ep_infos, hook=None)
    engine.compute_returns()
    assert engine.update() == {"value_function": 0.0}
    assert calls.count("act") == 3 and calls.count("step") == 3 and len(ep_infos) == 3
    assert ("returns", 6) in calls and ("update", 1, 1) in calls
    assert list(runner.rewbuffer) == [2.0] and list(runner.lenbuffer) == [2.0]            # the finished episode's return and length
    assert runner.cur_reward_sum.tolist() == [1.0, 3.0]                                    # env 0 restarted, env 1 is mid-episode
    assert (runner.alg.num_learning_epochs, runner.alg.num_mini_batches) == (5, 4)         # restored for the next iteration
    with engine.checkpoint_view():
        pass



def test_an_algorithm_plugin_extends_the_base_it_is_given(monkeypatch):
    _fake_fauna(monkeypatch, None)

    class HIMPPO:
        use_clipped_value_loss, clip_param = True, 0.2

    class FIMPPO(HIMPPO):
        pass
    pytest.importorskip("torch")                                  # the plugins import it
    for folder, mod, suffix in (("sprout_value_huber", "sprout_value_huber", "Huber"), ("sprout_ppo_kl", "sprout_ppo_kl", "KL"),
                                ("sprout_value_norm", "sprout_value_norm", "ValueNorm")):
        rm = _runner()
        rm.PPOS.update(HIMPPO=HIMPPO, FIMPPO=FIMPPO)
        api = fp.PluginAPI(rm, log=lambda *_: None)
        fp.load_plugin(ROOT / "examples" / "components" / folder, f"{mod}.plugin:register", {"base": "FIMPPO"}, api)
        assert issubclass(rm.PPOS["FIMPPO" + suffix], FIMPPO) and "HIMPPO" + suffix not in rm.PPOS
        for key in [k for k in sys.modules if k.startswith(mod)]:
            del sys.modules[key]
        with pytest.raises(fp.PluginError, match="base 'Nope'"):
            fp.load_plugin(ROOT / "examples" / "components" / folder, f"{mod}.plugin:register", {"base": "Nope"},
                           fp.PluginAPI(_runner(), log=lambda *_: None))
        for key in [k for k in sys.modules if k.startswith(mod)]:
            del sys.modules[key]


def test_a_pipeline_chooses_a_checkpoint_under_its_log_directory(tmp_path):
    logs = tmp_path / "logs"
    (logs / "run").mkdir(parents=True)
    (logs / "run" / "model_10.pt").write_bytes(b"x")
    (tmp_path / "model_99.pt").write_bytes(b"x")
    ctx = fp.Pipeline({"training": {"seed": 1}}, lambda cfg: cfg, logs, None)
    assert fp.chosen_checkpoint(logs) is None
    ctx.choose(logs / "run" / "model_10.pt")
    assert fp.chosen_checkpoint(logs) == (logs / "run" / "model_10.pt").resolve()
    for bad in (tmp_path / "model_99.pt", logs / "run" / "nope.pt", logs / "run" / "model_10.pt.sagemaker-uploaded"):
        with pytest.raises(fp.PluginError):
            ctx.choose(bad)
    # a launcher is built from a copy of the config with the changes merged into `training`: the original stays as it was
    cfg = ctx.launcher(seed=7, num_iterations=5)
    assert cfg["training"] == {"seed": 7, "num_iterations": 5} and ctx.exp_cfg["training"] == {"seed": 1}


def test_a_pipeline_chooses_under_a_symlinked_log_directory(tmp_path):
    """In the job fauna-lab's log folder is a symlink to the job's work folder (fauna_job.py); choose() failed on it live
    (training 20261209-142625-f805ea)."""
    real = tmp_path / "work" / "logs"
    (real / "run").mkdir(parents=True)
    (real / "run" / "model_149.pt").write_bytes(b"x")
    link = tmp_path / "fauna-lab" / "logs"
    link.parent.mkdir()
    link.symlink_to(real, target_is_directory=True)
    ctx = fp.Pipeline({"training": {}}, lambda cfg: cfg, link, None)
    ctx.choose(link / "run" / "model_149.pt")
    assert (link / fp.BEST_CHECKPOINT).read_text() == "run/model_149.pt"
    assert fp.chosen_checkpoint(link) == (real / "run" / "model_149.pt").resolve()


def test_a_train_only_plugin_loads_its_entry_without_a_register(tmp_path):
    pkg = tmp_path / "pipe"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "pipeline.py").write_text("def train(ctx, params):\n    return params\n")
    fn = fp.entry_point(tmp_path, "pipe.pipeline:train")
    assert fn(None, {"a": 1}) == {"a": 1}
    with pytest.raises(fp.PluginError, match="failed to load"):
        fp.entry_point(tmp_path, "pipe.pipeline:missing_module_x.y")


def test_the_two_stage_example_runs_its_stages_in_order(tmp_path):
    logs = tmp_path / "logs" / "run"
    logs.mkdir(parents=True)
    order, trained = [], [0]

    class Launcher:
        def __init__(self, cfg):
            self.cfg = cfg["training"]

        def launch_training_session(self):
            order.append(("train", self.cfg["num_iterations"], self.cfg.get("seed"), bool(self.cfg.get("resume_train_params", {}).get("resume_training"))))
            trained[0] += self.cfg["num_iterations"]
            (logs / f"model_{trained[0]}.pt").write_bytes(b"x")

        def terminate(self):
            order.append(("terminate",))
    ctx = fp.Pipeline({"training": {"num_iterations": 10, "seed": 5}}, Launcher, tmp_path / "logs", None)
    fn = fp.entry_point(ROOT / "examples" / "components" / "sprout_staged_seeds", "sprout_staged_seeds.pipeline:train")
    fn(ctx, {"first": 4})
    assert order == [("train", 4, 5, False), ("terminate",), ("train", 6, 6, True), ("terminate",)]
    assert fp.chosen_checkpoint(tmp_path / "logs").name == "model_10.pt"
    with pytest.raises(ValueError, match="first must be"):
        fn(ctx, {"first": 10})


def test_a_plugin_sets_its_exporter_and_the_launcher_applies_it():
    api = fp.PluginAPI(_runner(), log=lambda *_: None)
    assert api.exporter is None
    with pytest.raises(fp.PluginError):
        api.set_exporter("not a class")
    api.set_exporter(dict)
    assert api.exporter is dict and api.registered[-1] == {"what": "exporter", "name": "dict"}


def test_the_actor_layernorm_example_registers_a_critic_class_and_an_exporter(monkeypatch):
    torch = pytest.importorskip("torch")
    nn = torch.nn
    built = {}

    class HIMActorCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_actor_obs, self.num_actions = 10, 4
            self.cfg = types.SimpleNamespace(actor=types.SimpleNamespace(mlp_hidden_dims=[8, 8], activation_fn="elu"))
            self.actor = nn.Linear(10, 4)

    class HIMPolicyWrapper:
        pass

    def build_mlp(i, hidden, act, out, layer_norm=False):
        built["layer_norm"] = layer_norm
        layers, last = [], i
        for h in hidden:
            layers += [nn.Linear(last, h)] + ([nn.LayerNorm(h)] if layer_norm else []) + [act]
            last = h
        return nn.Sequential(*layers, nn.Linear(last, out))
    _fake_fauna(monkeypatch, torch, **{"fauna_lab.rl.him.him_actor_critic": {"HIMActorCritic": HIMActorCritic},
                                       "fauna_lab.rl.inference.him": {"HIMPolicyWrapper": HIMPolicyWrapper},
                                       "fauna_lab.rl.utils": {"build_mlp": build_mlp, "get_activation": lambda n: nn.ELU()}})
    rm = _runner()
    api = fp.PluginAPI(rm, log=lambda *_: None)
    fp.load_plugin(ROOT / "examples" / "components" / "sprout_actor_layernorm", "sprout_actor_layernorm.plugin:register", {}, api)
    actor = rm.ACTOR_CRITICS["HIMActorCriticActorLN"]().actor
    assert built["layer_norm"] is True and sum(isinstance(m, nn.LayerNorm) for m in actor.modules()) == 2
    assert issubclass(api.exporter, HIMPolicyWrapper) and api.exporter is not HIMPolicyWrapper
