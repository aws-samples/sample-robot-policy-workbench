"""A toy replacement loop for fauna-lab's runner (level 4): ``api.set_rollout_engine(factory)``.

The runner calls ``factory(runner)`` once its algorithm, environment and normalisers exist, and then, each iteration,
``engine.collect(...)``, ``engine.compute_returns()`` and ``engine.update()`` in place of its own loop. It keeps writing checkpoints
through ``engine.checkpoint_view()`` and tells the engine when one was loaded. The engine owns the rollout (what is stored, from
which policy) and the update; the actor-critic and the optimizer stay the runner's (``runner.alg``), which is what keeps the exported
actor the same structure.
"""
from __future__ import annotations

import contextlib


def register(api, params):
    class SingleStepEngine:
        def __init__(self, runner):
            self.runner = runner
            self.last_critic_obs = None

        def collect(self, obs, critic_obs, *, it, start_iter, ep_infos, hook):
            r = self.runner
            alg = r.alg
            infos = {}
            for step in range(r.num_steps_per_env):
                actions = alg.act(obs, critic_obs)
                obs, rewards, dones, infos = r.env.step(actions)
                obs = r.obs_normalizer(obs)
                observations = infos["observations"]
                critic_obs = r.critic_obs_normalizer(observations["critic"]) if "critic" in observations else obs
                obs, critic_obs = obs.to(r.device), critic_obs.to(r.device)
                alg.process_env_step(rewards.to(r.device), dones.to(r.device), infos)
                if "episode" in infos:
                    ep_infos.append(infos["episode"])
                elif "log" in infos:
                    ep_infos.append(infos["log"])
                if hook is not None and it > start_iter:
                    hook.on_step(r, it, step, dones)
            self.last_critic_obs = critic_obs
            return obs, critic_obs, infos

        def compute_returns(self):
            self.runner.alg.compute_returns(self.last_critic_obs)

        def update(self):
            alg = self.runner.alg
            kept = alg.num_learning_epochs, alg.num_mini_batches
            alg.num_learning_epochs, alg.num_mini_batches = 1, 1            # one gradient step on the whole batch
            try:
                return alg.update()
            finally:
                alg.num_learning_epochs, alg.num_mini_batches = kept

        def checkpoint_view(self):
            return contextlib.nullcontext()

        def on_checkpoint_loaded(self):
            pass

    api.set_rollout_engine(SingleStepEngine)
