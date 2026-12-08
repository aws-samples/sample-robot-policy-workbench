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
            # the runner's logging reads these attributes (``learn`` only aliases them): an engine that does not fill them logs no mean
            # reward, and the platform's smoke gate refuses a job without one
            done_masks, done_rewards, done_lengths = [], [], []
            for step in range(r.num_steps_per_env):
                actions = alg.act(obs, critic_obs)
                obs, rewards, dones, infos = r.env.step(actions)
                obs = r.obs_normalizer(obs)
                observations = infos["observations"]
                critic_obs = r.critic_obs_normalizer(observations["critic"]) if "critic" in observations else obs
                obs, critic_obs = obs.to(r.device), critic_obs.to(r.device)
                rewards, dones = rewards.to(r.device), dones.to(r.device)
                alg.process_env_step(rewards, dones, infos)
                r.cur_reward_sum += rewards
                r.cur_episode_length += 1
                mask = dones > 0
                done_masks.append(mask)
                done_rewards.append(r.cur_reward_sum.clone())
                done_lengths.append(r.cur_episode_length.clone())
                r.cur_reward_sum[mask] = 0.0
                r.cur_episode_length[mask] = 0.0
                if "episode" in infos:
                    ep_infos.append(infos["episode"])
                elif "log" in infos:
                    ep_infos.append(infos["log"])
                if hook is not None and it > start_iter:
                    hook.on_step(r, it, step, dones)
            if done_masks:
                import torch
                masks = torch.stack(done_masks)
                r.rewbuffer.extend(torch.stack(done_rewards)[masks].cpu().numpy().tolist())
                r.lenbuffer.extend(torch.stack(done_lengths)[masks].cpu().numpy().tolist())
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
