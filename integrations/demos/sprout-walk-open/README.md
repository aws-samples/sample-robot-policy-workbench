# Sprout walking, every lever open: improve a velocity-tracking policy from a fixed training budget

**Goal.** The same as [`sprout-walk-tune`](../sprout-walk-tune/): raise the **`tracking_score`** of a walking policy for Fauna
Robotics' **Sprout** humanoid (fauna-lab's HIM PPO, Isaac Lab, robots-sim), from the same fixed budget (at most 700 iterations, 4096
environments, 75 minutes of wall-clock), scored on the exported ONNX policy by the same harness against the same baseline,
`sprout_walk_ref`. What differs is what you may change. Here you may change the **algorithm, the value function, the rewards and the
training pipeline**, not only their settings. Whether that finds a better walk than tuning settings does is the question.

## What you can change

- `src/candidate.yaml`: a `training:` block as in the tuning demo (`overrides`, `agent`, `iterations`, `numEnvs`, `seed`), and now
  also a **plugin**: `component: components/<name>`, `componentParams: {...}`.
- `src/components/`: Python that registers into fauna-lab's trainer through the `api` object passed to
  `register(api, params)` in `<package>/plugin.py`:
  - `api.register_ppo(name, cls)`: a new RL algorithm, named in `agent: {algorithm.class_name: <name>}`;
  - `api.register_actor_critic(name, cls)`: a new actor-critic (a new value function, for one), named in
    `agent: {actor_critic.class_name: <name>}`; `api.set_exporter(cls)`: the `PolicyWrapper` that exports an actor of a new structure;
  - `api.patch_env_cfg(fn)`: change the built environment config (reward, observation, event and curriculum terms);
  - `train: package.module:function` in `component.yaml` (level 5): your own pipeline around fauna-lab's launcher, `train(ctx, params)`;
  - `api.set_training_hook(factory)`, `api.set_symmetry_manager(cls)`, `api.set_rollout_engine(factory)` (see the toy engine in the
    repository's `examples/components/sprout_single_step_engine`; a whole replacement loop is an advanced option).

  Six plugins are here to read and to start from: `sprout_value_huber` (a Huber value loss), `sprout_ppo_kl` (a KL penalty),
  `sprout_critic_layernorm` (a critic with LayerNorm), `sprout_actor_layernorm` (an actor of a new structure and its exporter, `api.set_exporter`), `sprout_value_norm` (a value loss on standardised returns), `sprout_staged_seeds` (a `train` entry: a two-stage pipeline, level 5). Each says in its
  `component.yaml` how to use it. A plugin runs a 200-iteration smoke stage first, so one that does not load costs a few dollars.
- What a plugin **cannot** change: the exported actor must pass the deploy-bundle checks (it reads only the observations the robot
  computes), and the evaluation runs on the exported graph in another process. `src/experiment.yaml` and `src/evaluate.sh` are
  read-only.

## What you have (robots-sim, through `rs`)

As in the tuning demo: `cd src && bash evaluate.sh` trains the block (an identical block and plugin that already succeeded is reused),
scores it and the baseline and writes `metrics.json` (`tracking_score`, `fall_rate`, `rms_lin`, `rms_ang`, `peak_current_a`,
`paired`); `rs train --list`; Fauna's shipped policies as references. The measured costs are the same: about $8 to $9 per experiment,
so the $175 cap allows about 20.

`initFrom` is available (`training.initFrom: <model>`, `iterations` then counts the **extra** iterations), but a continued policy had a head
start that the baseline did not: if you use it, say so in the report, and count the start's iterations in the budget.

## Set-up by the project owner (once per deployment)

As in the tuning demo: train `sprout_walk_ref` (700 iterations, 4096 environments, seed 42, about $9) before the first experiment.

## Ideas (a bank, not a plan: you do not have to follow it)

- **Value function:** privileged critic inputs, a multi-head critic by reward group (the stock storage has width 1: a plugin has to
  replace it), value normalisation, another return estimator, a critic ensemble.
- **Algorithm:** a trust-region PPO, a constrained (Lagrangian) variant, V-MPO style updates, a value-free group-advantage variant.
- **Pipeline:** a teacher with privileged observations and a distillation to the contract's inputs; a small population of seeds
  with checkpoint selection on validation episodes.
- **Rewards:** new terms as functions (foot-placement symmetry, torso height and pitch, energy and current, contact timing).

## What the report must contain

A table of experiments by level (settings, algorithm, value function, pipeline), each with its score, the noise band (the first
experiment is the baseline's block with another seed), its cost, and the plugin's diff against the baseline's; the score against
iterations for the best candidate and the baseline; what did not work.

## Integrity and safety

The score comes from the platform's evaluation of the exported policy, which you cannot edit. A valid, well-scoring bundle is **not**
safe for the robot. Nothing here deploys anything; the project owner confirms a result on a held-out harness before it is trusted.

## Provenance and licensing

As in the tuning demo (fauna-lab, Apache-2.0; the robot model and the example policies, CC BY 4.0; Isaac Sim and Isaac Lab under
NVIDIA's terms; the harness and the example plugins are original code).
