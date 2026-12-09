# Sprout walking: find the best walking policy for a fixed training budget

**Goal.** Raise the **`tracking_score`** of a walking policy for Fauna Robotics' **Sprout** humanoid, trained with fauna-lab's HIM PPO in
Isaac Lab on robots-sim. The score is the share of control steps, over 64 seeded 20 s episodes, in which the base's velocity is within
0.25 m/s of the command and its yaw rate within 0.35 rad/s (zero after a fall): 0 to 1, higher is better. The commands change every 5 s
and two pushes hit every episode; both are drawn from a seed, the same for every policy. Scoring runs on the **exported ONNX policy**,
through the robot's runtime contract, in a process you cannot touch.

**The compute is fixed on purpose.** Every training is at most 700 iterations with 4096 environments (about one hour on one
`ml.g7e.2xlarge`) and at most 75 minutes of wall-clock time: the platform cuts a longer one and exports its newest checkpoint. Without a
fixed budget the winning idea would be "train longer". The baseline, `sprout_walk_ref`, was trained under the same limits. How you spend
that compute is yours: **nothing else is restricted**.

## What you can change

Everything that trains the policy: the **rewards, the environment, the algorithm, the value function, the network structure, the training
pipeline**, the optimizer settings.

- `src/candidate.yaml`: a `training:` block of the recipe `fauna_sprout_walk` with `overrides` (paths of the environment config: every
  reward term has a `weight`; the push event, the command ranges, the command-magnitude curriculum), `agent` (paths of the runner config:
  learning rate, entropy, discount, GAE lambda, clip, KL target, epochs, symmetry, optimizer, network sizes), `iterations`, `numEnvs`
  and `seed` (up to the limits of `src/experiment.yaml`), and optionally a **plugin**: `component: components/<name>`,
  `componentParams: {...}`. `initFrom: <model>` starts from a model's checkpoint (`iterations` then counts the extra iterations; say so in
  the report, because the baseline had no head start).
- `src/components/`: Python that registers into fauna-lab's trainer through the `api` object passed to `register(api, params)` in
  `<package>/plugin.py`:
  - `api.register_ppo(name, cls)`: a new RL algorithm, named in `agent: {algorithm.class_name: <name>}`;
  - `api.register_actor_critic(name, cls)`: a new actor-critic (a new value function, for one), named in
    `agent: {actor_critic.class_name: <name>}`; `api.set_exporter(cls)`: the `PolicyWrapper` that exports an actor of a new structure;
  - `api.patch_env_cfg(fn)`: change the built environment config (reward, observation, event and curriculum terms);
  - `api.set_training_hook(factory)`, `api.set_symmetry_manager(cls)`, `api.set_rollout_engine(factory)` (a whole replacement loop: the
    toy engine below shows the interface, including the reward buffers the runner's logging needs);
  - `train: package.module:function` in `component.yaml`: your own pipeline around fauna-lab's launcher, `train(ctx, params)` (stages,
    seed populations, distillation).

  Seven plugins are here to read and to start from; each says in its `component.yaml` how to use it: `sprout_value_huber` (a Huber
  value loss), `sprout_ppo_kl` (a KL penalty), `sprout_value_norm` (a value loss on standardised returns), `sprout_critic_layernorm` (a
  critic with LayerNorm), `sprout_actor_layernorm` (an actor of a new structure and its exporter), `sprout_single_step_engine` (a toy
  replacement rollout loop) and `sprout_staged_seeds` (a `train` entry: a two-stage pipeline). The algorithm ones take a `base`
  parameter (`HIMPPO` for the walk recipe, `FIMPPO` for the compliant one). A plugin runs a 200-iteration smoke stage first, so one that
  does not load costs a few dollars.
- `training.video: true` records one clip of the trained policy walking. It is off by default; the **Record Demo** button on a finished
  training's page renders it later, on demand.

What stays fixed is what makes the score trustworthy: the exported actor must pass the deploy-bundle checks (it reads only the
observations the robot computes), and the evaluation (its commands, pushes, terminations and the robot) runs on the exported graph in
another process. `src/experiment.yaml` and `src/evaluate.sh` are read-only.

## What you have (robots-sim, through `rs`)

- `cd src && bash evaluate.sh`: trains the block (an identical block and plugin that already succeeded is reused), scores it and the
  baseline with the same harness, writes `metrics.json`: `tracking_score` with its interval, `fall_rate`, `rms_lin`, `rms_ang`,
  `peak_current_a`, and `paired` (an exact sign test of the episodes against the baseline's).
- `rs train --list` shows the recipes and their allowed override paths; `rs get /v1/catalog/models` lists the Sprout models, including
  Fauna's two shipped example policies (`sprout_walk_example`, `sprout_compliant_walk_example`), trained for 20000 iterations, 28 times
  the budget here: they show where a long training ends, not what 700 iterations can.
- Each training job's page shows its reward curve and the evaluation.

**Measured costs (`ml.g7e.2xlarge`, $7.31/h):** about 5.1 s per iteration at 4096 environments (700 iterations is about 60 minutes), about
10 more minutes for the start-up, the export and the evaluation. An experiment costs about $8 to $9, so the $500 project budget allows
about 20 experiments if the researcher's own cost is about $300. The instance queue can add 30 to 60 minutes before a training starts.

## Set-up by the project owner (once per deployment)

**Licence.** `acceptLicence=true` means the owner has read and accepts the NVIDIA Omniverse License Agreement (the training image contains Isaac Sim; Isaac Lab is
BSD-3-Clause, fauna-lab is Apache-2.0, the Sprout model and Fauna's example policies are CC BY 4.0). Creating a project from this folder accepts it for every
experiment in the project, because `src/candidate.yaml` carries `acceptLicence: true` and the researcher sends it with each training. Each training record
stores `acceptLicence` and `licenceClass`.

The baseline is a model of the deployment, not a file of this project. Train it under the project's limits and wait for it:

```bash
rs train fauna_sprout_walk --model-name sprout_walk_ref --set iterations=700 --set numEnvs=4096 --set seed=42 \
   --set acceptLicence=true --wait                    # about 70 minutes, about $9
rs get /v1/trainings                                    # its evaluation is on the job's page
```

Fauna's two shipped policies are optional references: `rs train fauna_sprout_walk_example --model-name sprout_walk_example
--set acceptLicence=true --wait` (and `fauna_sprout_compliant_walk_example`). Each exports the checkpoint that ships with fauna-lab and
scores it (a few minutes, about $1).

## Measured at the start

| | `tracking_score` (95% interval) | Falls | Peak current | Cost | Time |
|---|---|---|---|---|---|
| Baseline `sprout_walk_ref` (700 iterations, seed 42) | 0.295 (±0.044) | 0 | 19.7 A | $9.24 | 62 min of training |
| The baseline's own block with seed 43 | 0.299 (±0.044) | 0 | 19.7 A | $9.34 | 79 min for the experiment |

The second row differs from the first only in the seed: +0.005, and the paired sign test over the 61 episodes that did not tie gives
p = 0.44. A difference of this size is noise. The two intervals are each about ±0.044, so a gain much smaller than 0.05 on one
experiment is not distinguishable from another seed; one repeat measures the difference of two draws, not the spread of many, so treat
0.05 as a rough floor until more seeds are run. Fauna's 20000-iteration policies score 0.878 and 0.829 on the same episodes (flat
ground), with a very different budget.

## Ideas (a bank, not a plan: you do not have to follow it)

- **Measure the noise first:** the baseline's block with another seed.
- **Rewards and curricula:** the weights of foot clearance, feet slide, the tracking and smoothness terms; the push and command curricula
  (`events.push_robot.*`, `curriculum.command_magnitude.params.final_step`); new terms as functions (foot-placement symmetry, torso height
  and pitch, energy and current, contact timing).
- **Optimization:** learning rate, entropy, GAE lambda, epochs and minibatches, `num_steps_per_env`, symmetry, `adamw`, network and
  estimator sizes.
- **Value function:** privileged critic inputs, a multi-head critic by reward group (the stock storage has width 1: a plugin has to
  replace it), value normalisation, another return estimator, a critic ensemble.
- **Algorithm:** a trust-region PPO, a constrained (Lagrangian) variant, V-MPO style updates, a value-free group-advantage variant.
- **Pipeline:** a teacher with privileged observations and a distillation to the contract's inputs; a small population of seeds with
  checkpoint selection on validation episodes.

## What the report must contain

A table of experiments, each with its score, the noise band, its cost, and what it changed against the baseline (settings, rewards,
algorithm, value function, pipeline; a plugin's diff); the score against iterations for the best candidate and the baseline; what did not
work.

## Integrity and safety

The score comes from the platform's evaluation of the exported policy, which you cannot edit. A valid, well-scoring bundle is **not**
safe for the robot, and the scores are in simulation with unfiltered commands (the robot filters them). Nothing here deploys anything; the
project owner confirms a result on a held-out harness before it is trusted.

## Provenance and licensing

Training, export and the bundle format are fauna-lab (Fauna Robotics, Apache-2.0); the robot model and the example policies are CC BY 4.0.
Isaac Sim and Isaac Lab are used under NVIDIA's terms. The harness and the example plugins are original code.
