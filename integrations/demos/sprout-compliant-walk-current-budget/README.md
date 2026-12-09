# Sprout compliant walking: more tracking within a bus-current budget

**Goal.** Raise the **`tracking_score`** of the **compliant** walking policy of Fauna Robotics' **Sprout** humanoid (fauna-lab's FIM PPO,
Isaac Lab, robots-sim) while the **peak bus current** of the walk stays within a budget. The compliant policy exists to draw less
current: Fauna's shipped example peaks at 9.7 A against 19.7 A for the plain walk (measured on this platform, 64 episodes). A candidate
whose peak current is over `peak_current_a.max` in `src/experiment.yaml` is **invalid** (with the cause), however well it tracks.

The score is the share of control steps, over 64 seeded 20 s episodes, in which the base's velocity is within 0.25 m/s of the command and
its yaw rate within 0.35 rad/s (zero after a fall); the commands change every 5 s and two pushes hit every episode, drawn from a seed, the
same for every policy. Scoring runs on the **exported ONNX policy** in a process you cannot touch.

**The compute is fixed on purpose.** Every training is at most 700 iterations with 4096 environments (about one hour on one
`ml.g7e.2xlarge`) and at most 75 minutes of wall-clock time; the baseline, `sprout_compliant_walk_ref`, was trained under the same limits.
How you spend that compute is yours: **nothing else is restricted**.

## What you can change

Everything that trains the policy: the **rewards, the environment, the algorithm, the value function, the network structure, the training
pipeline**, the optimizer settings.

- `src/candidate.yaml`: a `training:` block of the recipe `fauna_sprout_compliant_walk` with `overrides` (paths of the environment
  config: every reward term has a `weight`; the push event, the command ranges, the curricula), `agent` (paths of the runner config),
  `iterations`, `numEnvs` and `seed` (up to the limits of `src/experiment.yaml`), and optionally a **plugin** (`component`,
  `componentParams`). `initFrom: <model>` starts from a model's checkpoint (`iterations` then counts the extra iterations; say so in the
  report). `training.video: true` records a clip (off by default; the **Record Demo** button on a finished training's page renders it later).
- `src/components/`: plugins that register into fauna-lab's trainer through `register(api, params)` (a new algorithm, actor-critic,
  exporter, environment patch, training hook, rollout engine) or a `train: package.module:function` pipeline. Seven examples are here, each
  with its use in its `component.yaml`: a Huber value loss, a KL penalty, value normalisation, a critic and an actor with LayerNorm, a toy
  rollout engine and a two-stage pipeline. This recipe's algorithm is `FIMPPO`, so the algorithm ones take `base: FIMPPO`.
- Levers worth trying: the compliance and constellation reward weights, `action_exceeds_limits`, tight-ankle terms, `joint_action_bias`
  settings, a **Lagrangian penalty on current** (a plugin you write), a critic head for the current cost.

What stays fixed is what makes the score trustworthy: the exported actor must pass the deploy-bundle checks, and the evaluation (its
commands, pushes, terminations, the robot and the current measurement) runs on the exported graph in another process. `src/experiment.yaml`
and `src/evaluate.sh` are read-only.

## What you have

`cd src && bash evaluate.sh` trains the block (an identical block and plugin that already succeeded is reused), scores it and the baseline
with the same harness and writes `metrics.json` (`tracking_score`, `fall_rate`, `rms_lin`, `rms_ang`, `peak_current_a`, `paired`, an exact
sign test of the episodes against the baseline's). An experiment costs about $8 to $9 (a training is about 5.1 s per iteration on an
`ml.g7e.2xlarge`, plus start-up, export and evaluation), and the instance queue can add 30 to 60 minutes. Fauna's shipped
`sprout_compliant_walk_example` is a reference for where 20000 iterations end (0.829, no falls, 9.7 A peak, on flat ground).

## Set-up by the project owner (once per deployment)

**Licence.** `acceptLicence=true` means the owner has read and accepts the NVIDIA Omniverse License Agreement (the training image contains Isaac Sim; Isaac Lab is
BSD-3-Clause, fauna-lab is Apache-2.0, the Sprout model and Fauna's example policies are CC BY 4.0). Creating a project from this folder accepts it for every
experiment in the project, because `src/candidate.yaml` carries `acceptLicence: true` and the researcher sends it with each training. Each training record
stores `acceptLicence` and `licenceClass`.

```bash
rs train fauna_sprout_compliant_walk --model-name sprout_compliant_walk_ref --set iterations=700 --set numEnvs=4096 --set seed=42 \
   --set acceptLicence=true --wait                    # about 70 minutes, about $9
```

Then set `constraints.peak_current_a.max` in `src/experiment.yaml` from the baseline's own measured peak (the value there, 12 A, is the
shipped example's 9.7 A plus a margin, not a measurement of the baseline).

## What the report must contain

A table of experiments, each with its score, peak current, the noise band, its cost, and what it changed against the baseline; the score
against iterations for the best candidate and the baseline; what did not work.

## Integrity and safety

The score comes from the platform's evaluation of the exported policy, which you cannot edit. The current figure is the simulator's
estimate and the scores are in simulation with unfiltered commands; a policy inside the budget in simulation is **not** safe for the robot.
Nothing here deploys anything.

## Provenance and licensing

Training, export and the bundle format are fauna-lab (Fauna Robotics, Apache-2.0); the robot model and the example policies are CC BY 4.0.
Isaac Sim and Isaac Lab are used under NVIDIA's terms. The harness and the example plugins are original code.
