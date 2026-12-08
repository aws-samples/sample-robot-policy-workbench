# Sprout walking: improve a velocity-tracking policy from a fixed training budget

**Goal.** Raise the **`tracking_score`** of a walking policy for Fauna Robotics' **Sprout** humanoid, trained with
fauna-lab's HIM PPO in Isaac Lab on robots-sim. The score is the share of control steps, over 64 seeded 20 s episodes, in
which the base's velocity is within 0.25 m/s of the command and its yaw rate within 0.35 rad/s (zero after a fall): 0 to 1,
higher is better. The commands change every 5 s and two pushes hit every episode; both are drawn from a seed, the same for
every policy. Scoring runs on the **exported ONNX policy**, through the robot's runtime contract.

**The budget is fixed on purpose.** Every training is at most 700 iterations with 4096 environments (about one hour on one
`ml.g7e.2xlarge`) and at most 75 minutes of wall-clock time: the platform cuts a longer one and exports its newest checkpoint. Without a fixed budget the winning idea would be "train longer". The baseline, `sprout_walk_ref`, was
trained under the same limits.

## What you can change

`src/candidate.yaml` only: a `training:` block of the recipe `fauna_sprout_walk` with

- `overrides`: paths of the environment config (every reward term has a `weight`; the push event, the training command
  ranges, the command-magnitude curriculum);
- `agent`: paths of the runner config (learning rate, entropy, discount, GAE lambda, clip, KL target, epochs, symmetry,
  optimizer, network sizes);
- `iterations`, `numEnvs`, `seed`, up to the limits of `src/experiment.yaml`.

The platform checks every path and value against an allowlist and refuses a wrong one with the reason. The evaluation, its
commands and pushes, the terminations and the robot are not offered. `src/experiment.yaml` and `src/evaluate.sh` are
read-only.

## What you have (robots-sim, through `rs`)

- `cd src && bash evaluate.sh`: trains the block (an identical block that already succeeded is reused), scores it and the
  baseline with the same harness, writes `metrics.json`: `tracking_score` with its interval, `fall_rate`, `rms_lin`,
  `rms_ang`, `peak_current_a`, and `paired` (an exact sign test of the episodes against the baseline's).
- `rs train --list` shows the recipe and its allowed override paths; `rs get /v1/catalog/models` lists the Sprout models,
  including Fauna's two shipped example policies (`sprout_walk_example`, `sprout_compliant_walk_example`), which were
  trained for 20000 iterations, 28 times the budget here: they show where a long training ends, not what 700 iterations can.
- Each training job's page shows its reward curve and the evaluation.

**Measured costs (`ml.g7e.2xlarge`, $7.31/h):** about 5.1 s per iteration at 4096 environments (700 iterations
is about 60 minutes), about 10 more minutes for the start-up, the export and the evaluation. An experiment costs about $8 to
$9, so the $175 workbench cap allows about 20 experiments. A 200-iteration run reached a mean training reward of 2.05
from -15.2.

## Set-up by the project owner (once per deployment)

The baseline is a model of the deployment, not a file of this project. Train it under the project's limits and wait for it:

```bash
rs train fauna_sprout_walk --model-name sprout_walk_ref --set iterations=700 --set numEnvs=4096 --set seed=42 \
   --set acceptLicence=true --wait                    # about 70 minutes, about $9
rs get /v1/trainings                                    # its evaluation is on the job's page
```

Fauna's two shipped policies are optional references: `rs train fauna_sprout_walk_example --model-name sprout_walk_example
--set acceptLicence=true --wait` (and `fauna_sprout_compliant_walk_example`). Each exports the checkpoint that ships with fauna-lab
and scores it (a few minutes, about $1).

## Measured at the start (the owner's reference run and the first experiment)

| | `tracking_score` (95% interval) | Falls | Peak current | Cost | Time |
|---|---|---|---|---|---|
| Baseline `sprout_walk_ref` (700 iterations, seed 42) | 0.295 (±0.044) | 0 | 19.7 A | $9.24 | 62 min of training |
| The baseline's own block with seed 43 (the first experiment) | 0.299 (±0.044) | 0 | 19.7 A | $9.34 | 79 min for the experiment |

The second row differs from the first only in the seed: +0.005, and the paired sign test over the 61 episodes that did not tie gives
p = 0.44. A difference of this size is noise. The two intervals are each about ±0.044, so a gain much smaller than 0.05 on one
experiment is not distinguishable from another seed; one repeat measures the difference of two draws, not the spread of many, so
treat 0.05 as a rough floor until more seeds are run. Fauna's 20000-iteration policies score 0.878 and 0.829 on the same episodes
(flat ground), with a very different budget.

## Starting ideas

1. Measure the noise: the first experiment is the baseline's configuration with another seed.
2. Reward weights: foot clearance, feet slide, the tracking terms, the smoothness terms against tracking.
3. The push and command curricula (`events.push_robot.*`, `curriculum.command_magnitude.params.final_step`).
4. Optimization: learning rate, entropy, GAE lambda, number of epochs and minibatches, `num_steps_per_env`.
5. Symmetry (`algorithm.symmetry`, `symmetry_beta`), optimizer (`adamw`), network and estimator sizes.

## Integrity and safety

The score comes from the platform's evaluation of the exported policy, which you cannot edit. A valid, well-scoring bundle
is **not** safe for the robot: policies that walk in simulation can fall or drive their joints hard on hardware. Nothing
here deploys anything; the project owner confirms a result on a held-out harness before it is trusted.

## Provenance and licensing

Training, export and the bundle format are fauna-lab (Fauna Robotics, Apache-2.0); the robot model and the example policies
are CC BY 4.0. Isaac Sim and Isaac Lab are used under NVIDIA's terms. The harness is original code.
