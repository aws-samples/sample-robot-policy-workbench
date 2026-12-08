# Sprout compliant walking: more tracking within a bus-current budget

**Goal.** Raise the **`tracking_score`** of the **compliant** walking policy of Fauna Robotics' **Sprout** humanoid (fauna-lab's FIM PPO,
Isaac Lab, robots-sim) while the **peak bus current** of the walk stays within a budget. The compliant policy exists to draw less
current: Fauna's shipped example peaks at 9.7 A against 19.7 A for the plain walk (measured on this platform, 64 episodes). A candidate
whose peak current is over `peak_current_a.max` in `src/experiment.yaml` is **invalid** (with the cause), however well it tracks.
The score, the harness and the budget of training (at most 700 iterations, 4096 environments, 75 minutes) are those of
[`sprout-walk-tune`](../sprout-walk-tune/); the baseline is `sprout_compliant_walk_ref`.

## What you can change

- `src/candidate.yaml`: a `training:` block of the recipe `fauna_sprout_compliant_walk` (`overrides`, `agent`, `iterations`,
  `numEnvs`, `seed`) and optionally a plugin (`component`, `componentParams`).
- `src/components/`: plugins that register into fauna-lab's trainer (`register(api, params)`), levels 1 to 3 of the search space. The
  recipe's algorithm is `FIMPPO`, so an algorithm plugin extends it with `base: FIMPPO`. Two examples are here: `sprout_value_huber` and
  `sprout_ppo_kl`.
- Levers worth trying: the compliance and constellation reward weights, `action_exceeds_limits`, tight-ankle terms, `joint_action_bias`
  settings, a **Lagrangian penalty on current** (a plugin you write), a critic head for the current cost.

## What you have

As in the tuning demo: `cd src && bash evaluate.sh` writes `metrics.json` (`tracking_score`, `fall_rate`, `rms_lin`, `rms_ang`,
`peak_current_a`, `paired`); Fauna's shipped `sprout_compliant_walk_example` is a reference for where 20000 iterations end (0.829, 0
falls, 9.7 A peak on flat ground).

## Set-up by the project owner (once per deployment)

```bash
rs train fauna_sprout_compliant_walk --model-name sprout_compliant_walk_ref --set iterations=700 --set numEnvs=4096 --set seed=42 \
   --set acceptLicence=true --wait                    # about 70 minutes, about $9
```

Then set `constraints.peak_current_a.max` in `src/experiment.yaml` from the baseline's own measured peak (the value there, 12 A, is the
shipped example's 9.7 A plus a margin, not a measurement of the baseline).

## Integrity and safety

The score comes from the platform's evaluation of the exported policy, which you cannot edit. The current figure is the simulator's
estimate; a policy inside the budget in simulation is **not** safe for the robot. Nothing here deploys anything.

## Provenance and licensing

As in the tuning demo (fauna-lab, Apache-2.0; the robot model and the example policies, CC BY 4.0; Isaac Sim and Isaac Lab under
NVIDIA's terms; the harness and the example plugins are original code).
