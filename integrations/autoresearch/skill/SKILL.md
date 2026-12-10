---
name: robots-sim
description: Use robots-sim (the rs command) to evaluate robot policies in simulation, record, import and mix LeRobot datasets, import Hugging Face checkpoints, fine-tune models and train Sprout humanoid walking policies. Read before designing or running any robots-sim experiment, and before any rs call that spends money.
---

# robots-sim

robots-sim runs robot policies on seeded episodes in a simulator, Isaac Sim or MuJoCo, and scores them from the
simulator's ground truth, which no policy can see. For a Sprout walking policy it trains with reinforcement learning and scores
the exported policy on seeded episodes the candidate cannot change. You reach it only through `rs`, signed in as this project's own
robots-sim user (`$ROBOTS_SIM_USER`); the sign-in is automatic. You have no AWS rights on robots-sim itself.

**Which engine?** The project's `experiment.yaml` says. It applies to the baseline and the candidate alike, and you cannot
change it (the harness is read-only). **Read the one file for your engine, and only that one**; the rest of this file is
the same for all of them.

| `engine:` in `experiment.yaml` | Read | What it is |
|---|---|---|
| `isaac` (also when the key is absent) | [references/isaac-sim.md](references/isaac-sim.md) | an arm policy on PickOrange in NVIDIA Isaac Sim: the reference simulator, slow and dearer |
| `mujoco` | [references/mujoco.md](references/mujoco.md) | the same task in MuJoCo: fast and cheap, with a privileged expert, DART and DAgger |
| `fauna` | [references/fauna.md](references/fauna.md) | training a Sprout humanoid's walking policy with fauna-lab and scoring the exported policy |

## Rules

- **The score comes from `evaluate.sh`** (`rs experiment run`), never from a number you compute. Do not edit the
  read-only harness (`experiment.yaml`, `evaluate.sh`).
- **Every call that spends money returns an estimate** (`estimate.usd`) when it is accepted and a cost when it
  finishes. They count against this project's budget: the platform polls `rs costs --json` and adds your finished
  and running calls to the project's spend. When the budget is spent, your robots-sim user is disabled and every
  further call fails with 401: stop and write up.
- Check the estimate before you start something expensive. `rs costs` lists your calls; `rs cancel --mine` stops
  everything of yours that is still running.
- A robots-sim job can take minutes (an evaluation) to hours (a training). Waiting is normal: `rs` prints progress
  while it waits; silence between progress lines is not a hang.
- Never print, log or commit the password or a token.

## What you can do

| Goal | Command | Typical cost and time |
|---|---|---|
| Score the candidate against the baseline | `cd src && bash evaluate.sh` (runs `rs experiment run`) | per engine, see its file; the baseline is scored once and reused |
| List robots, scenes, tasks, control stacks, models | `rs get /v1/catalog`, `rs get /v1/catalog/models` | free |
| Add a Hugging Face LeRobot checkpoint as a model | `rs model import --hub owner/name [--revision R] --robot so101 --name my_model --wait` | about $0.01, 1-3 min |
| Try a policy from a folder | write `src/components/<name>/` (`component.yaml` + code), then `rs push src/components/<name>` | free (the run costs) |
| Record demonstrations | a run with `"recordDataset": true`: MuJoCo, a privileged expert component; Isaac Sim, a policy's own rollouts (see the engine file) | see the engine file |
| Make a dataset from runs | `rs dataset --runs <runId> [--only-success] --wait` | cents |
| Import a Hugging Face dataset | `rs dataset --hub owner/name --wait` | cents |
| Mix datasets | `rs dataset --mix <id> <id>:20 --name mix_x --wait` (the second gives its first 20 episodes) | cents |
| Fine-tune a model | a `training:` block in `src/candidate.yaml` (evaluated by `evaluate.sh`), or `rs train smolvla_base --dataset <id> --model-name m --set initFrom=<model> --set acceptLicence=true` | a few dollars, 1-3 h |
| One run outside the experiment | `rs post /v1/runs '{...}'`, then `rs watch <runId>` | as an evaluation |

`rs train --list` shows the training recipes. `rs get /v1/datasets` and `rs get /v1/trainings` list this project's own datasets
and trainings, those the deployment's people made (the baselines, the shipped examples) and what those were made from. Other projects' work is not visible to
this project: it is isolated on purpose, so a result is this project's alone.

## The candidate (`src/candidate.yaml`)

```yaml
model: smolvla_pickorange_15k          # a catalog model, one you imported, or one you trained
controller: smolvla                    # the control stack that runs it (default: the training's)
inference: {action_steps: 50, instruction: "Grab orange and place into plate"}
params: {}                             # other run parameters
training:                              # optional: train first; evaluate.sh then scores the trained model
  recipe: smolvla_base                 # rs train --list
  initFrom: smolvla_pickorange_15k     # fine-tune this checkpoint instead of the recipe's base
  dataset: {mix: [{dataset: <id>}, {dataset: <id>, episodes: 20}]}   # or a dataset id
  steps: 5000
  acceptLicence: true
```

A training block is cached by its content once it has succeeded: running the same block again reuses the trained
model. Change the block (steps, data, base) to train a new one. A failed training is reported as the candidate's
failure with its reason, and is not kept: the same block trains again next time (and costs again).

## Running long jobs from your shell

A training takes 1-3 hours and an evaluation 15-40 minutes on MuJoCo, 1-2 hours on Isaac Sim. A command of your shell is ended at the limit in
`$BASH_MAX_TIMEOUT_MS` (milliseconds; the limit is configured per deployment, check it with
`echo $((BASH_MAX_TIMEOUT_MS/60000))`). `evaluate.sh` reads it and waits for the training and for the evaluation at
most half of it (minus a margin each); if one is not finished by then it exits with code **76**: *not finished, run
the same command again*. Nothing is lost or paid twice: the training, the mixture and the evaluation suite are kept
and found again by the next call. Loop until the exit code is not 76, or do other work between calls
(`rs experiment train .` only starts or looks at the training and prints where it is; `rs costs` shows what is
running). Ignore the "training time budget" line the harness may add to your instructions: it does not apply to
robots-sim jobs.

To wait for a job you started in the background, do not chain `sleep N; cat file`: the researcher's shell refuses a
`sleep` followed by another command. Use `rs watch <runId>`, or a loop that ends when the job does
(`until <check>; do sleep 30; done`), or look once with `rs costs` / `rs get /v1/runs/<runId>` and do other work.

## What the score measures (the simulator engines)

`metrics.json` carries the metric of `experiment.yaml` (here `items_placed`: the mean number of oranges on the plate
at the end of an episode, 0 to 3) and, next to it, `success_rate` (all three placed and the arm at rest),
`paired_items` (the mean difference to the baseline per episode, with an exact sign test: use its `pSign`, not the
interval of two means) and `baseline_cached`. Success needs all three oranges, so it can stay at 0 while the policy
learns: items placed is the signal to follow. A smaller difference than the noise (`ci95`) is not a result.

Every episode, on either engine, keeps a rollout video, a trace and its verdict: `rs get /v1/runs/<runId>` lists the
episodes, and each has `artifacts` (S3 keys: `camera.mp4`, `trace.jsonl`, `verdict.json`); read the verdict's
`endReason` (`success`, `timeout`, and on MuJoCo `stalled`) and `items` to see what failed (grasp, carry, release
or return).

Run parameters in `experiment.yaml: params` apply to both sides. `EPISODE_TIMEOUT_SCALE` (both engines) shortens every
episode's timeout (the scorer uses the shortened one), so a failing episode costs less. Other parameters are
engine-specific (the engine file).

## When something fails

- `401 ... refused`: the robots-sim user is disabled (budget spent) or its password is unreadable: stop.
- `400`: the request is wrong; the message says why (fix the candidate, not the harness).
- `409`: a name is taken (models, datasets): choose another.
- Exit code 76 from `evaluate.sh`: the training or the evaluation is still running (see "Running long jobs"). Run it
  again.
- Exit code 75 from `evaluate.sh`: an infrastructure failure after retries, not a score of zero. Run it again on the
  same commit: it resumes the suite it already started (no new runs, no new cost) and writes the score when the
  suite finishes.
- A dataset whose training fails with LeRobot's `FrameTimestampError` was exported before the converter kept long
  videos on exact frame times: make a repaired copy with `rs dataset --mix <id> --name <new>` and train on that.
