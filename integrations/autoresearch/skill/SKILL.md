---
name: robots-sim
description: Use robots-sim (the rs command) to evaluate robot policies in simulation, record, import and mix LeRobot datasets, import Hugging Face checkpoints and fine-tune models. Read before designing or running any robots-sim experiment, and before any rs call that spends money.
---

# robots-sim

robots-sim runs robot policies on seeded episodes in Isaac Sim or MuJoCo and scores them from the simulator's
ground truth, which no policy can see. You reach it only through `rs`, signed in as this project's own robots-sim
user (`$ROBOTS_SIM_USER`); the sign-in is automatic. You have no AWS rights on robots-sim itself.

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
| Score the candidate against the baseline | `cd src && bash evaluate.sh` (runs `rs experiment run`) | MuJoCo: $0.3-1, 15-40 min; the baseline is scored once and reused |
| List robots, scenes, tasks, control stacks, models | `rs get /v1/catalog`, `rs get /v1/catalog/models` | free |
| Add a Hugging Face LeRobot checkpoint as a model | `rs model import --hub owner/name [--revision R] --robot so101 --name my_model --wait` | about $0.01, 1-3 min |
| Try a policy from a folder | write `src/components/<name>/` (`component.yaml` + code), then `rs push src/components/<name>` | free (the run costs) |
| Record demonstrations | a MuJoCo run of a privileged expert component with `"recordDataset": true` (see below) | about $0.6 per hour on a GPU host |
| Make a dataset from runs | `rs dataset --runs <runId> [--only-success] --wait` | cents |
| Import a Hugging Face dataset | `rs dataset --hub owner/name --wait` | cents |
| Mix datasets | `rs dataset --mix <id> <id>:20 --name mix_x --wait` (the second gives its first 20 episodes) | cents |
| Fine-tune a model | a `training:` block in `src/candidate.yaml` (evaluated by `evaluate.sh`), or `rs train smolvla_base --dataset <id> --model-name m --set initFrom=<model> --set acceptLicence=true` | a few dollars, 1-3 h |
| One run outside the experiment | `rs post /v1/runs '{...}'`, then `rs watch <runId>` | as an evaluation |

`rs train --list` shows the training recipes. `rs get /v1/datasets` and `rs get /v1/trainings` list what exists.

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

A training takes 1-3 hours and an evaluation up to 40 minutes. A command of your shell is ended at the limit in
`$BASH_MAX_TIMEOUT_MS` (milliseconds; the limit is configured per deployment, check it with
`echo $((BASH_MAX_TIMEOUT_MS/60000))`). `evaluate.sh` reads it and waits for the training and for the evaluation at
most half of it (minus a margin each); if one is not finished by then it exits with code **76**: *not finished, run
the same command again*. Nothing is lost or paid twice: the training, the mixture and the evaluation suite are kept
and found again by the next call. Loop until the exit code is not 76, or do other work between calls
(`rs experiment train .` only starts or looks at the training and prints where it is; `rs costs` shows what is
running). Ignore the "training time budget" line the harness may add to your instructions: it does not apply to
robots-sim jobs.

## What the score measures

`metrics.json` carries the metric of `experiment.yaml` (here `items_placed`: the mean number of oranges on the plate
at the end of an episode, 0 to 3) and, next to it, `success_rate` (all three placed and the arm at rest),
`paired_items` (the mean difference to the baseline per episode, with an exact sign test: use its `pSign`, not the
interval of two means) and `baseline_cached`. Success needs all three oranges, so it can stay at 0 while the policy
learns: items placed is the signal to follow. A smaller difference than the noise (`ci95`) is not a result.

Every MuJoCo episode keeps a rollout video, a trace and its verdict: `rs get /v1/runs/<runId>` lists the episodes,
and each has `artifacts` (S3 keys: `camera.mp4`, `trace.jsonl`, `verdict.json`); read the verdict's `endReason`
(`success`, `timeout`, `stalled`) and `items` to see what failed (grasp, carry, release or return).

Run parameters in `experiment.yaml: params` apply to both sides. `EPISODE_TIMEOUT_SCALE` shortens every episode's
timeout (the scorer uses the shortened one) and `STALL_STOP_S` ends an episode that has not moved for that long:
failing episodes then cost seconds instead of 2 minutes.

## MuJoCo engine

- `params.ENGINE=mujoco` runs a run in MuJoCo instead of Isaac Sim. A LeRobot checkpoint and a recording run on a GPU
  host (one T4; SmolVLA infers in about 0.5 s); `ENGINE_HOST=cpu` keeps a run without a GPU (much slower for a VLA).
- PickOrange in MuJoCo (`scene: leisaac_kitchen_orange`, `task: pick_orange`) has the robot's front and wrist
  cameras; its images do not look like LeIsaac's Isaac Sim kitchen, so checkpoints trained on Isaac data score low
  there until they see MuJoCo data.
- The scripted expert `pick_place_expert` reads the true object poses (`privileged: true`, MuJoCo only). Record it:

  ```bash
  rs push src/components/pick_place_expert        # prints the bundle id
  rs post /v1/runs '{"robot":"so101","scene":"leisaac_kitchen_orange","task":"pick_orange","episodes":20,"seed":7,
    "component":{"bundle":"<bundle>"},"params":{"ENGINE":"mujoco"},"recordDataset":true}'
  rs watch <runId> ; rs dataset --runs <runId> --only-success --wait
  ```

  Use seeds other than the experiment's (`experiment.yaml: seeds`), so the training data does not contain the
  evaluation episodes.
- **Data that teaches recovery.** A policy trained only on clean expert paths fails the first time it drifts off them.
  Component params (`"component":{"bundle":"<bundle>","params":{...}}`): `noise_deg: 2` makes the expert execute its
  transit moves with joint noise while recording the clean plan as the label (DART; the grasp and release stay
  clean). Measured on seed 7: the clean expert places 2.7 of 3 oranges per episode, 2.2 with `noise_deg: 2`, 1.8
  with 3. **DAgger:** add `"model":"<a LeRobot model>"` to the same run: the model drives, the expert relabels every visited state (`beta` = share of 1 s segments the expert
  drives; `closed_loop: true` for the expert to work from the measured state). Train the next model on the union.
- `params.VISUAL_RANDOMISATION` 1 or 2 (run params and training-data runs): random lighting, colour and camera jitter
  per episode. Record the training data with it, so the policy sees more than one rendering.
- The task `pick_one_orange` (one orange, 60 s) is a curriculum: train on it, then on `pick_orange`.
- Training knobs in the `training:` block (validated per recipe; `rs train --list`): `learningRate`, `weightDecay`,
  `imageAugmentation: true`, `freezeVisionEncoder` (SmolVLA), `chunkSize`, `seed`.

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
