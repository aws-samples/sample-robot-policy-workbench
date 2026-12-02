---
name: robots-sim
description: Use robots-sim (the rs command) to evaluate robot policies in simulation, record, import and mix LeRobot datasets, import Hugging Face checkpoints and fine-tune models. Read before designing or running any robots-sim experiment, and before any rs call that spends money.
---

# robots-sim

robots-sim runs robot policies on seeded episodes in a simulator, Isaac Sim or MuJoCo, and scores them from the
simulator's ground truth, which no policy can see. You reach it only through `rs`, signed in as this project's own
robots-sim user (`$ROBOTS_SIM_USER`); the sign-in is automatic. You have no AWS rights on robots-sim itself.

**Which simulator?** The project's `experiment.yaml` says: `engine: isaac` (the default when the key is absent) or
`engine: mujoco`. It applies to the baseline and the candidate alike, and you cannot change it (the harness is
read-only). Read "Isaac Sim engine" or "MuJoCo engine" below for the one your project uses; ignore the other. The
rest of this skill is the same for both.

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
| Score the candidate against the baseline | `cd src && bash evaluate.sh` (runs `rs experiment run`) | per engine, see its section; the baseline is scored once and reused |
| List robots, scenes, tasks, control stacks, models | `rs get /v1/catalog`, `rs get /v1/catalog/models` | free |
| Add a Hugging Face LeRobot checkpoint as a model | `rs model import --hub owner/name [--revision R] --robot so101 --name my_model --wait` | about $0.01, 1-3 min |
| Try a policy from a folder | write `src/components/<name>/` (`component.yaml` + code), then `rs push src/components/<name>` | free (the run costs) |
| Record demonstrations | a run with `"recordDataset": true`: MuJoCo, a privileged expert component; Isaac Sim, a policy's own rollouts (see the engine sections) | see the engine sections |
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

## What the score measures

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
engine-specific (below).

## Isaac Sim engine (`engine: isaac`)

Read this section only when `experiment.yaml` has no `engine` key or says `engine: isaac`.

- Isaac Sim is the reference simulator: PhysX physics and RTX cameras, the scene as LeIsaac authored it. A catalog
  model trained on LeIsaac's data meets the images it was trained on.
- **Slow and dearer than MuJoCo.** A run starts a GPU simulation host (about 15 minutes to the first episode, cold)
  and the simulation runs at 0.4x real time on a T4: a 120 s episode takes about 5 minutes, so an evaluation of 20
  episodes takes 1-2 hours and costs a few dollars. Read `estimate.usd` before you start a run, and do not repeat an
  evaluation to check a hunch: the baseline is cached, the candidate is not.
- **No privileged components.** A component that reads the world's true object poses (`privileged: true`) is refused
  on Isaac Sim. The scripted `pick_place_expert` does not run here: there is no scripted expert, DART or DAgger.
  A component of your own can still drive the arm from its cameras and joints.
- **Where training data comes from:**
  - The published LeIsaac teleoperation demonstrations and other Hugging Face LeRobot datasets:
    `rs dataset --hub owner/name --wait` (`rs get /v1/datasets` lists what exists).
  - **The policy's own successful episodes.** Run a model on Isaac Sim with recording, keep what succeeded, train on it
    (rejection-sampling fine-tuning):

    ```bash
    rs post /v1/runs '{"robot":"so101","scene":"leisaac_kitchen_orange","task":"pick_orange","episodes":20,"seed":7,
      "controller":"smolvla","model":"<model>","recordDataset":true}'
    rs watch <runId> ; rs dataset --runs <runId> --only-success --wait
    ```

    Use seeds other than the experiment's (`experiment.yaml: seeds`), so the training data does not contain the
    evaluation episodes. A recording costs the same as an evaluation of that many episodes.
  - Mixtures of the above (`rs dataset --mix`): the demonstrations plus the successes, weighted by episode counts.
- **Parameters.** `EPISODE_TIMEOUT_SCALE` shortens the episodes (the cheapest way to cut a run's cost: a policy that
  has not finished in a fraction of the time rarely does). `RANDOMISATION` 1 or 2 varies object poses, lights and
  camera poses per episode, seeded. `LOCKSTEP` makes the simulation wait for the policy, so an episode does not depend
  on the inference latency. `STALL_STOP_S`, `VISUAL_RANDOMISATION` and `ENGINE_HOST` are MuJoCo only and are refused.
- The task `pick_one_orange` is built for MuJoCo (one orange in the scene). On Isaac Sim the other two oranges stay
  on the counter, so it is not the curriculum step it is there.
- Training knobs in the `training:` block are the same as on MuJoCo (validated per recipe; `rs train --list`).

## MuJoCo engine (`engine: mujoco`)

Read this section only when `experiment.yaml` says `engine: mujoco`.

- Runs of this project are MuJoCo runs (`params.ENGINE=mujoco`; add it to every run you post yourself). A LeRobot checkpoint and a recording run on a GPU
  host (one T4; SmolVLA infers in about 0.5 s); `ENGINE_HOST=cpu` keeps a run without a GPU (much slower for a VLA).
- Cost and time: an evaluation is about $0.3-1 and 15-40 min; the host starts in about 2 minutes.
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
- `params.STALL_STOP_S` (3-120) ends an episode that has not moved for that many simulated seconds: a stuck policy
  costs seconds instead of the whole timeout.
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
