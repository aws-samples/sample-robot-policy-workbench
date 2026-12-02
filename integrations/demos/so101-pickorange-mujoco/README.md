# SO-101 PickOrange in MuJoCo: make a vision-language-action policy work in a new simulator

**Goal.** Raise the success rate of a vision-language-action (VLA) policy on PickOrange, in MuJoCo: an SO-101 arm
picks three oranges from a kitchen counter, puts them on a plate, and returns to its rest pose. An episode succeeds
when every orange is within ±0.10 m (x, y) and ±0.07 m (z) of the plate and every joint is within 30° of the rest
pose, before the 120 s timeout. The metric is **`items_placed`**: the mean number of oranges on the plate at the end
of an episode (0 to 3) over 30 seeded episodes, scored by robots-sim from the simulator's ground truth. Higher is
better. Success (all three, arm at rest) is reported next to it, but it hides progress: a policy that places two of
three oranges in every episode has a success rate of 0. In the first run of this demo, items placed went from 0.1 to
0.85 per episode while success stayed at 0 to 1 of 20.

**Why it is hard.** The baseline is `smolvla_pickorange_15k`, a 450M-parameter SmolVLA checkpoint published for
LeIsaac's PickOrange in **Isaac Sim** (`wsagi/SmolVLA-PickOrange`, fine-tuned from `lerobot/smolvla_base` on 60
teleoperated demonstrations, `LightwheelAI/leisaac-pick-orange`). This project runs the same task in **MuJoCo**: same
robot, cameras (front and wrist, 480×640), object positions, randomisation, seeds and success test, but the images
look different (MuJoCo's rendering of a simplified kitchen) and the contacts differ. Measured before this project
started, the checkpoint as released places **0 of 3 oranges in 18 of 18 MuJoCo episodes**. The gap between simulators is
the research question: what makes the policy work here?

## What you can change

- `src/candidate.yaml`: which model runs, how it infers, and optionally how it is trained first (see the
  `robots-sim` skill: `/robots-sim`).
- `src/components/`: policies, data generators and trainers of your own (robots-sim components).

`src/experiment.yaml` and `src/evaluate.sh` are fixed: the baseline, the 30 evaluation episodes (seed 42), the
engine, the shortened episodes (`EPISODE_TIMEOUT_SCALE` 0.75: 90 s; `STALL_STOP_S` 20: an episode that has not moved
for 20 s ends) and the per-experiment limits. The baseline is scored once; later experiments reuse its score.

## What you have (robots-sim, through `rs`)

You are signed in to robots-sim as this project's own user. Read the `/robots-sim` skill before the first call.

- **Evaluate:** `cd src && bash evaluate.sh` scores `candidate.yaml` against the baseline. A training block in
  `candidate.yaml` is trained first (cached once it succeeds: the same block does not train twice). A shell command
  is ended at `BASH_MAX_TIMEOUT_MS`; `evaluate.sh` waits for the training and for the evaluation at most half of it
  (minus a margin) and then returns exit code **76**: run it again until it is not 76 (see Project settings).
- **See what failed:** every episode has a rollout video (front and wrist cameras), a trace and a verdict
  (`rs get /v1/runs/<runId>`, each episode's `artifacts`).
- **Models:** the catalog (`rs get /v1/catalog/models`) has four SmolVLA PickOrange checkpoints (`*_pickorange_*`)
  trained on Isaac data; `rs model import` adds any public LeRobot checkpoint from the Hugging Face Hub.
- **Data:**
  - LeIsaac's 60 Isaac teleoperation demonstrations: `rs dataset --hub LightwheelAI/leisaac-pick-orange`.
  - **MuJoCo demonstrations from a scripted expert** (`src/components/pick_place_expert`): it reads the true object
    poses (MuJoCo only) and succeeded in 12 of 15 recorded episodes in a first measurement. Record it on seeds other
    than 42, export the successes as a dataset, and mix datasets (`rs dataset --mix`).
  - **Data that teaches recovery:** the expert with joint noise and clean labels (DART, `noise_deg`), or **DAgger**:
    the policy drives, the expert relabels what it sees (add `model` to the expert's run).
  - `VISUAL_RANDOMISATION` (lighting, colour, camera jitter) for training data that is not one rendering.
  - The task `pick_one_orange` (one orange, 60 s) as a curriculum step.
- **Training:** fine-tune on SageMaker: `recipe: smolvla_base` with `initFrom: smolvla_pickorange_15k` continues the
  published checkpoint; `smolvla` trains the action expert from the SmolVLM2 backbone; `act` and `diffusion` are
  smaller policies that use no language. `rs train --list` shows them all. Method knobs: `learningRate`,
  `weightDecay`, `imageAugmentation`, `freezeVisionEncoder`, `chunkSize`, `seed`.
- **Inference settings:** `inference.action_steps` (actions executed per predicted chunk; the checkpoint predicts 50)
  and `inference.instruction`.

**Project settings.** The researcher's shell limit `BASH_MAX_TIMEOUT_MS` (and `BASH_DEFAULT_TIMEOUT_MS`) is 4 hours
in the robots-sim extension (`client.env` of its manifest; the platform default is 30 minutes, which makes every
training take several calls). Experiment timeout 300 minutes (one experiment includes a training of up to about 3 hours and
the evaluation); patience 8 (an experiment that improves the score by less than its noise is common here); budget about
$150. The training time budget field is not used by robots-sim jobs. A rerun of `evaluate.sh` on the same commit
resumes the training and the evaluation it already started.

## Costs and time (measured)

| Call | Cost | Wall time |
|---|---|---|
| One evaluation (30 episodes, one side after the first, SmolVLA on a T4 GPU host) | about $0.50 per side | 25–45 min |
| Recording 20 expert episodes in MuJoCo | about $0.15 | 10 min |
| A dataset export or mixture | a few cents | a few minutes |
| Importing a Hub checkpoint (~1 GB) | about $0.01 | 1–3 min |
| Fine-tuning SmolVLA (5–20k steps, ml.g7e.2xlarge) | $3–10 | 1–3 h |

Every call counts against this project's budget. When the budget is spent, your robots-sim user is disabled.

## Starting ideas

1. Measure the noise: the first experiment evaluates the baseline against itself (it caches the baseline's score).
2. Record 40–100 expert episodes in MuJoCo (seeds other than 42), export the successes, and fine-tune
   `smolvla_pickorange_15k` on them (`smolvla_base` + `initFrom`). This is the most direct route across the visual gap.
3. Mix MuJoCo and Isaac demonstrations: does keeping some Isaac data help or hurt?
4. How much data is needed: compare 20, 50 and 100 MuJoCo episodes.
5. Training length and inference settings: steps, `action_steps` (shorter chunks react faster to a missed grasp).
6. Other policy types trained only on MuJoCo data (`act`, `diffusion`).
7. Close the loop: DART data, then a DAgger round (the fine-tuned policy drives, the expert relabels), then train on
   the union.
8. Method knobs: image augmentation, learning rate, a frozen vision encoder; a one-orange curriculum first.

## Integrity

The score comes from robots-sim's ground-truth scorer. The policy never sees the object poses (only the
privileged expert does, and only to make data). Keep the evaluation seed (42) out of the training data. The
project owner confirms the best candidate on sealed seeds (`rs experiment run . --sealed`), which the agent
cannot run.
