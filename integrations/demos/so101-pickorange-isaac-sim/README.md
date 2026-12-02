# SO-101 PickOrange in Isaac Sim: improve a published vision-language-action policy

**Goal.** Raise the score of a vision-language-action (VLA) policy on PickOrange, in Isaac Sim: an SO-101 arm picks
three oranges from a kitchen counter, puts them on a plate, and returns to its rest pose. An episode succeeds when
every orange is within ±0.10 m (x, y) and ±0.07 m (z) of the plate and every joint is within 30° of the rest pose,
before the timeout. The metric is **`items_placed`**: the mean number of oranges on the plate at the end of an episode
(0 to 3) over 20 seeded episodes, scored by robots-sim from the simulator's ground truth. Higher is better. Success
(all three, arm at rest) is reported next to it, but it needs every orange, so it moves in steps of 5 percentage
points at 20 episodes and hides a policy that places two of three in every episode.

**Where it starts.** The baseline is `smolvla_pickorange_15k`, a 450M-parameter SmolVLA checkpoint published for
LeIsaac's PickOrange (`wsagi/SmolVLA-PickOrange`, fine-tuned from `lerobot/smolvla_base` on LeIsaac's 60 teleoperated
demonstrations, `LightwheelAI/leisaac-pick-orange`). Unlike the [MuJoCo version](../so101-pickorange-mujoco/) of this
project, it runs here on the simulator and the images it was trained on, so it works: a first measurement of 5 episodes
completed 2 full rounds. The research question is how far a policy that already works can be pushed with 60
demonstrations, a few GPU hours and a small budget. The baseline's score over these 20 episodes is not measured
yet: the first experiment does that.

## What you can change

- `src/candidate.yaml`: which model runs, how it infers, and optionally how it is trained first (see the
  `robots-sim` skill: `/robots-sim`).
- `src/components/`: policies of your own (robots-sim components). A component cannot read the objects' true poses on
  Isaac Sim.

`src/experiment.yaml` and `src/evaluate.sh` are fixed: the baseline, the 20 evaluation episodes (seed 42), the engine
(Isaac Sim), the shortened episodes (`EPISODE_TIMEOUT_SCALE` 0.75: 90 s) and the per-experiment limits. The baseline
is scored once; later experiments reuse its score.

## What you have (robots-sim, through `rs`)

You are signed in to robots-sim as this project's own user. Read the `/robots-sim` skill before the first call, in
particular its "Isaac Sim engine" section.

- **Evaluate:** `cd src && bash evaluate.sh` scores `candidate.yaml` against the baseline. A training block in
  `candidate.yaml` is trained first (cached once it succeeds: the same block does not train twice). A shell command
  is ended at `BASH_MAX_TIMEOUT_MS`; `evaluate.sh` waits for the training and for the evaluation at most half of it
  (minus a margin) and then returns exit code **76**: run it again until it is not 76 (see Project settings).
- **See what failed:** every episode has a rollout video (front and wrist cameras), a trace and a verdict
  (`rs get /v1/runs/<runId>`, each episode's `artifacts`).
- **Models:** the catalog (`rs get /v1/catalog/models`) has four SmolVLA PickOrange checkpoints (`*_pickorange_*`):
  the 15k-step baseline, the same run at 30k steps, one trained on Isaac Lab Mimic-generated demonstrations and one
  trained independently on the same 60 demonstrations. `rs model import` adds any public LeRobot checkpoint from the
  Hugging Face Hub.
- **Data:**
  - LeIsaac's 60 teleoperation demonstrations: `rs dataset --hub LightwheelAI/leisaac-pick-orange`.
  - **The policy's own successful episodes:** record a model on seeds other than 42 (`recordDataset`), export the
    successes (`rs dataset --runs <runId> --only-success`) and train on them with the demonstrations
    (`rs dataset --mix`). There is no scripted expert on Isaac Sim: the privileged expert of the MuJoCo project reads
    the true poses, which Isaac Sim does not give a policy.
  - `RANDOMISATION` (lights, camera poses, object poses) for recordings that are not one rendering.
- **Training:** fine-tune on SageMaker: `recipe: smolvla_base` with `initFrom: smolvla_pickorange_15k` continues the
  published checkpoint; `smolvla` trains the action expert from the SmolVLM2 backbone; `act` and `diffusion` are
  smaller policies that use no language. `rs train --list` shows them all. Method knobs: `learningRate`,
  `weightDecay`, `imageAugmentation`, `freezeVisionEncoder`, `chunkSize`, `seed`.
- **Inference settings:** `inference.action_steps` (actions executed per predicted chunk; the checkpoint predicts 50)
  and `inference.instruction`.

**Project settings.** The researcher's shell limit `BASH_MAX_TIMEOUT_MS` (and `BASH_DEFAULT_TIMEOUT_MS`) is 4 hours
in the robots-sim extension (`client.env` of its manifest; the platform default is 30 minutes, which makes every
training take several calls). Experiment timeout 420 minutes (one experiment includes a training of up to about 3 hours
and an evaluation of up to 2); patience 10 (an experiment that improves the score by less than its noise is common
here); budget about $150. The training time budget field is not used by robots-sim jobs. A rerun of `evaluate.sh` on
the same commit resumes the training and the evaluation it already started.

## Costs and time (estimates)

Isaac Sim runs at about 0.4x real time on a T4 and its GPU host takes about 15 minutes to start, so evaluations and
recordings take hours where MuJoCo's take minutes. These numbers come from the platform's own estimator, not from
a measured run of this project; every call returns its `estimate.usd` before it starts.

| Call | Cost | Wall time |
|---|---|---|
| One evaluation (20 episodes of at most 90 s, one side after the first) | a few dollars per side | 1-2 h |
| Recording 20 episodes of a model (`recordDataset`) | about the cost of an evaluation | 1-2 h |
| A dataset export, mixture or Hub import | a few cents | a few minutes |
| Importing a Hub checkpoint (~1 GB) | about $0.01 | 1-3 min |
| Fine-tuning SmolVLA (5-20k steps, ml.g7e.2xlarge) | $3-10 | 1-3 h |

Every call counts against this project's budget. When the budget is spent, your robots-sim user is disabled. With an
experiment taking 2-5 hours, the budget allows roughly 25-40 experiments; spend them on questions, not repeats.

## Starting ideas

1. Measure the noise: the first experiment evaluates the baseline against itself (it caches the baseline's score).
2. The other catalog checkpoints, one evaluation each: 30k steps (overfit?), Mimic-augmented data, an independent
   training of the same recipe. They cost an evaluation and no training.
3. Inference settings: `action_steps` (shorter chunks react faster to a missed grasp) and the instruction wording.
4. Fine-tune `smolvla_pickorange_15k` on the demonstrations with other method settings: image augmentation, learning
   rate, a frozen vision encoder, the chunk size.
5. Rejection-sampling fine-tuning: record the best model on seeds other than 42, keep the successful episodes, train
   on the demonstrations plus those, repeat.
6. Other policy types trained on the same data (`act`, `diffusion`).
7. Robustness: record with `RANDOMISATION` 1 and see whether the policy gets more reliable on the fixed evaluation.

## Integrity

The score comes from robots-sim's ground-truth scorer. The policy never sees the object poses. Keep the evaluation
seed (42) out of the training data. The project owner confirms the best candidate on sealed seeds
(`rs experiment run . --sealed`), which the agent cannot run.
