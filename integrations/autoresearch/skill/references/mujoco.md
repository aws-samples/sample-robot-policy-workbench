# robots-sim: the MuJoCo engine (`engine: mujoco`)

Read this file only when `experiment.yaml` says `engine: mujoco`.

The rules, the `rs` commands and the exit codes in `SKILL.md` apply here too.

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
