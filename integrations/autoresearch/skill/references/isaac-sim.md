# robots-sim: the Isaac Sim engine (`engine: isaac`)

Read this file only when `experiment.yaml` has no `engine` key or says `engine: isaac`.

The rules, the `rs` commands and the exit codes in `SKILL.md` apply here too.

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
    `rs dataset --hub owner/name --wait` (`rs get /v1/datasets` lists this project's datasets and those people made).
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
