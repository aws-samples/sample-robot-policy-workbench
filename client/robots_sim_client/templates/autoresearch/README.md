# {{name}}

**Goal.** Make the SO-101 lift the red cube more often than the baseline in `experiment.yaml`, on the same seeded starts.

**What you may change.** `src/` (listed in `auto-research.json: modifiable_files`): a strands-robots `Policy` returned
by `make_policy(robot, params, instruction)`. `act(obs, *, instruction)` gets `obs.joints.positions` (radians, joint order
`shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`), `obs.images` (`front`, `wrist`: RGB arrays)
and `obs.t` (simulated seconds), and returns joint targets in radians or `None` to hold. Pin any new dependency in
`src/requirements.txt` (`name==version`).

**What is fixed.** `experiment.yaml` (scene, task, robot, baseline, episodes, seeds, budget). The platform scores every
episode from the simulator's ground truth, which the policy cannot see.

**How to run one experiment.**

- `rs experiment run . --screen`: the candidate alone in MuJoCo on this machine (seconds, free, no cameras yet).
- `rs experiment run .`: candidate and baseline on the platform (Isaac Sim) on the development seed. Writes
  `metrics.json` (`metric` is the candidate's success rate; `gain` the difference to the baseline). Exit code 75 is an
  infrastructure failure, not a result: run it again.
- The best commit is confirmed by the evaluator with `rs experiment run . --sealed`, on seeds you never see.
