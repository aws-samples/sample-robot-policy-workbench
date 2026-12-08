# robots-sim demos for sample-aws-autoresearch

Demo projects that use robots-sim as a domain extension of
[sample-aws-autoresearch](https://github.com/aws-samples/sample-aws-autoresearch).

Install the extension in an autoresearch deployment first (`../autoresearch/build.py`, then
`./scripts/deploy.sh -c extensions=<out>/robots-sim` there). Then create a project from a demo: upload the demo
folder as the project's bootstrap directory (its `auto-research.json` holds the settings, `setup.sh` and `src/` the
project). The researcher is a Graviton `m8g.large` in local mode; robots-sim runs the simulation and the training, and
every call counts against the project's budget.

| Demo | Simulator | Question |
|---|---|---|
| [`so101-pickorange-isaac-sim`](./so101-pickorange-isaac-sim/) | Isaac Sim | Improve the published SmolVLA PickOrange checkpoint where it was trained. Slow (evaluations take 1-2 h) and no scripted expert. |
| [`so101-pickorange-mujoco`](./so101-pickorange-mujoco/) | MuJoCo | Make that checkpoint work in a second simulator. Fast (evaluations take minutes), with a scripted expert, DART and DAgger. Baseline: 0/20 in MuJoCo. |
| [`sprout-walk-tune`](./sprout-walk-tune/) | Isaac Lab (training), fauna-lab's evaluation | Raise a Sprout humanoid's velocity-tracking score from a fixed training budget (700 iterations): reward weights, curricula and optimizer settings. |
| [`sprout-walk-open`](./sprout-walk-open/) | Isaac Lab (training), fauna-lab's evaluation | The same question with every lever open: plugins that change the algorithm, the value function and the rewards, not only their settings. |
| [`sprout-compliant-walk-current-budget`](./sprout-compliant-walk-current-budget/) | Isaac Lab (training), fauna-lab's evaluation | Raise the compliant policy's tracking score while its peak bus current stays within a budget. |

The five use one skill, `../autoresearch/skill/SKILL.md`, which reads the engine from the project's `experiment.yaml`
(`engine: isaac`, `engine: mujoco` or `engine: fauna`).

## Provenance and licensing

PickOrange is LeIsaac's task (LightwheelAI, Apache-2.0). The MuJoCo project uses it as robots-sim ports it to MuJoCo.
The baseline checkpoint is `wsagi/SmolVLA-PickOrange` and the demonstrations are `LightwheelAI/leisaac-pick-orange`
on the Hugging Face Hub (their licences as declared there). The harnesses are original code.

The Sprout demos use [fauna-lab](https://github.com/Fauna-Robotics/fauna-lab) by Fauna Robotics (Apache-2.0) for training, export and
the deploy-bundle format; the Sprout robot model and the example policies are CC BY 4.0 (Fauna Robotics). Each is fetched at a pinned
commit and checked against its SHA-256; none is redistributed here. Isaac Sim and Isaac Lab are used under NVIDIA's terms. The
harness (`fauna_evaluate.py`, the experiment code, the plugin mechanism) is original code.
