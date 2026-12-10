# Robot Policy Workbench

A cloud workbench for robot policies on AWS. Train policies (fine-tune vision-language-action models, reinforcement
learning in Isaac Lab, or your own trainer), evaluate them in NVIDIA Isaac Sim or MuJoCo on seeded episodes scored
from ground truth, compare them with paired statistics, and turn the episodes into LeRobot datasets to train on again.
Policies, control stacks and trainers can come from a folder of your git repository, written against the
[strands-robots](https://github.com/strands-labs/robots) library that also drives real robots, and an autonomous
researcher can search over them through one command. Everything runs in your AWS account, on fleets that scale to zero,
from a web app with sign-in, a command line (`rs`) or a Python SDK, with the cost of every job.

> 📝 **Blog posts**
> - [Introducing the Robot Policy Workbench: train, evaluate and compare robot policies on AWS](https://builder.aws.com/content/3MvBXhsDDPrZV9eo0Q90sa4DpDi/introducing-the-robot-policy-workbench-train-evaluate-and-compare-robot-policies-on-aws): the release of this project.
> - [Let an AI researcher improve a robot policy: the Robot Policy Workbench as an AWS Autoresearch extension](https://builder.aws.com/content/3MvCjRM1eISaqmGrdER2kJFCAxp/let-an-ai-researcher-improve-a-robot-policy-the-robot-policy-workbench-as-an-aws-autoresearch-extension): the integration with [sample-aws-autoresearch](https://github.com/aws-samples/sample-aws-autoresearch).

In the code the workbench keeps its short name **robots-sim**: the `rs` command, the `RobotsSim*` stacks, the
`robots-sim/*` images, the packages and the AI Researcher extension all use it.

- **Robots.** A **rover** (NVIDIA Nova Carter, differential drive); legged robots run by RL locomotion policies:
  **Spot**, **Unitree Go2** and the **Unitree H1** humanoid; Fauna Robotics' **Sprout** humanoid (catalogue, models and training; simulated runs follow with the
  simulator's adapter for its policy bundles); an **SO-101 arm** with wrist and front cameras.
- **Control stacks.** A deterministic **Nav2 waypoint follower** and an **LLM agent** (Strands Agents on Amazon
  Bedrock) for every mobile robot; for the arm, **LeRobot policies** (SmolVLA, ACT, Diffusion Policy), models behind a
  **policy server** (SimVLA, or any server image of yours), and replays of recorded demonstrations. Every arm policy
  runs through strands-robots' `Robot.run`. A control stack talks to the simulated robot only through the topics a real
  robot's driver provides, so it also runs against a real robot ([docs/standalone.md](docs/standalone.md)).
- **Tasks.** Waypoint navigation, inspection patrols, **interactive chat sessions** with the robot's agent
  ("drive to the loading bay and tell me what you see"), terrain crossing, and **manipulation**: the LeIsaac PickOrange
  benchmark (three oranges onto a plate) and a cube lift.
- **Evaluation.** Seeded episodes, the same for every policy they compare; verdicts from the simulator's ground truth,
  which the control side cannot see; **suites** with paired comparisons (McNemar); robustness randomisation; replay of a
  dataset's demonstrations on their recorded starts; per episode a camera video, an overhead video, a ROS bag (MCAP),
  the trajectory and the controller log. Two engines: **Isaac Sim** on GPU instances, and **MuJoCo** (an arm policy's
  ten lift episodes in about a minute and a half on Fargate, for under a cent; PickOrange with the robot's cameras, a
  scripted expert that records demonstrations, and LeRobot checkpoints inferring on a GPU instance). A MuJoCo episode
  keeps a rollout video, the trace and the verdict, and can end early when nothing moves; a manipulation run reports
  the items placed per episode next to the success rate.
- **Training.** On SageMaker: fine-tune SmolVLA and other LeRobot policies on datasets exported from runs or imported
  from Hugging Face; train SimVLA; **reinforcement learning in Isaac Lab** (Sprout walking policies with **fauna-lab**'s HIM and FIM PPO, exported as Fauna deploy
  bundles and scored on seeded velocity-tracking episodes; demo tasks against NVIDIA's pretrained
  policies, locomotion policies the legged robots then run, experts that record demonstrations); a **trainer from a
  folder** of your repository. Trained models register themselves and run in the simulator on the same episodes as the
  published ones.
- **Your code from a folder.** A policy (a strands-robots `Policy`), a whole control stack, or a trainer in a folder of
  your git repository runs as a **component**: `rs push`, then a run, a suite or a training job names it, with no image
  build. `rs local run` tries a policy in MuJoCo on your laptop in seconds. Runs record the repository and commit.
- **Autoresearch.** `rs experiment run` scores a candidate (a model, a component, or a model it trains first) against
  a baseline on seeded episodes and writes `metrics.json`: the evaluation command of an autonomous researcher such as
  [sample-aws-autoresearch](https://github.com/aws-samples/sample-aws-autoresearch), with budgets, a result cache, a
  baseline scored once, and sealed seeds for the final confirmation. The workbench installs into that AI Researcher as
  a **domain extension** (`integrations/autoresearch/`): each research project gets its own workbench user, the `rs`
  client and a skill, and every call it makes counts against the project's budget. Its demos
  ([`integrations/demos`](integrations/demos/)): two on the PickOrange task (improve a VLA in Isaac Sim; make a VLA trained in Isaac Sim
  work in MuJoCo) and two on a Sprout humanoid's walking score, with everything that
  trains the policy open (rewards, algorithm, value function, pipeline): the best walk for a fixed training budget, and the compliant
  policy within a current budget.

Architecture and design decisions: [docs/design.md](docs/design.md).

![Robot Policy Workbench architecture](docs/architecture.png)

To add a scene, a robot, a control stack, a policy or a trainer, see **[docs/extending.md](docs/extending.md)**. To run
a control stack on its own (a remote or real robot, an edge device, amd64 or arm64), see
**[docs/standalone.md](docs/standalone.md)**.

---

## Contents

1. [How it works](#how-it-works)
2. [Using the web app](#using-the-web-app)
3. [Deploying](#deploying)
4. [Using the API](#using-the-api)
5. [Your policies and control stacks: rs, components, experiments](#your-policies-and-control-stacks-rs-components-experiments)
6. [Adding scenes, robots and control stacks](#adding-scenes-robots-and-control-stacks)
7. [LeRobot datasets](#lerobot-datasets)
8. [Training models](#training-models)
9. [Results and artefacts](#results-and-artefacts)
10. [Developing on a GPU dev box](#developing-on-a-gpu-dev-box)
11. [Costs](#costs)
12. [Security model](#security-model)
13. [Troubleshooting](#troubleshooting)
14. [Limitations](#limitations)
15. [Repository layout](#repository-layout)
16. [Authors](#authors)

---

## How it works

```mermaid
flowchart TB
    browser["Operator browser<br/>(Cloudscape web app)"]
    subgraph platform["RobotsSimPlatform"]
        direction LR
        cf["CloudFront<br/>web app"]
        api["HTTP API<br/>Cognito JWT"]
        lambda["API Lambda"]
        api --> lambda
    end
    subgraph data["Data"]
        direction LR
        ddb[("DynamoDB<br/>runs · episodes · chat")]
        s3[("S3<br/>packages · artefacts")]
    end
    subgraph task["simulation task (one per run, GPU instance)"]
        direction LR
        init["init<br/>packages S3 → disk"]
        sim["sim: Isaac Sim 6.2, 1 GPU<br/>robot adapter · sensors<br/>ground-truth observer"]
        bridge["bridge<br/>robot side (Zenoh)"]
        runner["runner<br/>episode lifecycle · reset<br/>scoring · reports · chat relay"]
        sim <-- "ROS 2 topics" --> bridge
        runner -- "sim control<br/>(own ROS domain)" --> sim
        sim -. "ground truth<br/>(file control can't see)" .-> runner
    end
    subgraph ctask["control task (Fargate, or its own GPU instance)"]
        control["control: ROS 2 Jazzy<br/>Nav2 · robot_state_publisher<br/>agent, Nav2 controller, or a policy<br/>through strands-robots Robot.run<br/>video + MCAP recorders"]
    end
    bridge <-- "the robot's contract only<br/>/cmd_vel /scan /odom camera imu" --> control
    runner -- "starts · HTTP API" --> control
    browser --> cf
    browser --> api
    lambda --> ddb
    lambda -- "ecs:RunTask" --> task
    s3 --> init
    runner -- "status · verdicts · artefacts" --> data
```

**Separate images.** The simulator and the control stack are separate container images that talk only over
standard ROS 2: exactly the topics a real robot's driver would provide. Whatever runs on a real robot's
embedded controller (wheel kinematics, the quadruped's locomotion policy, odometry with drift) runs on the
simulator side. Everything a robot's companion computer would run (Nav2, the agent) runs in the control image,
in its own ECS task: on Fargate for CPU stacks, on its own GPU instance (g4dn.xlarge) for a VLA, chosen by the
stack's `controller.yaml: host`. It reaches the robot only through a Zenoh bridge pair that carries exactly the
robot's contract (design §3.8).

**What the control stack can't see:**
- Simulator control (teleport, reset) runs on a separate ROS domain the control stack never joins.
- Ground truth (true pose, collisions, falls) is written to a file in the simulation task; the control task
  has no access to it, nor to earlier runs' results.
- Before every run, the runner audits the control stack's live ROS graph and its code. Any path to ground
  truth fails the run.

**A run, step by step:**
1. You choose robot, scene, task, control stack and number of episodes.
2. The API generates seeded episode instances (start pose, waypoints, instruction) and starts the simulation
   task; its runner starts the control task next to it.
3. If no GPU instance is free, the fleet starts one (about 5 minutes).
4. Isaac Sim boots once. For each episode the runner teleports the robot to its start pose, starts the
   controller with the instruction, and watches for a claim of completion, a timeout or a fall.
5. The runner scores the episode from ground truth and uploads the artefacts.
6. When the run ends, the task stops and the fleet scales back to zero when idle.

A run with `ENGINE=mujoco` takes another path: one engine task plays the same episodes in MuJoCo through the same
policy loop and scores them with the same task's success test, without Isaac Sim: on Fargate for a component, on a
GPU control instance for a LeRobot checkpoint (`ENGINE_HOST=cpu` keeps it on Fargate). Training jobs run on SageMaker
(the `RobotsSimTraining` stack) and register their models, which runs then name.

---

## Using the web app

Sign in with the username and password an administrator created for you (there is no self sign-up; see
[Users](#users)).

**Scenes.** The available scenes, with a map preview and named locations (dock, aisles, loading bay, corners).

**Robots.** Each robot with its sensors, its ROS topics and the control stacks available for it. The
**Chat with this robot** button starts an interactive session with the robot's agent.

**Control stacks.** What drives each robot (Nav2 waypoints, the foundation-model agent, the SmolVLA policy), the
robots it fits and, for a stack that runs trained policies, the models it can load, each with a **Simulate**
button.

**Models.** Trained checkpoints of a policy, grouped by policy (only models of one policy are interchangeable in a
control stack), each pinned to its weights: published on Hugging Face or trained here; source, training data,
interface, the reported result. Starting a run with a model runs the same stack, robot, scene, task and seed with other weights,
so models are compared on the same episodes ([design.md §5.9](docs/design.md#59-models-one-control-stack-swappable-policies)).

**Demos.** One-click RL demos: each card trains a classic Isaac Lab task on SageMaker and opens its training page,
with the progression reel, ours against NVIDIA's pretrained policy on the same episodes, time and cost. A card notes a
recipe's limitation where there is one.

**Training.** Fine-tuning and RL jobs: new job, list, and a job page with monitoring (charts, health findings,
logs), the parity table of a locomotion policy, cost, **Continue training** for a finished RL job, **Simulate
with this model**, and the **transfer report**: what each policy showed in Isaac Lab next to its robots-sim runs and
suites (for an expert, the replays of its demonstrations). The Models page shows every model's robots-sim result. **Sweeps** start a set of jobs over seeds and one setting and overlay their curves.

**Simulation:**
- **New run:** pick robot → control stack → scene → task, then the number of episodes (1–20) and an optional
  seed (same seed = same episodes, so two control stacks can be compared fairly). Choose whether to record
  video. Advanced: model id and tool-call budget for the agent, simulation real-time factor, timeout scale.
- **Run list:** status (queued → running → succeeded / failed / cancelled; while starting, the current launch
  step and its elapsed time), success rate, and a
  **Delete** action. After you confirm, it permanently removes the run and everything it produced: episodes,
  verdicts, chat, videos, ROS bags, traces and its tasks' logs. A run that is still active is stopped first and
  shows as *Deleting* until its task has stopped.
- **Run detail:**
  - **launch progress** while the run starts: one line per step (GPU instance, container images, packages,
    simulator, control stack, contract check, episodes) with what it is doing right now (for example *Rendering
    the first camera frames*, *Nav2: 5 of 7 nodes active*, *Episode 2 of 3: running, 42 s of 360 s simulated*),
    how long it has taken and how long it usually takes; afterwards the same timeline, folded, with each step's
    duration;
  - **live video** from the robot's camera while the run is up (WebRTC through Kinesis Video Streams);
  - one row per episode with verdict, waypoints reached, duration, collisions;
  - artefact links (video, trajectory plot, ROS bag, trace, logs);
  - cancel and retry (retry re-runs only the episodes without a verdict).
- **Compare runs** and **Suites:** two runs of the same scene, task and seed are paired episode by episode; a suite
  starts one run per variant (robot, control stack, model) on the same episodes and shows every pair's verdict,
  how many episodes would be needed to separate them, and the suite's cost.
- **Chat** (operator sessions): send messages; the agent's replies and every tool call it makes (navigate,
  look, where am I) appear in the panel. Send `/end` to finish. Sessions also end after 15 minutes without a
  message. The verdict lists the places visited and any collisions or falls.

**What to expect on timing:**

| Situation | Wait |
|---|---|
| Fleet idle (no instance running) | ≈5 min for a GPU instance, then ≈1 min for the simulator |
| First run on a new instance | ≈1 extra minute (RTX shader compile) |
| Instance already warm | ≈1 min to the first episode |
| Live video after the run starts | once the control stack is up, shortly before the first episode; until then the player says which launch step the run is on |
| Rover episode (3 waypoints) | ≈1–2 min (real-time factor ≈0.9) |
| Quadruped episode | ≈2–4 min (real-time factor ≈0.4 on a T4) |
| 30-episode legged run | ≈75 min; a 3-run suite ≈2.5 h on the default 2-instance fleet |

A run shown as **capacity wait** is waiting for EC2 GPU capacity; ECS keeps trying.

---

## Deploying

### Prerequisites

- An AWS account with administrator credentials for the deployment, and a CDK-bootstrapped region (default
  **eu-west-2**): `cdk bootstrap aws://<account>/eu-west-2`.
- A quota for G instances (on-demand "G and VT" vCPUs, at least 8 per concurrent run).
- Bedrock model access to the agent model (default `eu.anthropic.claude-sonnet-5-5`) in the
  region.
- Local tools: Python 3.12+, Node 20+, AWS CLI v2, AWS CDK v2.
- Isaac Sim: building the sim image accepts the
  [NVIDIA Omniverse License Agreement](https://docs.isaacsim.omniverse.nvidia.com/latest/common/NVIDIA_Omniverse_License_Agreement.html).
  The image is built in your account from `nvcr.io/nvidia/isaac-sim:6.2.0`.

> If your shell exports `AWS_REGION`/`AWS_DEFAULT_REGION` for another region, `unset` them before running
> `cdk`. The scripts use `ROBOTS_SIM_REGION` (default `eu-west-2`).

### 1. Platform: sign-in, API, web app, data

```bash
(cd web && npm ci && npm run build)                      # required before every platform deploy
cd infrastructure/cdk && python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
cdk deploy RobotsSimPlatform -c account=<account-id> -c region=eu-west-2
cd ../..
python infrastructure/scripts/publish_packages.py --bucket <DataBucketName output>
python infrastructure/scripts/smoke_test_api.py         # throw-away user: auth, catalog, run validation
```

Outputs: `WebAppUrl`, `ApiUrl`, `UserPoolId`, `UserPoolClientId`, `DataBucketName`, `RunsTableName`. Read
them later with:

```bash
aws cloudformation describe-stacks --stack-name RobotsSimPlatform --region eu-west-2 --query 'Stacks[0].Outputs'
```

Until the fleet exists, the API is in **stub mode** (`GET /v1/me` → `fleet: stub`). Runs are recorded and
fail immediately with a clear reason; nothing is ever faked.

### 2. GPU fleet: AMI, images, cluster

```bash
cd infrastructure/cdk && . .venv/bin/activate
cdk deploy RobotsSimFleet -c account=<account-id> -c region=eu-west-2     # ≈25 min (AMI build)
cd ../.. && infrastructure/scripts/build_images.sh                         # ≈35 min the first time
python infrastructure/scripts/smoke_test_api.py --start-run --episodes 2   # /v1/me → fleet: live
python infrastructure/scripts/chat_session_test.py --robot quadruped        # chat end to end
python infrastructure/scripts/live_view_test.py                              # live video of an active run
```

`live_view_test.py` needs `pip install playwright==1.55.0`, Google Chrome, and `npm ci` in `web/` (for the KVS
JS SDK). Playwright's bundled Chromium has no H.264 decoder, so the test uses the installed Chrome.

What the fleet stack creates:

| Piece | Details |
|---|---|
| GPU AMI | ECS-optimised AL2023 GPU AMI with the NVIDIA driver replaced by **595.58.03**, the version Isaac Sim 6.2.0 is tested on. The stock AMI ships the R580 branch. Built by EC2 Image Builder; each instance logs its driver to `/var/log/robots-sim-driver.log`. |
| Images | ECR `robots-sim/{sim,control,control-cpu,runner,dataset,bridge,simvla}`, built in-account by the CodeBuild projects `robots-sim-images` and `robots-sim-images-arm64`. Tags: `:latest` and `:<source hash>`. |
| Network | VPC with private subnets only for compute (no public IPs, no ingress), one NAT gateway, S3/DynamoDB gateway endpoints. |
| Capacity | ECS cluster `robots-sim` with an ASG of single-GPU instances, scaling 0 → `maxInstances`. Instance types, in order: g4dn.2xlarge (T4, 32 GB: the smallest that meets Isaac Sim's RAM requirement), then g6.2xlarge, g5.2xlarge, g4dn.4xlarge as capacity fallbacks. |
| Tasks | `robots-sim-run`: init + sim (1 GPU) + bridge + runner, awsvpc; the runner starts the run's control task next to it (Fargate for CPU stacks, a GPU control instance for VLA stacks and GPU components) and, for a model behind a server, its policy-server task. `robots-sim-mujoco`: a MuJoCo run on Fargate; `robots-sim-mujoco-gpu`: the same with a LeRobot checkpoint on a GPU control instance. Logs in the `/robots-sim/runs` log group. |
| Live view | KVS WebRTC signaling channels `robots-sim-live-0…` (one per instance) and their streams (retention 0, nothing ingested); `LiveViewViewerRole`, the only credentials a browser ever gets (15 minutes, viewer-only). |
| API wiring | SSM parameter `/robots-sim/fleet/config` (read by the API at run time; no platform redeploy needed), IAM to run/stop tasks, EventBridge rule → watcher that fails runs whose task died. |

Fleet options (CDK context):

```bash
cdk deploy RobotsSimFleet -c instanceTypes=g6.2xlarge,g4dn.2xlarge -c maxInstances=4
cdk deploy RobotsSimFleet -c gpuParentAmi=<ami-id>                 # keep the fleet AMI as built (see below)
```

`gpuParentAmi` pins the ECS GPU AMI the fleet AMI is built from. Without it, the deploy reads the latest
recommended ECS GPU AMI. When AWS has released a new one, that replaces the Image Builder recipe, and the
replacement fails on a name collision (the recipe is named after the driver script's hash). After the first
deploy, pin the parent AMI it used and pass it on every later fleet deploy:
`aws imagebuilder list-image-recipes --filters name=name,values='robots-sim-ecs-gpu-*'`, then
`aws imagebuilder get-image-recipe --image-recipe-arn <arn> --query imageRecipe.parentImage`.

Every type in `instanceTypes` must be offered in the target region or the ASG fails to create
(`The specified instance type g6.2xlarge is not valid`). eu-west-1, for example, has no g6 family; check with
`aws ec2 describe-instance-type-offerings --region <region> --location-type region --filters Name=instance-type,Values='g6.*'`
and drop the missing ones.

After changing code in `images/` or `contracts/`, rebuild the images:

```bash
infrastructure/scripts/build_images.sh                                   # every fleet image (not train, rl, simvla)
IMAGES="control control-cpu control-cpu@arm64" infrastructure/scripts/build_images.sh   # the control images (~3 min for a code change)
```

New runs pick up `:latest`; running tasks are not affected.

### 3. Training (optional) and the legged robots' policies

The training stack and its images are needed for any training job (section [Training models](#training-models)). The
default `build_images.sh` builds only the fleet images; build these too:

```bash
cd infrastructure/cdk && cdk deploy RobotsSimTraining -c account=<account-id> -c region=eu-west-2 && cd ../..
IMAGES="train rl" infrastructure/scripts/build_images.sh    # fine-tuning (≈ 13 GB) and Isaac Lab RL (Watch it learn, legged robots, experts)
IMAGES=simvla infrastructure/scripts/build_images.sh        # optional: SimVLA training and its policy server (after train)
```

Each publishes its digest to SSM (`/robots-sim/training/image`, `rl-image`, `simvla-image`); a recipe whose image is
missing fails at once with the command to build it. robots-sim ships no policy weights: the SmolVLA reference checkpoints are pinned and mirrored into your bucket when packages are
published, and the legged robots' trained locomotion policies are installed after deploying, by training them:

```bash
python infrastructure/scripts/install_policies.py                  # Spot: ≈ 90 min on an ml.g7e.2xlarge, ≈ $11
python infrastructure/scripts/install_policies.py --robot go2 h1   # the Go2 and H1 policies too
```

Each registers two models the robot can run: `<robot>_flat` (trained here) and `<robot>_flat_isaaclab` (Isaac Lab's
published pretrained checkpoint of the same task, which the job fetches). Without a model, a legged robot runs the
policy Isaac Sim bundles.

### Users

```bash
scripts/add_user.sh alice                       # prompts for the password (not echoed, not in shell history)
scripts/add_user.sh alice --email alice@example.com
scripts/add_user.sh bob@example.com             # an email address as username also works
```

The username can be any sign-in name (case-insensitive). Passwords need at least 12 characters with upper
and lower case letters, a digit and a symbol. The user pool is read from the stack outputs
(`ROBOTS_SIM_STACK`, `ROBOTS_SIM_REGION`). Remove a user with
`aws cognito-idp admin-delete-user --user-pool-id <UserPoolId> --username <name>`.

### Tear down

```bash
cd infrastructure/cdk && cdk destroy RobotsSimFleet      # fleet first (it depends on the platform)
cdk destroy RobotsSimPlatform                            # data bucket + table are retained by default
```

---

## Using the API

Every `/v1` route requires a Cognito **ID token** (`Authorization: Bearer <token>`). Get one with the
`USER_PASSWORD_AUTH` flow:

```bash
API=<ApiUrl>; CLIENT=<UserPoolClientId>
TOKEN=$(aws cognito-idp initiate-auth --region eu-west-2 --client-id "$CLIENT" --auth-flow USER_PASSWORD_AUTH \
  --auth-parameters USERNAME=alice,PASSWORD="$PASSWORD" --query AuthenticationResult.IdToken --output text)
```

Start a run, follow it, fetch artefacts:

```bash
curl -s -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -X POST "$API/v1/runs" -d '{
  "robot": "quadruped", "scene": "warehouse_demo", "task": "waypoint_nav", "controller": "nav2_waypoints",
  "episodes": 3, "seed": 42, "name": "spot baseline"}'
# → 202 {"runId": "20261110-170345-b3351e", "status": "queued", "mode": "live", ...}

curl -s -H "Authorization: Bearer $TOKEN" "$API/v1/runs/<runId>"                         # status, episodes, metrics
curl -s -H "Authorization: Bearer $TOKEN" "$API/v1/runs/<runId>/episodes/ep-001/artifacts" # presigned URLs
```

Chat session:

```bash
curl -s ... -X POST "$API/v1/runs" -d '{"robot":"rover","scene":"warehouse_demo","task":"operator_chat",
  "controller":"fm_agent","message":"Where are you?"}'
curl -s ... -X POST "$API/v1/runs/<runId>/chat" -d '{"text":"Drive to the north corner."}'
curl -s ... "$API/v1/runs/<runId>/chat?after=<url-encoded last itemId>"   # new messages; agentReady
curl -s ... -X POST "$API/v1/runs/<runId>/chat" -d '{"text":"/end"}'
```

| Route | Purpose |
|---|---|
| `GET /v1/me` | signed-in user and fleet mode (`live` / `stub`) |
| `GET /v1/catalog`, `/v1/catalog/{robots\|scenes\|tasks\|controllers}` | packages |
| `GET /v1/catalog/scenes/{name}/preview` | map preview image (presigned) |
| `POST /v1/runs` | start a run: `robot`, `scene`, `task`, `controller`, `episodes` (1–20), `seed`, `name`, `recordVideo`, `recordDataset` (bag what the LeRobot export reads: needed for an arm), `params`, `message` (first chat message) |
| `GET /v1/runs`, `GET /v1/runs/{id}` | list; header + episodes + metrics (success rate with Wilson interval) |
| `POST /v1/runs/{id}/cancel`, `/retry` | stop the task; re-run episodes without a verdict |
| `DELETE /v1/runs/{id}` | delete the run and all its resources: DynamoDB items, `runs/<id>/` in S3, its tasks' log streams. 200 when done; 202 when the run's task is being stopped first (the deletion completes when ECS reports it stopped) |
| `GET /v1/runs/{id}/live` | current episode, the run's live-view channel, live snapshot URL |
| `GET /v1/live-view/{channel}/credentials` | 15-minute KVS viewer credentials, signaling endpoint and TURN servers for that channel |
| `GET`/`POST /v1/runs/{id}/chat` | read / send chat messages (≤ 2000 characters) |
| `GET /v1/runs/{id}/episodes/{eid}/artifacts` | presigned artefact URLs |
| `POST /v1/datasets` | export finished runs of one robot as a LeRobot v3 dataset: `runs` (1–20 run ids), `name`, `onlySuccess`, `fps`, `vcodec` (`libsvtav1` \| `h264`) → 202, the converter job starts. Or import a public Hugging Face dataset: `hub` (`owner/name` or URL), `revision` (default `main`, pinned to its commit), `name` → 202. Or mix finished datasets: `mix` (1–8 `{dataset, episodes?}`), `name` → 202 |
| `POST /v1/models`, `GET /v1/models`, `GET`/`DELETE /v1/models/{name}` | import a public LeRobot checkpoint from Hugging Face as a model (`hub`, `revision`, `robot`, `name`, `task`; mirrored and verified in the account, then in the catalog); list, inspect, delete |
| `GET /v1/datasets`, `GET /v1/datasets/{id}` | list; status, summary (episodes, successes, frames, skipped episodes and why), presigned `.tar` and `info.json`, S3 URI |
| `DELETE /v1/datasets/{id}` | delete the dataset's files and record (the source runs are kept); 202 while a running conversion is stopped first |
| `GET /v1/trainings/{id}/transfer`, `GET /v1/models-transfer` | transfer report of a training job; robots-sim episodes and successes per model |
| `GET /v1/compare?runs=a,b` | paired comparison of two runs (McNemar, Fisher, Wilson intervals, falls, durations) |
| `POST /v1/suites`, `GET /v1/suites`, `GET /v1/suites/{id}` | a suite: shared `scene`, `task`, `episodes`, `seed` and 1-6 `variants` (`robot`, `controller`, `model`, `params`, `component`, `label`); runs, metrics, pairs, cost |
| `GET /v1/components[?robot=]` | pushed component bundles: manifest, repository, commit, path |

`POST /v1/runs` also takes `component` (`{"bundle", "params", "git"}`, from `rs push`) instead of `controller` and
`model`. `params` accepts `AGENT_MODEL_ID`, `AGENT_MAX_TOOL_CALLS`, `SIM_RTF`, `EPISODE_TIMEOUT_SCALE`, `CONTROL_HOST`
(`arm64`), `SIM_DEBUG` (`1`: the simulator logs the base command and joint targets), `REPLAY_DATASET` (a dataset
id: objects start where its recorded episodes started; required by the `replay` control stack), `RANDOMISATION`,
`POLICY_SERVER_URL`, `SENSORS_OFF`, `LOCKSTEP` (an arm's simulation advances only through the policy's steps), `POLICY_DELAY_S`,
`POLICY_SERVER_IMAGE` (a model's server from another `robots-sim/*` image) and `ENGINE` (`mujoco`: an arm policy's
episodes in MuJoCo, §5.13 of the design). With `ENGINE=mujoco`, `STALL_STOP_S` (3–120) ends an episode in which neither
the arm nor an item has moved for that long, and `VISUAL_RANDOMISATION` (0–2) varies the lighting, colours and camera
poses per episode. The API rejects
invalid combinations with a 400: a control stack the robot doesn't offer, a task the robot's profile can't do,
or a chat task without an LLM stack.

---

## Your policies and control stacks: rs, components, experiments

`rs` is the command line and Python SDK (`client/`). It signs in with your AWS credentials (it creates and removes a
throw-away user in the stack's user pool), with `ROBOTS_SIM_TOKEN`, or as a named user with no AWS rights
(`ROBOTS_SIM_USER` with `ROBOTS_SIM_PASSWORD` or `ROBOTS_SIM_PASSWORD_PARAM`, plus `ROBOTS_SIM_API_URL` and
`ROBOTS_SIM_CLIENT_ID`), which is how an AI Researcher uses it.
Users in the Cognito group `automation` (an AI Researcher project's user) are isolated: they see and use only what they created, what
people (users outside the group) created, and whatever people's models and datasets were built from (the baselines' resources);
another project's runs, suites, datasets, trainings, models and components do not exist for them (404). People see everything.
They may cancel, retry or delete only what they created. Every call that spends money returns an estimate; `rs costs` lists your
calls with their estimates and costs.

```bash
python3 -m venv .venv && .venv/bin/pip install ./contracts ./client strands-robots==0.6.0 mujoco==4.0.1
export AWS_PROFILE=<profile of the account robots-sim is deployed in>
rs local run examples/components/hold_pose --episodes 5          # seconds, MuJoCo on this machine
rs run so101 --scene so101_table_lift --task lift_cube --component examples/components/hold_pose --wait
rs suite examples/components/greedy_waypoints=greedy rover@nav2_waypoints=nav2 \
   --robot rover --scene warehouse_demo --task waypoint_nav --episodes 5      # a folder against a catalog stack
rs suite "git+https://github.com/<you>/<repo>.git#path=policies/mine@main=mine" so101:lift_smolvla_scripted@smolvla=ref \
   --robot so101 --scene so101_table_lift --task lift_cube --episodes 30
rs train --list ; rs dataset --runs <runId> --wait ; rs get /v1/catalog
rs dataset --mix <datasetA> <datasetB>:20 --name mixed --wait     # A's episodes and B's first 20, one dataset
rs model import --hub wsagi/SmolVLA-PickOrange --revision ckpt-30k --robot so101 --name smolvla_orange_30k --wait
```

A **component** is a folder with `component.yaml` (`name`, `kind`, `entrypoint`, `robots`, `params`, optional pinned
`requirements.txt`). `kind: policy` returns a strands-robots `Policy` for an arm (`make_policy(robot, params,
instruction)`); the platform runs it through `Robot.run` with the simulator's clock and the robot's limits.
`kind: controller` is a whole control stack (`main()`) for any robot, with the same API as the packaged stacks.
`kind: recipe` is a trainer (`train(dataset, out, params)`) plus the policy that runs what it trained: `rs train component
--component <folder> --dataset <id> --model-name <name>` runs it as a SageMaker job and registers the model, which then
runs like any other (`examples/components/bc_state`).
`rs push` validates and uploads it (content-addressed: an unchanged folder is not uploaded again); the run records its
repository, commit and path. The web app's New run and New arm suite forms list pushed components.

An **experiment** is a project folder with `experiment.yaml` (`rs new autoresearch <folder>` scaffolds one):
`rs experiment run .` starts a suite of the candidate and the baseline on the same seeded episodes and writes
`metrics.json`; `--screen` runs the candidate in MuJoCo on the machine, `--sealed` confirms on seeds the search never
sees. The candidate can be a file of its own (`candidate: candidate.yaml`) with inference settings (`action_steps`,
`instruction`) and a `training:` block (recipe, `initFrom`, a dataset or a mixture, steps): the experiment then trains
first, cached by the block's hash, and evaluates the trained model.

- **Metric.** `metric: success_rate`, or `items_placed` for a place task: the mean number of items in the container at
  the end of an episode, compared with the baseline episode by episode (`paired_items`, an exact sign test). Success
  needs every item, so it can stay at zero while a policy learns; items placed shows the progress.
- **Shared run parameters.** `params:` in `experiment.yaml` apply to both sides (for example
  `EPISODE_TIMEOUT_SCALE: 0.75` and `STALL_STOP_S: 20`, so failing episodes end sooner).
- **The baseline is scored once.** Its episodes are kept by the hash of the experiment's definition; later
  experiments run only the candidate and pair it with them (`baseline_cached: true` in `metrics.json`).
- **Long jobs.** `--train-wait MIN` and `--eval-wait MIN` return with exit code 76 when the training or the evaluation
  is still running; the same command later finds it again, so nothing is repeated or paid twice. `rs experiment train`
  only starts or looks at the candidate's training. An agent whose shell ends commands after a time limit runs
  `evaluate.sh` again until the exit code is not 76.

`examples/autoresearch/search.py` drives a small search the way an autonomous researcher does. Details:
[docs/design.md §5.13](docs/design.md#513-components-bundles-and-experiments) and §5.14 (the AI Researcher extension).

---

## Adding scenes, robots and control stacks

**Full guide: [docs/extending.md](docs/extending.md).** It covers every step, every field, the rules the
system enforces and troubleshooting. The short version:

Robots, scenes, tasks and control stacks are **packages**: folders under `packages/`, published to S3 and
fetched by every run. A new scene, robot or task is only data, so **no image is rebuilt**. A control stack is
also code, in the control image.

```bash
python3 scripts/new_package.py scene small_hall               # 1. scaffold from a commented template
#   kinds: scene | robot-wheeled | robot-legged | task | control-stack  (navigation)
#          robot-arm | scene-manipulation | task-manipulation | control-stack-arm  (manipulation)
#   2. edit the files it lists (scenes: edit the layout in generate.py, then run it)
python3 scripts/validate_packages.py                          # 3. offline checks; fix every ERROR
#   4. robots and control stacks: try it on a GPU dev box (docker compose)
IMAGES=control infrastructure/scripts/build_images.sh         # 5. control stacks only: ship the code first
python3 infrastructure/scripts/publish_packages.py --bucket <DataBucketName>   # 6. publish (validates again)
```

| To add | You provide | Image rebuild | Reference |
|---|---|---|---|
| **Scene** | A layout (room, boxes, named locations) that `generate.py` turns into stage + map + manifest. Or your own USD stage + world-frame occupancy map + obstacle list | no | `packages/scenes/warehouse_demo` |
| **Wheeled robot** | `robot.yaml` (USD, wheel joints, radius, track, sensors, footprint), `contract.yaml`, `nav2_overrides.yaml`. The USD can be **your own file in the package**, an Isaac Sim library asset, or a URL | no | `packages/robots/rover` |
| **Legged robot** | The same files, with a locomotion policy Isaac Sim ships: `spot` (tested), `anymal`, `go2` | no | `packages/robots/quadruped` |
| **Task** | `task.yaml`: instruction, success criteria, which scene locations to visit | no | `packages/tasks/waypoint_nav` |
| **Control stack** | `controller.yaml` + a Python module in `images/control/robots_sim_control/controllers/` that reads the episode, drives through the robot's contract and claims done/failed (or a component folder: no image build) | **control image** (a component: no) | `nav2_waypoints.py`, `fm_agent.py`, `examples/components/` |

**What the validator catches before a run would** (it also runs in `publish_packages.py` and the tests):
- a robot contract that doesn't match the topics the simulator will publish;
- a missing package-local USD;
- `render_dt` not a multiple of `physics_dt`;
- spawns or locations outside the map, on occupied cells or inside obstacles;
- a scene that lacks the locations a task needs;
- a control stack outside the audited package, or one that fails the static contract audit.

It also prints which control stacks each robot is offered and which scene × task pairs work.

**Agent tools** (fm_agent): named locations, localised pose (`where_am_i`), Nav2 navigation with a timeout and
cancel fail-safe, lidar/pose readings, direct drive and stop, `look` (a Bedrock vision call on the robot camera)
and `report_done`. Its command surfaces are pre-approved only for `/cmd_vel` and `/navigate_to_pose`.

---

## LeRobot datasets

Finished runs export as **LeRobot v3 datasets** (`codebase_version: v3.0`, LeRobot ≥ 0.4) for training or
fine-tuning policies: what the robot saw and was commanded, from each episode's MCAP bag, labelled with the
ground-truth outcome from its trace and verdict. From the web app: **Export LeRobot dataset** on a finished run,
or **Datasets → New dataset** for several runs of one robot. From the API: `POST /v1/datasets`.

- **Content.** `observation.state` and `action` (SO-101: joint positions in LeRobot motor units, the target being
  played at each frame; rover / quadruped: odometry and `/cmd_vel`), one AV1 video per camera, the instruction
  as the task. Ground-truth labels: `next.reward` (progress: items in the container, waypoints reached),
  `next.success`, `next.done`, and per episode `success`, `failure_reason` and the verdict's metrics in
  `meta/episodes`. Failed episodes are kept (labelled) unless `onlySuccess` is set.
- **Arms need `recordDataset`.** An arm's two 30 Hz cameras are bagged only in runs started with
  `"recordDataset": true` ("Record for a LeRobot dataset" in the form), about 5 MB per simulated second.
- **Where.** `s3://<data bucket>/datasets/<id>/dataset/` (the dataset tree) and `datasets/<id>/<name>.tar`:
  `aws s3 sync s3://<bucket>/datasets/<id>/dataset/ ./my_ds`, then `LeRobotDataset("local/my_ds", root="./my_ds")`.
- **By hand** (the same converter, e.g. on a dev box's artefacts):
  `PYTHONPATH=contracts:images/dataset python -m robots_sim_dataset.job --source /tmp/robots-sim/artifacts --run . --packages packages --robot so101 --out ./my_ds`
  (`pip install -r images/dataset/requirements.txt` and ffmpeg first).
- **Imported from Hugging Face.** **Datasets → Import from Hugging Face** (or **Mirror it here** next to a model's
  training data) mirrors a public LeRobot v2.1 or v3.0 dataset, pinned to one commit and verified file by file, into
  the same place. A v2.1 dataset is converted to v3.0 without re-encoding anything. The detail page shows the source
  commit, the licence the Hub declares, and which robots' layouts it matches. By hand:
  `PYTHONPATH=contracts:images/dataset python -m robots_sim_dataset.hub_import LightwheelAI/leisaac-pick-orange --out ./leisaac`.
- **Mixed.** `POST /v1/datasets {"mix": [{"dataset": A}, {"dataset": B, "episodes": 20}]}` (`rs dataset --mix A B:20`)
  combines finished datasets of one robot and frame rate into one, copying their videos without re-encoding.
- **Recorded in MuJoCo.** A MuJoCo run with `recordDataset` (for example of the scripted expert,
  `examples/components/pick_place_expert`) exports like an Isaac run. The expert can record data that teaches recovery:
  with `noise_deg` it executes its transit moves with joint noise and records the clean plan as the label (DART); with
  a `model` on the run, the model drives and the expert labels every state it visits (DAgger). Record with
  `VISUAL_RANDOMISATION` for data that is not one rendering.

Details: [design.md §5.8](docs/design.md#58-lerobot-v3-datasets).

## Training models

Fine-tune SmolVLA on a dataset (exported from runs or imported from Hugging Face) as SageMaker training jobs; the
result is a model the SmolVLA control stack runs, so it is simulated on the same episodes as the published models.
From the web app: **Train a model** on a dataset, **Fine-tune a new model** on the Models page, or **Training → New
training job**. From the API: `POST /v1/trainings`. Design: [design.md §5.10](docs/design.md#510-model-training-sagemaker).

- **Recipes.** `smolvla_base` fine-tunes `lerobot/smolvla_base`, as the published PickOrange models did. Its licence is
  unresolved (an Apache-2.0 tag, no licence text), so it needs `acceptLicence`. `smolvla` trains the action expert
  from scratch on the SmolVLM2 backbone (licence-clean). Defaults: 20k steps, batch 16, `ml.g7e.2xlarge` (RTX PRO 6000, 96 GB; ≈ 1.5 h on the sample's L40S, the smoke test
  measures the g7e).
- **From another checkpoint.** `initFrom: <model>` fine-tunes a catalog, trained or imported model of the same policy
  type instead of the recipe's base (fine-tuning recipes such as `smolvla_base`), e.g. continue
  `smolvla_pickorange_15k` on MuJoCo demonstrations.
- **Method settings.** `learningRate`, `weightDecay`, `imageAugmentation` (LeRobot's image transforms),
  `freezeVisionEncoder` (SmolVLA recipes), `chunkSize` (recipes that train their chunk from scratch) and `seed`,
  checked per recipe; a setting a recipe does not have is refused with a 400.
- **Stages.** A CPU job copies the base weights from Hugging Face to S3 (once per recipe). A 200-step smoke test on the
  same instance gates the run: it must exit cleanly, move the weights, keep no trainable parameter in bf16, produce a
  finite held-out error and reload offline. Then the training job runs with no network access and is evaluated on
  held-out episodes against a robot that holds still (below 1.0× beats it). When it completes, the model is registered.
- **Monitoring.** The training job page's Monitoring panel shows live progress and ETA, the loss, gradient norm,
  learning rate and time per step, the instance's GPU, CPU and memory, the SageMaker and in-job timelines, checkpoints,
  the held-out error of every kept checkpoint (per joint), the log tail, and health findings (diverged, stalled,
  data-bound, slow, time limit at risk, overfitting...). The metrics are also in CloudWatch as `train:loss` etc.
- **Deploy** (once): the training stack, then the training image (≈ 13 GB, built in CodeBuild):

```bash
cd infrastructure/cdk && cdk deploy RobotsSimTraining -c account=<account-id> -c region=eu-west-2
cd ../.. && IMAGES=train infrastructure/scripts/build_images.sh
```

  SageMaker quotas: `ml.g7e.2xlarge for training job usage` (1 runs one training job at a time) and `ml.m5.4xlarge for
  training job usage` for the staging job; new accounts start at 0. `ml.g6e` is not offered for training in eu-west-2
  (other regions: `-c trainingInstanceTypes=ml.g6e.4xlarge,...`). Runs of a trained model also need the fleet's task role to read `training/*/published/*`
  (deploy RobotsSimFleet, pinned as usual) and the control image with LeRobot 0.6.1 (`IMAGES=control build_images.sh`).

| Route | Purpose |
|---|---|
| `GET /v1/training/recipes` | recipes, their licence, defaults and instance types (with the step rate where measured) |
| `POST /v1/trainings` | `dataset`, `recipe`, `modelName` (the model's package name), `steps`, `batchSize`, `instanceType`, `spot`, `smoke`, `acceptLicence`, `initFrom` → 202 |
| `GET /v1/trainings`, `GET /v1/trainings/{id}` | list; stages with SageMaker status and console/log links, the smoke gate, the held-out result, the model |
| `GET /v1/trainings/{id}/monitor?stage=smoke\|train` | everything that can be watched: health findings, progress and ETA, loss / gradient norm / learning rate / time per step / throughput series, GPU-CPU-memory host metrics, SageMaker timeline, the trainer's phases, dataset check, checkpoints, held-out error per checkpoint and per joint |
| `GET /v1/trainings/{id}/logs?stage=&limit=` | the job's log tail (progress bars left out) |
| `POST /v1/trainings/{id}/cancel`, `DELETE /v1/trainings/{id}` | stop the current job; delete a finished one with its checkpoints and its model |

**Reinforcement learning.** Next to fine-tuning, a training job can **train a policy with RL in Isaac Lab**: demo
tasks (Cartpole, Ant, Humanoid, Franka reach, Cartpole from pixels, Shadow-hand reorientation, ANYmal-D on rough
terrain), locomotion policies for robots-sim's legged robots (`isaaclab_spot_flat`, `_go2_flat`, `_h1_flat`), and
demonstrations of the SO-101 lifting a cube, recorded by a PPO expert (`isaaclab_so101_lift`) or a scripted grasp
(`isaaclab_so101_lift_scripted`, no training). Each job plays NVIDIA's pretrained policy on the same evaluation
episodes, records a progression reel, and a locomotion policy passes a parity gate in Isaac Sim's policy runner before
it is registered for the robot's firmware. Jobs fall back across instance types, can use Spot and continue from a
finished job. It needs the RL image (`IMAGES=rl infrastructure/scripts/build_images.sh`, ≈ 6 min with the cached
base), runs with internet access (Isaac Sim loads assets from NVIDIA) and needs `acceptLicence`. Check a deployment end
to end with `python infrastructure/scripts/rl_training_test.py`; compare policies on the fleet with
`run_compare.py --suite`. Design: [design.md §5.11](docs/design.md#511-reinforcement-learning-training-isaac-lab-on-sagemaker).

**Sprout walking policies** (Fauna Robotics' humanoid, trained with [fauna-lab](https://github.com/Fauna-Robotics/fauna-lab)'s HIM and
FIM PPO, pinned in the RL image): the recipes `fauna_sprout_walk` and `fauna_sprout_compliant_walk`, and `…_example` recipes that export
and score Fauna's shipped policies. A job exports the policy as Fauna's deploy bundle, checks it and scores it on 64 seeded 20 s
episodes (`tracking_score`, falls, peak current; flat and uneven ground) in a separate process, from the exported graph alone.
A request can carry `trainWallMin` (cut the training at a wall-clock limit and export the newest checkpoint), `resumeFrom` (continue a
finished job; `iterations` is the total), `initFrom` (continue a model or a shipped example; `iterations` is the extra count), `spot`,
`video` (one clip of the policy walking; off by default, and a finished training's page has a **Record Demo** button that renders it later, `POST /v1/trainings/{id}/demo`), `hyperparameters` (reward and runner settings, an allowlist) and `component` (a plugin: code
that adds an algorithm, a critic, rewards, a rollout engine or a whole pipeline to the trainer). From the command line:

```bash
rs train fauna_sprout_walk --model-name sprout_try --set iterations=700 --set numEnvs=4096 --set acceptLicence=true \
   --hp agent.algorithm.lam=0.9 --component examples/components/sprout_ppo_kl --component-params '{"beta": 0.5}' \
   --hp agent.algorithm.class_name=HIMPPOKL --set trainWallMin=75 --wait
```

Runs of a Sprout in the simulator are not available yet (the API refuses them with the reason); see [docs/extending.md](docs/extending.md#a-robot-whose-policy-is-a-deploy-bundle-the-sprout)
and [design.md §5.15](docs/design.md). The autoresearch demos for it are in [`integrations/demos`](integrations/demos/).

## Results and artefacts

| Artefact | What | Where in S3 (`s3://<DataBucket>/runs/<runId>/`) |
|---|---|---|
| Verdict | success, waypoints reached (time and error each), duration, path length, mean speed, collisions, falls, min clearance, whether the controller's claim matched ground truth | `<ep>/verdict.json` (also on the episode row) |
| Trajectory | ground-truth path on the occupancy map | `<ep>/trajectory.png` |
| Video | robot camera, MP4 (a MuJoCo episode: the front and wrist cameras side by side at 5 fps) | `<ep>/camera.mp4` |
| ROS bag | contract topics as the controller saw them, MCAP (opens in Foxglove) | `<ep>/bag_0.mcap` |
| Ground-truth trace | poses and incidents, JSON lines | `<ep>/trace.jsonl` |
| Controller log | Nav2 controller log or agent transcript | `<ep>/controller.log` |
| Recording | a MuJoCo episode recorded with `recordDataset`: joints, labels, camera frames | `<ep>/mujoco_episode.npz` |
| Instances | the generated episodes | `instances.json` |

Run artefacts expire after 180 days. Run status, episodes and chat messages are in DynamoDB (`RunsTable`).
Task logs are in CloudWatch: `/robots-sim/runs`, with streams `init/`, `sim/`, `control/`, `runner/`.

**Verdict outcomes:**
- **Episode failures** are judged from ground truth and never from the controller's own claim (timeout, missed
  waypoint, collision, fall).
- **Infrastructure failures** (no capacity, image pull, a crashed container, the simulator not becoming ready)
  are flagged separately and are retryable.

---

## Developing on a GPU dev box

The same three images run on a single GPU host under docker compose (host networking, loopback DDS), which is
the fastest loop for sim or control changes. Use a host with the pinned driver: any instance launched from the
fleet AMI, or one prepared with `infrastructure/ami/install_nvidia_driver.sh` plus a reboot.

```bash
# from your machine: ship the working tree via S3 and run a script on the box over SSM (no SSH, no open ports)
infrastructure/scripts/push_code.sh <instance-id> <DataBucket> my_script.sh 900

# on the box (inside my_script.sh):
export CODE_S3=s3://<DataBucket>/dev/code.tgz
ROBOT=quadruped CONTROLLER=nav2_waypoints TASK=waypoint_nav EPISODES=2 \
  bash /opt/robots-sim-src/infrastructure/compose/devbox_up.sh all    # build | up | down | all
# logs: /var/log/robots-sim/{sim,control,runner}.log   artefacts: /tmp/robots-sim/artifacts
```

Without `RUNS_TABLE`/`DATA_BUCKET`, the runner only logs verdicts and keeps artefacts on disk. To run several
stacks on one box, give each its own `ROS_DOMAIN_ID`, `CONTROL_DOMAIN_ID`, `SIM_CONTROL_DOMAIN_ID`, `BRIDGE_PORT`
and `CONTROL_PORT`. The control stack reaches the robot only through the plane-1 bridge pair (`bridge` service +
the control container's own bridge, design §3.8); `python scripts/bridge_check.py --bin <zenoh-bridge-ros2dds>`
checks the bridge configuration on a laptop without ROS (`pip install cyclonedds pyyaml`).

Offline tests (no AWS, no GPU):

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements-dev.txt
python -m pytest -q
(cd web && npm run typecheck)
```

---

## Costs

On-demand prices in eu-west-2; check the [AWS Pricing Calculator](https://calculator.aws/) for current figures.

| Item | When | Approx. |
|---|---|---|
| GPU instance (g4dn.2xlarge) | only while runs are active; scales to 0 about 15 minutes after the last run | ≈ $0.94 / h |
| NAT gateway | always (fleet stack deployed) | ≈ $0.05 / h + data processed |
| Bedrock | agent runs and chat sessions | per token |
| Kinesis Video Streams WebRTC | per signaling channel per month, plus signaling messages and TURN-relayed minutes while someone watches | small |
| Image builds (CodeBuild LARGE) | per build | ≈ 35 min for a full build |
| SageMaker training (`ml.g7e.2xlarge`; staging on `ml.m5.4xlarge`) | per training job, billed per second; nothing when idle | 20k SmolVLA steps ≈ 1.5 h; check the [SageMaker pricing](https://aws.amazon.com/sagemaker/pricing/) page |
| Training artefacts in S3 | per training job until deleted | 3 checkpoints ≈ 3 GB each + the published model ≈ 1 GB |
| Lambda, API Gateway, DynamoDB, S3, CloudFront | usage | small |

To stop the always-on costs, `cdk destroy RobotsSimFleet` (the platform keeps working in stub mode).

---

## Security model

- **Sign-in:** login is required everywhere. There is no self sign-up; users are created by an administrator.
  MFA (TOTP) is optional. Every API route needs a valid JWT, and CORS allows only the web app's origin.
- **Live video:** the browser gets only 15-minute, viewer-only KVS credentials for the live-view channels.
  The publisher's credentials stay in its own process, and its logs are redacted.
- **Data access:** no public data. Both buckets block public access; the site is served only through
  CloudFront (OAC); artefacts only through short-lived presigned URLs.
- **Fleet:** instances and tasks run in private subnets with no public IPs. The only ingress: control tasks to
  the simulation task's bridge (TCP 7447, per-run password) and simulation tasks to the control API (TCP 8082,
  per-run token). Debugging is through SSM. Tasks cannot reach instance metadata.
- **IAM:** least privilege. The API can only run and stop robots-sim tasks in the robots-sim cluster.
- **Ground-truth isolation:** separate ROS domain for simulator control, a separate volume for ground truth,
  and a contract audit before every run.
- **Control task role:** reads packages, models and pushed components, writes only its own recordings, calls Bedrock
  and its live-view channel; it cannot read run results or the runs table.
- **Trust model:** a deployment belongs to its users (learners and researchers in their own AWS account). Components
  are their own code and run with the control task's role like the packaged stacks; the checks on a component catch
  mistakes, not attacks. Init, sim and bridge share the simulation task's role with the runner.

---

## Troubleshooting

| Symptom | Likely cause / what to check |
|---|---|
| `GET /v1/me` says `fleet: stub` | Fleet stack not deployed, or the SSM parameter `/robots-sim/fleet/config` is missing (the API re-checks every 60 s). |
| Run stays **queued** / **capacity wait** | No GPU capacity yet. Check the ASG's scaling activities (`InsufficientInstanceCapacity`) and the G-instance vCPU quota. Add fallback types with `-c instanceTypes=…`. |
| Run failed: "task stopped before reporting" | Read the reason on the run; then `/robots-sim/runs` logs. `CannotPullContainer` → images not built (`build_images.sh`). |
| Run failed: "simulator did not become ready" | `sim/` log stream: driver mismatch (instance should log 595.58.03), out of GPU memory, missing packages (`init/` stream). |
| Camera images are noise | The sim container lacks the NVIDIA `ngx` capability: `NVIDIA_DRIVER_CAPABILITIES=all` is required (set in the image, the task and compose). |
| Robot never localises / AMCL jumps | Scene too symmetric, or a lidar ray hitting the robot itself; check `scan_finite` in the sim log (readiness needs ≥ 10% finite ranges). |
| Live view shows "Waiting for the robot camera stream" | Normal until the simulator renders. If it lasts: `control/` log lines starting with `[kvs]` (publisher started? credential or KVS errors), and `liveChannel` on the run (no free slot → no video). |
| Live view connects but stays black | The browser can't decode H.264 constrained baseline (rare), or UDP is blocked and TURN over TLS failed; try another network or browser. |
| Chat: agent never ready | Bedrock model access in the region; `control/` stream for agent start-up errors. |
| `cdk` deploys to the wrong region | `unset AWS_REGION AWS_DEFAULT_REGION`, pass `-c region=…`. |
| `cdk deploy RobotsSimPlatform` fails on `web/dist` | Run `npm ci && npm run build` in `web/` first. |

Instance-level debugging: `infrastructure/scripts/ssm_run.sh <instance-id> - <<<'nvidia-smi; docker ps'`.

---

## Limitations

- **Live video** plays at the camera rate times the simulator's real-time factor (about 4–5 fps for the rover,
  2 fps for the quadruped, at 320×240). Each run gets one of `maxInstances` channels; a run that finds none free has
  no live video. Tested in Chrome.
- **Manipulation:** fixed-base arms commanded with joint trajectories (no motion planner). A VLA works in the scene
  it was trained in. Arm episodes run at ≈0.38× real time on a T4.
- **MuJoCo engine:** arm policies only: lift tasks (a cube on a ground plane) and place tasks whose scene has a MuJoCo
  version (so far PickOrange's kitchen, `leisaac_kitchen_orange`). Contacts and rendering differ from Isaac Sim,
  which is the point of a second simulator, so a MuJoCo result does not stand for an Isaac one. Privileged components (true object poses) run only here. On Fargate,
  with no GPU, the rollout video renders the cameras on the CPU: a scripted-expert PickOrange episode took 107 s of wall
  time with it, against 7–9 s without; pass `"recordVideo": false` for a run that needs no video.
- **Sensors:** one RGB camera per view, 2D lidar and IMU per robot.
- **Legged policies** must be flat-terrain policies: Isaac Sim 6.2's policy runner has no height-scan input.
  NVIDIA's bundled Go2 policy does not turn in place (Go2's Nav2 settings account for it).
- **Demonstrations recorded in Isaac Lab** may not transfer to robots-sim; check them with the `replay` control stack
  before training on them (the SO-101 lift expert's: 4/20).
- **Real robots:** the standalone recipe ([docs/standalone.md](docs/standalone.md)) is tested against a kinematic
  stand-in robot on arm64. The arm64 control image is CPU-only.
- **One run per GPU instance;** at most `maxInstances` runs in parallel (default 2).
- **Training quotas:** one SageMaker job per instance type in the deployed account.

---

## Repository layout

| Path | What |
|---|---|
| `contracts/` | dependency-free package schemas, task instances, ground-truth scorer, contract audits, stats, map rendering |
| `packages/` | robot, scene, task, control-stack and model packages (data, not baked into images; model packages name pinned Hub checkpoints, no weights are stored here) |
| `templates/` | commented templates `scripts/new_package.py` copies (wheeled/legged robot, scene layout, task, control stack) |
| `images/sim/` | Isaac Sim 6.2 sim app: robot adapters, sensor models, ROS I/O, simulator control, observer, health |
| `images/control/` | ROS 2 Jazzy control image: supervisor, Nav2 bring-up, controllers (`nav2_waypoints`, `fm_agent`, `policy_runner` for every arm policy, `component_controller`), the strands-robots body and clock (`body.py`), policies (`policies.py`), the component loader |
| `client/` | `rs`: command line and Python SDK (runs, suites, components, datasets, training, experiments, the MuJoCo laptop tier) |
| `examples/` | components (policies, a control stack, a trainer and the privileged pick-and-place expert, from folders) and an autoresearch project with a scripted search |
| `integrations/autoresearch/` | the domain extension for sample-aws-autoresearch: manifest template, skill, and `build.py`, which packages them with the `rs` wheels for a deployment |
| `images/runner/` | episode lifecycle, simulator-control client, reporter, package fetcher (init container), robot-side plane-1 bridge |
| `images/dataset/` | converter job: MCAP bags + ground-truth traces → LeRobot v3 datasets, and the Hugging Face importer (Fargate, no GPU) |
| `images/train/` | SageMaker training image: LeRobot 0.6.1 trainer vendored from sample-lerobot-policy-finetuning-on-sagemaker (its README lists the changes) |
| `images/rl/` | SageMaker RL image: Isaac Lab 3.0 job driver, evaluator, expert recorder, parity check, robots-sim's Isaac Lab tasks |
| `images/simvla/` | SimVLA (pinned commit) with robots-sim's LeRobot bridge: its SageMaker training entrypoint and its policy server |
| `images/common/` | shared CycloneDDS loopback profile, `zenoh-bridge-ros2dds` installer (pinned) |
| `api/` | HTTP API (Lambda): catalog, runs, suites, comparison, chat, live view, datasets, trainings and sweeps, stopped-task and training-job watcher |
| `web/` | web app (React 18 + Cloudscape): Scenes, Robots, Control stacks, Models, Simulation, Suites, Datasets, Training, Sweeps, Demos, chat |
| `infrastructure/cdk/` | CDK app: `RobotsSimPlatform`, `RobotsSimFleet` and `RobotsSimTraining` stacks |
| `infrastructure/ami/` | NVIDIA driver pin for the GPU hosts (595.58.03) |
| `infrastructure/compose/` | docker compose for a single GPU dev box |
| `infrastructure/scripts/` | publish packages, build images, `install_policies.py` (train the legged robots' policies after deployment), smoke and chat tests, RL and suite tests (`rl_training_test.py`, `run_compare.py`, `api_get.py`), `cleanup.py`, `warm_fleet.py`, `make_replay.py`, SSM and dev-box helpers (`ssm_run.sh`, `push_code.sh`), the dev bench (`dev_job.py`: scripts run inside the deployed RL image without a rebuild) and the render probe of the Sprout clip (`render_probe.py`), the standalone check |
| `scripts/` | `new_package.py` (scaffold a package), `validate_packages.py` (check packages), `add_hf_model.py` (a Hub checkpoint as a model package), `make_policy_bundle.py`, `fetch_assets.py`, `bridge_check.py`, `check_final_state.py` (documents describe the current state), `check_secrets.py` (secret scan against `.secrets.baseline`), `add_user.sh` |
| `tests/` | offline tests (`python -m pytest`); `tests/fixtures/` holds a placeholder model package, not a policy |
| `docs/` | `design.md` (architecture, as built), `demos.md` (demo runbook and measurements), `extending.md` (adding scenes, robots, control stacks), `standalone.md` (control stack on its own), `security-review.md`, `ROADMAP.md` (what could come next), `autoresearch-integration-plan.md` (the AI Researcher integration and its PickOrange demo), `blog-post.md` and `demo-walkthrough.md` (the launch post draft and the steps and screenshots of its demos), `architecture.drawio` + `.png` (the architecture diagram) |

---

## Authors

- Emilio Monti ([@emilmont](https://github.com/emilmont))
- Ozan Cihangir ([@ocihangir](https://github.com/ocihangir))
- Tess Coullon ([@tesscln](https://github.com/tesscln))
