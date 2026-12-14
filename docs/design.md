# Robot Policy Workbench (robots-sim): architecture design (as built)

This document describes what is implemented and deployed. In the code it
keeps the short name `robots-sim` (the `rs` command, the `RobotsSim*` stacks, the `robots-sim/*` images and log groups,
the Python packages `robots_sim_*`, the AI Researcher extension), and this document uses that name.

Architecture diagram: [architecture.drawio](architecture.drawio) (rendered: [architecture.png](architecture.png)).

## 0. Summary

`robots-sim` is a reusable asset for simulating robots in Isaac Sim scenes. It drives them with a real-robot
ROS 2 control stack (Nav2, or a foundation-model agent on top of Nav2), scores every episode from ground truth,
runs episodes in batch on an AWS GPU fleet, and lets an operator chat with a robot's agent from a web app. Three
reference robot kinds ship with it: a **rover** (NVIDIA Nova Carter, differential drive), legged robots driven by RL
locomotion policies (Boston Dynamics **Spot**, Unitree **Go2**, Unitree **H1** humanoid) and an **arm** (SO-101, driven
by a vision-language-action model, in the LeIsaac PickOrange kitchen and a cube-lift table scene, §5.7). The same
platform trains policies on SageMaker: fine-tuning of VLAs on recorded datasets (§5.10) and reinforcement learning in
Isaac Lab (§5.11), and evaluates them on the fleet with ground truth. A second engine, MuJoCo, runs arm policies on
the same seeded episodes for a fraction of the cost (§5.13), and an autonomous AI Researcher can drive the whole loop
as its own user within a budget (§5.14).

The simulator and the control stack are **separate container images**, built, versioned and started
independently. The boundary between them is plain ROS 2 (§3):

- The simulator joins the ROS 2 graph through the Isaac Sim ROS 2 bridge, as a robot driver would.
- Four kinds of traffic cross the boundary, each kept on its own channel (§3.2):
  - **robot I/O**: ROS 2 topics on the robot domain;
  - **simulation control**: ROS 2 Simulation Interfaces services on a separate, privileged domain;
  - **evaluation**: the ground-truth trace, a file the control container cannot see;
  - **policy inference**: inside the control container (§3.6).
- Whatever runs on a real robot's embedded controller (wheel kinematics, the quadruped's locomotion policy,
  odometry) runs in the **sim-side robot adapter**. Everything that would run on a robot's companion computer
  runs in the **control image**.

A **run** is a simulation task on a GPU instance plus a control task. In the simulation task an init container and
the sim, robot-side bridge and runner containers share the task's loopback (awsvpc). The runner starts the run's
control stack as its own task on the host family the stack asks for (CPU: Fargate; GPU: its own g4dn.xlarge):
its own DDS domain joined to the robot's only by a Zenoh bridge pair that routes the robot's contract, its own
packages, uploads and role (§3.8). The simulator boots once per run and the runner resets it between episodes.
On a development box the same images run under docker compose with host networking.

Status: the rover, Spot, Go2 and H1 complete waypoint navigation, the SO-101 runs VLA policies, chat
sessions run end to end from the deployed API on the ECS fleet, and RL and fine-tuning jobs train on SageMaker (§13).

---

## 1. Scope

### 1.1 Implemented

| # | Capability | Implementation |
|---|---|---|
| F1 | Headless Isaac Sim 6.2.0 of a robot in a USD scene with sensors: RGB and depth cameras, 2D and 3D lidar, IMU, odometry with drift | `images/sim/sim_app/` |
| F2 | A real-robot navigation stack validated in sim: Nav2 (AMCL, planner, controller, costmaps, behaviours) and `robot_state_publisher` | `images/control/` |
| F3 | A foundation-model agent (Strands Agents 1.64 on Amazon Bedrock, motion through strands-robots 0.6's operator gate) that drives the robot only through contract interfaces; task mode and interactive chat mode | `images/control/robots_sim_control/controllers/fm_agent.py` |
| F4 | A **contract** per robot (what the controller may consume and emit), with a runtime audit of the live graph and a static audit of controller code before every run (fail-closed) | `contracts/robots_sim_contracts/audit.py`, `packages/robots/*/contract.yaml` |
| F5 | Ground-truth scoring out of band, seeded and reproducible task instances, aggregation (success rate with Wilson interval) | `contracts/robots_sim_contracts/{scoring,instances,stats}.py` |
| F6 | Batch: N episodes per run as one ECS task on a GPU fleet that scales from zero; verdicts in DynamoDB, artefacts in S3 | `images/runner/`, `infrastructure/cdk/stacks/fleet_stack.py` |
| F7 | Live view and recording: the robot camera streamed live to the web app over Kinesis Video Streams WebRTC (§5.6), and per episode a camera MP4 and an MCAP bag of contract topics | `images/control/robots_sim_control/{live_view,supervisor}.py`, `api/robots_sim_api/live_view.py`, `web/src/components/LiveViewPlayer.tsx` |
| F11 | Web app (Cloudscape) behind Cognito sign-in: Scenes, Robots (with their control stacks), Simulation (new run, run list, run detail with live video, episodes, artefacts, chat) | `web/` |
| F12 | Operator chat with a robot's agent through the API (messages relayed between DynamoDB and the agent by the runner) | `packages/tasks/operator_chat`, runner relay, `web/src/components/ChatPanel.tsx` |
| F13 | Manipulation (§5.7): fixed-base arms (joint trajectories, cameras on any link), table-top scenes with tracked objects (ground truth + plane-2 placement), object-in-container scoring, a VLA control stack on the GPU (SmolVLA-PickOrange), the LeIsaac PickOrange benchmark ported to Isaac Sim 6.2, external package assets fetched with pinned hashes | `adapters.py: ArmAdapter`, `objects.py`, `controllers/{arm,policy_runner,smolvla}.py`, `body.py`, `policies.py`, `packages/{robots/so101,scenes/leisaac_kitchen_orange,tasks/pick_orange,controllers/smolvla}`, `assets.py` |
| F15 | Models (§5.9): trained policies as packages (`packages/models/`, checkpoint pinned by commit + SHA-256, synced into each run); a control stack that runs a policy type loads the model the run names, so one stack is compared across models; models with their own runtime (SimVLA) behind a policy server the fleet starts for the run (openpi protocol); Control stacks and Models pages in the web app | `packages/models/`, `scripts/add_hf_model.py`, `controllers/{policy_runner,smolvla}.py`, `images/simvla/`, `web/src/views/{ControlStacksView,ModelsView}.tsx` |
| F14 | LeRobot v3 datasets (§5.8): a converter job turns the scored episodes of finished runs (MCAP bag + ground-truth trace + verdict) into a LeRobot v3 dataset, every episode and frame labelled by ground truth; started from the API or the web app, runs on Fargate | `contracts/robots_sim_contracts/dataset.py`, `images/dataset/`, `api/robots_sim_api/datasets.py`, `web/src/views/DatasetsView.tsx` |
| F16 | Model training (§5.10): SmolVLA fine-tuning on SageMaker from a dataset, smoke gate, held-out open-loop evaluation, registered as a model package | `api/robots_sim_api/trainings.py` (the stage machine and routes) with `training_store.py` (records, SageMaker backend), `training_requests.py` (request checks), `training_jobs.py` (job requests, instance types), `training_demo.py` (Record Demo), `training_views.py` (public record, media links); `images/train/` |
| F17 | Reinforcement learning (§5.11): Isaac Lab recipes trained on SageMaker with progression reels, NVIDIA's pretrained policy as reference, evaluation episodes, a parity gate in Isaac Sim's policy runner, registration as firmware models; experts that record LeRobot datasets; multi-GPU, Spot and resume | `images/rl/`, `contracts/robots_sim_contracts/{training,rl_robot}.py` |
| F18 | Comparison: paired comparison of two runs and run suites (several policies or control stacks on the same seeded episodes) | `api/robots_sim_api/{runs,suites}.py`, web Compare and Suites pages |
| F19 | Replay of a dataset in the simulator: recorded actions played open loop with the objects at each recorded start (§5.11) | `contracts/robots_sim_contracts/replay.py`, `policies.py: RecordedPolicy`, `controllers/policy_runner.py` |
| F21 | Components and experiments (§5.12, §5.13): a policy from a folder (a git path or an uploaded bundle) runs through the same loop as a catalog model; `rs` starts runs and suites, compares them, and runs an autoresearch experiment (candidate against baseline on seeded episodes, budgets, result cache, sealed seeds) | `contracts/robots_sim_contracts/component.py`, `images/control/robots_sim_control/component_source.py`, `client/robots_sim_client/`, `packages/controllers/component/` |
| F22 | The AI Researcher extension (§5.14): robots-sim as a domain extension of sample-aws-autoresearch, one robots-sim user per research project, its skill and client, every call metered against the project's budget | `integrations/autoresearch/`, `client/robots_sim_client/{api,experiment,candidate}.py` |
| F20 | Cost on every training, run, dataset and suite (one eu-west-2 price table) and an overhead director camera per episode | `contracts/robots_sim_contracts/pricing.py`, `images/sim/sim_app/director.py` |

### 1.2 Out of scope (consumers of the asset, not part of it)

- Domain applications built on top of the asset. They call the run API (§9) and read its artefacts.
- CAD→USD scene authoring. The asset consumes USD scene packages.
- Policy training beyond what §5.10 (fine-tuning on datasets) and §5.11 (Isaac Lab RL) provide. Trained policies enter
  the asset as artefacts referenced by a robot package. The Spot policy is NVIDIA's, bundled with Isaac Sim, unless a
  trained bundle is chosen.

### 1.3 Design goals

1. **Independent lifecycles.** The control image (1.2 GB compressed) is rebuilt without touching the 10.7 GB
   simulator image, and the reverse.
2. **No new protocol across the sim↔control boundary.** Only standard ROS 2 interfaces that a real robot driver
   could also provide.
3. **Swappable world provider.** The control image depends only on the robot I/O contract.
4. **Ground-truth isolation by construction** (§3.5).
5. **Robot-, scene- and task-agnostic images.** Robots, scenes, tasks and control stacks are data packages
   fetched from S3 at task start. Switching from the rover to the quadruped needed no image rebuild.
6. **Keep hard-won fixes as configuration**: DDS loopback pinning, the pinned NVIDIA driver, host-volume shader
   caches, the image-pull timeout, `NVIDIA_DRIVER_CAPABILITIES=all`.

---

## 2. Components at a glance

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
flowchart TB
    subgraph task["ECS task robots-sim-run (awsvpc)"]
        init["<b>init</b> (runner image) · python -m robots_sim_runner.fetch<br/>packages S3 → /packages · prepares /trace"]
        pk[("/packages (read-only after init)")]
        subgraph svc["start once init succeeds"]
            sim["<b>sim</b> · robots-sim/sim (Isaac Sim 6.2.0, 1 GPU)<br/>robot adapter · plane-1 driver (domain 0)<br/>plane-2 services (domain 77) · observer → /trace<br/>GET 127.0.0.1:8081/healthz"]
            bridge["<b>bridge</b> (runner image) · robot side of plane 1<br/>zenoh-bridge-ros2dds, domain 0, listens :7447"]
            runner["<b>runner</b> · robots-sim/runner (essential: its exit ends the task)<br/>episode lifecycle · plane-2 client (domain 77)<br/>scorer · reporter (DynamoDB + S3) · chat relay"]
        end
        tr[("/trace: ground truth, sim + runner only")]
    end
    subgraph ctask["control task (started by the runner): robots-sim-control-cpu on Fargate or -gpu on g4dn.xlarge"]
        control["<b>control</b> · robots-sim/control-cpu or robots-sim/control (ROS 2 Jazzy, Nav2, agent; + VLA on GPU)<br/>own packages (S3 at start) · own DDS domain 1 · control-side bridge<br/>supervisor :8082 (run token): /healthz /audit /episode/…<br/>Nav2 · controller per episode · MP4 + MCAP → S3 · KVS live view"]
    end
    cache[("host volume: Isaac Sim caches")]
    s3[("S3 runs/&lt;id&gt;/")]
    init --> pk
    pk -. read-only .-> svc
    cache --- sim
    sim <-- "ROS 2, domain 0" --> bridge
    bridge <-- "plane 1: Zenoh :7447, the contract only (per-run password)" --> control
    runner -- "plane 2 (domain 77)" --> sim
    runner -- "HTTP :8082 + token" --> control
    runner -. "RunTask / StopTask" .-> ctask
    sim --> tr --> runner
    control -- "recordings, live frame" --> s3
    runner -- "trace, verdict" --> s3
```

The control container never mounts `/trace`, never joins domain 77 and shares no DDS graph, volume or file with
the simulation side: it reaches the robot only through the bridge pair, which routes exactly the robot's contract
(§3.8). It could therefore run on another host, next to a real robot, or on an edge device.


---

## 3. Communication between the control stack and the headless simulator

### 3.1 Mechanism

- **ROS 2 bridge.** The sim app enables `isaacsim.ros2.bridge` and uses Isaac Sim's bundled ROS 2 Jazzy
  libraries through `rclpy`. It publishes and subscribes from Python in the simulation loop; there is no
  OmniGraph.
- **RMW.** Every image uses `rmw_cyclonedds_cpp` with the same CycloneDDS profile,
  `images/common/cyclonedds-loopback.xml`. It pins discovery and traffic to loopback and sets
  `MaxAutoParticipantIndex` to 100.
- **Isolation.** Each ECS task (shared loopback) or compose stack (host network) is its own isolated set of
  graphs. Inside it the robot (domain 0), the control stack (domain 1) and simulator control (domain 77) are
  separate DDS domains; only the plane-1 bridge pair joins the first two (§3.8).

### 3.2 The four planes

| Plane | Who talks | Transport | Status |
|---|---|---|---|
| 1. Robot I/O | sim ↔ control | ROS 2 topics and services; robot on domain 0, control on domain 1, joined by a `zenoh-bridge-ros2dds` pair that routes the contract only (§3.8) | built |
| 2. Sim control | runner → sim | ROS 2 `simulation_interfaces` services, **domain 77** (the control container never joins it) | built (served by the sim app itself, §3.4) |
| 3. Evaluation | sim → runner | `/trace/events.jsonl` on a task volume mounted by sim and runner only | built |
| 4. Policy inference | control stack → its model | in process, in the control container (§3.6) | built (in process) |

### 3.3 Plane 1 — the robot I/O contract

Each robot package has a `contract.yaml`. It lists the topics and services the robot provides and consumes,
plus the controller's allow-list and deny-patterns.

| Profile | Direction | Interface | Rover | Quadruped |
|---|---|---|---|---|
| core | sim → ctl | `/clock` (`rosgraph_msgs/Clock`) | ✓ | ✓ |
| core | sim → ctl | `/odom` + TF `odom→base_link` | ✓ wheel odometry with drift | ✓ leg odometry with drift |
| core | sim → ctl | `/<ns>/joint_states` | ✓ | ✓ |
| core | ctl → sim | `/<ns>/estop`, `/<ns>/estop_reset` (`std_srvs/Trigger`) | ✓ | ✓ |
| base_wheeled / base_legged | ctl → sim | `/cmd_vel` (`geometry_msgs/Twist`); a stale command (0.5 s) stops the robot | diff-drive kinematics | Spot flat-terrain RL policy at physics rate |
| sensors | sim → ctl | `/scan` (`LaserScan`, 360 beams, 10 Hz) | ✓ | ✓ |
| sensors | sim → ctl | `/<ns>/camera/front/image_raw/compressed` + `camera_info` | ✓ 320×240, 5 Hz | ✓ |
| sensors | sim → ctl | `/<ns>/imu` | ✓ 50 Hz | ✓ |
| sensors | sim → ctl | `/points` (`PointCloud2`, 3D lidar) and `/<ns>/camera/front/depth/image_raw/compressed` (depth) | — | Spot (`quadruped`) |
| control-internal | — | `/tf_static`, `/map`, `/amcl_pose`, Nav2 actions | produced in the control container | same |

**Sensor models** (`sensors.py`):

- **Odometry** is integrated from increments of the base_link pose, with a per-episode scale bias plus small
  per-sample noise, and re-anchored on teleport. PhysX centre-of-mass velocities were rejected because they
  drift sideways on turns.
- **Lidar** is a gravity-levelled 2D scanner made of PhysX `raycast_all` casts that ignore hits on the robot's
  own prims. `raycast_closest` returns the robot's own visual mesh at 0 m.
- **3D lidar** (`sensors.lidar3d`, `robots_sim_contracts.lidar3d`): channels × beams of the same PhysX casts from
  the mount (Spot: 8 channels from −30° to 0°, 120 beams, 5 Hz, 960 rays). The hits are published in `base_link` as
  the TF tree has it (planar, on the floor under the body, turned by the yaw only), so a point's z is its height above
  the floor (in the mount frame, whose TF height ignores the body's 0.65 m, Nav2 would drop a pallet's returns as
  below the floor). Nav2 gets a voxel layer on `/points` in both costmaps (marks between 0.1 and
  2 m) whenever the robot has a 3D lidar (`bringup.voxel_layer`).
- **Depth** (`cameras[].depth: {max_m}`): the RTX camera's `distance_to_image_plane`, published as a 16-bit PNG of
  millimetres (`CompressedImage`, format `16UC1; png compressed`, 0 = no return). A dataset lists depth cameras
  under `dataset.depth`; each becomes `observation.images.<camera>_depth`, a grey video over [0, max_m] with
  LeRobot's `video.is_depth_map` (and `video.depth_max_m`). LeRobot 0.6.1 loads such a dataset (2 Spot episodes,
  `20261123-134336-e6fb47`) and returns the depth frames as one-channel images in millimetres.
- **Switching sensors off** (run parameter `SENSORS_OFF`, comma-separated sensor names): the simulator does not
  publish them, the contract audit does not expect them, and Nav2 runs without their layer: the ablation of a suite.
- **Camera** is an RTX camera prim parented on the robot link. The container needs every NVIDIA driver
  capability (`NVIDIA_DRIVER_CAPABILITIES=all`): without `ngx` the denoiser is missing and frames are raw
  path-traced noise. With it, the real-time factor also rose from 0.47 to 0.96.

**Kept from the original design:**

- One URDF and one `robot_state_publisher`, on the control side. The URDF is generated from the robot package
  (base_link plus one fixed frame per sensor mount). The sim publishes only joint states and `odom→base_link`.
- Every stamp uses simulation time, and every control node sets `use_sim_time`.

### 3.4 Plane 2 — simulation control

The sim app serves the standard `simulation_interfaces` services itself (`ros_io.py`), on its own rclpy
context bound to domain 77:

- `GetSimulationState`, `SetSimulationState`
- `ResetSimulation`
- `GetEntityState`, `SetEntityState`
- `GetSimulatorFeatures`

**Why not the stock `isaacsim.ros2.sim_control` extension.** It binds to the process-wide default context, which
is the robot domain, so a controller could discover it. It also teleports an articulation as a plain Xform.

**`SetEntityState` on the robot** is an articulation-aware teleport, applied in the next physics step on the
main thread. It also resets the drive or locomotion-policy state and re-anchors odometry. The quadruped is
teleported into its standing pose with a clean policy state, and that works across episodes.

**What the runner uses** (`plane2.py`): `GetSimulationState` for readiness and `SetEntityState` for the start
pose of each episode, robots and tracked objects alike. The other `simulation_interfaces` services (spawning and
deleting entities, stepping, world loading) are not served.

### 3.5 Plane 3 — ground truth stays out of band

- **Observer.** It runs inside the sim process and samples the true base pose. It detects collisions (contact
  reports) and falls or tipping (height and tilt thresholds from the robot package). It writes JSON lines to
  `/trace/events.jsonl`.
- **Episode segmentation.** The runner writes `/trace/episode.json`; the observer tags every sample with that
  episode and emits start and end markers when it changes.
- **Volumes.** `/trace` is mounted by sim and runner only. The control container mounts no task volume: it
  fetches its own packages and uploads its own recordings (§3.8).
- **Separate domains.** The plane-2 services, including `GetEntityState`, are on domain 77, which the control
  container never joins; the robot's domain 0 reaches it only through the bridge, i.e. only the contract.
- **Audit before every run.** The runner calls the control supervisor's `/audit`: all contract topics must be
  present, nothing may match the deny patterns (`ground_truth`, `/get_entit*`, `/set_entity*`,
  `/reset_simulation`, …), and the controller source must pass the static audit. Any violation fails the run.

The control stack has its own task and role (§3.8). The containers of the simulation task (init, sim, bridge,
runner) share that task's role; the control stack never runs in it.

### 3.6 Plane 4 — policy inference

Plane 4 is not a separate process. A VLA control stack (§5.7) runs its model inside the control container, on the
GPU the simulator also uses; it talks to the robot through plane 1 only. The quadruped's locomotion policy is part of the robot adapter (Isaac Sim's
`isaacsim.robot.policy.examples` `RobotPolicyRunner` with `get_spot_spec()`: physics 500 Hz, policy 50 Hz),
not of this plane.

### 3.7 Measured performance (g4dn.2xlarge, Tesla T4)

| | Rover | Quadruped |
|---|---|---|
| Physics dt / render (control) frame | 10 ms / 50 ms | 2 ms / 20 ms (decimation 10) |
| Real-time factor in a run | 0.90–0.96 | 0.35–0.45 |
| Render + update per frame | ≈28 ms | ≈80 ms |
| Isaac Sim boot to playing (warm caches) | ≈45 s + ≈15 s stage load | similar |

SO-101 arm (LeIsaac kitchen, two 640×480 cameras at 30 Hz, SmolVLA on the same GPU): physics 1/60 s, frame
1/30 s; real-time factor 0.33 with GPU PhysX (0.56 on the CPU); SmolVLA uses 0.93 GB and infers a 50-action
chunk in ≈0.75 s (≈0.47 s with the GPU otherwise idle); the model loads in ≈13 s (not counted against the
episode).
| First run on a fresh host (RTX shader compile) | ≈1 extra minute | — |

### 3.8 Plane 1 across hosts: the control stack as an independent unit

The control stack is built to run without the simulator next to it: against a simulator on another host,
against a remote real robot, or on an edge device. On the fleet it runs as its own task on a CPU (Fargate), GPU
(g4dn.xlarge) or arm64 (Fargate Graviton) host; standalone, it runs as a plain `docker run` (`docs/standalone.md`).

**Transport: a `zenoh-bridge-ros2dds` pair** (1.10.2, the standalone release binary, pinned by SHA-256 in
`images/common/install_zenoh_bridge.sh`). Each side's ROS 2 graph stays a local DDS graph on loopback; the two
bridges carry it over one Zenoh TCP link. Rejected: `rmw_zenoh` (would replace Isaac Sim's bundled ROS
libraries), DDS unicast across the VPC (no WAN or edge reach), an SSH tunnel alone (TCP only: DDS is UDP; Zenoh
can use an SSH `-L 7447` forward, though).

| | Robot side | Control side |
|---|---|---|
| Runs | container `bridge` (runner image, `python -m robots_sim_contracts.bridge`) next to the simulator; on a real robot, next to its driver | a child process of the control supervisor (`BRIDGE_CONNECT`) |
| DDS domain | the robot's (0) | the control stack's own (1) |
| Zenoh | router, listens (`BRIDGE_LISTEN`, `tcp/127.0.0.1:7447` in-task) | client, connects; retries forever (starts before the robot, survives its restart) |
| Routes (allow-list = `contract.yaml: robot_io`) | publishers = provides, subscribers = consumes, service servers = services | the mirror image |

`robots_sim_contracts/bridge.py` builds both configurations:

- **Allow-lists are exact names.** Each entry is a whole interface name (escaped), so `/scan` does not let
  `/scan_extra` or `/x/scan` through. Ground truth, simulator control, Nav2 internals and an agent's own topics
  cannot cross; a contract topic cannot cross in the wrong direction.
- **Discovery** stays on each side's loopback (`ros_automatic_discovery_range: LOCALHOST`, our CycloneDDS
  profile). Zenoh scouting (multicast and gossip) is off: a bridge only talks to the peer it is configured for.
- **Auth.** Per-run user and password (`transport.auth.usrpwd`); the listening side checks peers against a
  dictionary file. The config and dictionary files are written mode 0600.
- **Priorities.** Commands and clock are `express` and high priority, joint states next, cameras lowest;
  `reliable_routes_blocking: false`, so a congested link never stalls commands behind images.
- **`ROS_DISTRO=jazzy`** is set for the bridge (its default, iron, has a different discovery-info type).
- The bridge routes only endpoints that ROS nodes announce on `ros_discovery_info` (any `rclpy`/`rclcpp`
  node does, Isaac Sim's included).

**Decoupled from the simulator.**

- **No shared DDS graph.** The control container runs on domain 1; the robot's topics reach it only through the
  bridges (in-task loopback, port 7447).
- **No shared volume.** The control container fetches its own packages at start (`robots_sim_contracts.fetch`:
  robot, scene, control stack, model) and uploads its own
  recordings when the runner asks (`POST /episode/upload`, after it has closed the episode's ground-truth segment,
  so an upload never counts as episode time; `runs/<id>/<episode>/`: MP4, MCAP, controller log, transcript, agent
  trace), then deletes them locally. Upload or stop failures are kept on the episode (`recordingErrors`). The
  runner records the keys with its own artefacts (trace, verdict, trajectory). The live still
  (`runs/<id>/live/front.jpg`) is uploaded by the control
  container every 2 s during an episode; `/episode/status` reports `live_at` and the runner stamps the run.
- **Per-run secrets.** The API generates, per launched task, `CONTROL_TOKEN` (bearer token of the control API,
  sent by the runner on every request; control + runner only) and `BRIDGE_PASSWORD` (both bridges only). They are
  not stored on the run, not passed to the control stack's children (Nav2, controllers, recorders) and never
  logged (the bridge's configuration dump is held back). They are ECS environment overrides, so visible to
  principals with `ecs:DescribeTasks` on the cluster. They are fresh per task and live only as long as the run.
- **Configurable endpoints.** The supervisor binds `CONTROL_BIND:CONTROL_PORT` (loopback by default; any other
  bind requires a token); the runner uses `CONTROL_URL`.
- Without `BRIDGE_CONNECT` the control stack joins the robot's DDS graph directly (a robot's own companion
  computer); without `DATA_BUCKET` it keeps its recordings on disk (compose, standalone).

**Verified.** `scripts/bridge_check.py` runs the real binary with two DDS domains on one machine: contract topics
cross in their direction; wrong-direction, prefix/suffix variants, ground truth, simulator control and
control-internal names do not; with a wrong password nothing crosses. The control-side client waits for a
robot side that is not up yet and reconnects after it restarts. `tests/test_bridge.py` covers the allow-lists of
every robot package, the configuration and the per-run fetch (and runs the binary check when
`ZENOH_BRIDGE_BIN` is set).

On the fleet (g4dn.2xlarge), through the in-task bridges: rover 2/2 waypoint episodes succeeded,
quadruped 1/1; SO-101 + SmolVLA ran 2 episodes with the usual behaviour (inference ≈0.75 s per chunk, model load
≈10 s; 2/3 and 0/3 items, within the run-to-run spread). Every recording reached `runs/<id>/<episode>/`
from the control container, the live still and the KVS live view worked, the contract audit passed, and neither
bridge's log holds the password. Images and task definition change together: deploy both before new runs start.

**The control stack in its own task.** The simulation task is init, sim, bridge and runner; the
run's control stack is a second ECS task, started by the runner (`robots_sim_runner/control_task.py`) as soon as
the runner is up, so it boots while Isaac Sim does.

```mermaid
flowchart LR
    subgraph simtask["simulation task (GPU fleet, g4dn.2xlarge)"]
        sim["sim · robot domain 0"] <--> bridge["bridge · listens :7447"]
        runner["runner"]
    end
    subgraph ctltask["control task: robots-sim-control-cpu (Fargate) or -gpu (g4dn.xlarge)"]
        control["supervisor :8082 · control domain 1 · control-side bridge"]
    end
    runner -- "RunTask / StopTask" --> ctltask
    control -- "Zenoh TCP 7447 (contract only, run password)" --> bridge
    runner -- "HTTP 8082 (run token)" --> control
```

- **Host families** (`robots_sim_contracts/hosts.py`, `controller.yaml: host: {family, memory_mib, gpu_memory_gb}`;
  default `gpu` for a stack that `requires: [gpu]` or has `runtime: vla`, else `cpu`; the validator checks the
  stack fits):

  | Family | Where | Size | Image | Placement |
  |---|---|---|---|---|
  | `cpu` | ECS on Fargate | 4 vCPU, 8 GiB, 40 GiB disk | `robots-sim/control-cpu` (the Dockerfile's `cpu` target: no PyTorch/LeRobot, 1.3 GB) | the simulation task's subnet (same AZ); any AZ if that one has no capacity |
  | `gpu` | ECS on the `robots-sim-control-gpu` capacity provider (own ASG, 0–2, g4dn.xlarge → g6.xlarge → g5.xlarge, on-demand, scale from zero) | 1 GPU, 3.5 vCPU, 14 GiB | `robots-sim/control` (≈8.6 GB) | any private subnet: GPU capacity first, AZ affinity second (`controlLink.sameAz` says what a run got) |

  Reference stacks: `nav2_waypoints` and `fm_agent` → cpu, `smolvla` → gpu. The simulation instance's GPU is
  the simulator's alone.
- **Wiring.** The runner passes the control task the run's environment, `BRIDGE_CONNECT=tcp/<its own task IP>:7447`
  and the run's `CONTROL_TOKEN` and `BRIDGE_PASSWORD`; it then polls DescribeTasks for the control task's IP and
  talks to `http://<ip>:8082`. Security groups: the control group may reach the simulation tasks on 7447 only,
  the simulation group may reach control tasks on 8082 only. The robot-side bridge listens on the task ENI.
- **Lifecycle.** The control task carries the run's `startedBy` tag and its ARN is appended to the run's
  `taskArns`, so cancel, delete (which waits for every task of the run) and log clean-up cover it. The runner stops
  it when the run ends (success, failure or SIGTERM); the stopped-task watcher stops it when the simulation task
  stops; and the supervisor exits by itself after 15 minutes without a runner request (`CONTROL_IDLE_EXIT_S`, not
  counting a request in flight). A control task that stops, cannot start, or stays unobservable for a minute fails
  the run as an infrastructure failure (retryable); a single failed DescribeTasks does not.
- **Roles.** The control task has its own role: read `packages/*` and trained models, write only its own
  recordings (`runs/*/ep-*/{*.mp4,*.mcap,controller.log,transcript.jsonl,agent_trace.json}`, `runs/*/live/front.jpg`),
  Bedrock, its live-view channels; it cannot read `runs/` (traces, verdicts) or touch the runs table. The
  simulation task's role lost Bedrock and KVS and gained RunTask on the two control task families, Describe/Stop/Tag
  on the cluster's tasks and PassRole for the control role. Known gap: init, sim and bridge share that role (ECS has
  one role per task), so they could also stop the cluster's tasks.
- **What the run records.** `controlHost` (family), `controlTask` (status, AZ, IP, image pull times),
  `controlLink` (`rttMs`: median TCP connect time runner → control, the same network path as the bridge;
  `sameAz`), and per episode `verdict.rtf` (simulated ÷ wall time while the controller ran) and
  `verdict.controlHost`. The launch timeline's control step shows the control task's state (waiting for a host,
  downloading the image, …) and its host.

**Measured on the fleet, simulation on g4dn.2xlarge, all in eu-west-2a:**

| Run | Control host | Control task: launch → running | Runner → control RTT | Episodes | Episode real-time factor |
|---|---|---|---|---|---|
| rover, `nav2_waypoints` | Fargate (cpu) | 64 s (image pull 47 s) | 0.16 ms | 2/2 succeeded | 0.90, 0.90 (in-task before: 0.90–0.96) |
| quadruped, `nav2_waypoints` | Fargate (cpu) | ready before the simulator (55 s) | 0.21 ms | 1/1 succeeded | 0.41 (in-task before: 0.35–0.45) |
| SO-101, SmolVLA | g4dn.xlarge (gpu), scaled from zero | 4 min 27 s (instance 2 min 34 s, image pull 1 min 50 s); ready before the simulator on a fresh instance (6 min 24 s) | 0.10 ms | 1 of 2 succeeded (3/3 oranges and rest pose) | 0.38, 0.38 (sharing the simulator's GPU: 0.33) |

On its own T4 SmolVLA infers a chunk in ≈0.57–0.62 s (≈0.75 s when it shared the simulator's GPU) and loads in
≈9 s. Cancelling a run stops both tasks (API, then runner); every recording still reached
`runs/<id>/<episode>/` from the control task.

**Standalone, remote robots, arm64** (the recipe: `docs/standalone.md`).

- **The control image runs on its own.** Everything a run sets is an environment variable (`ROBOT`, `SCENE`,
  `CONTROLLER`, `BRIDGE_CONNECT`, `BRIDGE_PASSWORD`, `CONTROL_BIND`, `CONTROL_TOKEN`; packages mounted with
  `FETCH_PACKAGES=0`; without `DATA_BUCKET` recordings stay on its disk). For a real robot: `USE_SIM_TIME=0`
  (every node, the controllers, the arm I/O and the bag recorder then use the robot's own stamps; no `/clock`) and
  `DDS_PROFILE=lan` to join a robot's DDS graph on its LAN directly instead of through a bridge.
- **The episode driver** `robots_sim_control.episodes` does the runner's job without a simulator: episodes from the
  task and scene packages (the same seeded instances) or a JSON file, the contract audit (forbidden names visible:
  refuse; a missing `/clock`: report), start → status → stop → upload, a JSON summary. Only the first episode
  sets the start pose; later ones keep the robot's localisation (`start: null` tells the supervisor so). Without
  ground truth, the outcome is the stack's claim.
- **The robot side for a robot of your own:** `robots-sim/bridge`, a small image (Ubuntu, the bridge binary, the
  allow-list launcher, no ROS) run next to the robot's driver; `DDS_PROFILE=lan` widens its discovery to the LAN
  (`ros_automatic_discovery_range: SUBNET`). Zenoh is one TCP port, so it also goes through an SSH forward.
- **arm64.** `robots-sim/control-cpu` and `robots-sim/bridge` are also built natively on Graviton
  (CodeBuild `robots-sim-images-arm64`, tags `<tag>-arm64`), the image an arm64 edge device (a Jetson's CPU, a
  Raspberry Pi 5, Graviton) runs. The `arm64` host family runs a run's control task on Fargate Graviton; a run picks it
  with the parameter `CONTROL_HOST=arm64` (the API checks the stack fits). The arm64 control image is CPU-only (no
  VLA environment).
- **A robot stand-in.** `robots_sim_control.kinematic_robot` publishes a mobile robot's contract on the scene's
  occupancy map (unicycle kinematics, exact odometry, ray-cast lidar, IMU, a grey camera frame, e-stop; wall-clock
  stamps): the test double of the standalone recipe and a GPU-free world provider for CI.
  `infrastructure/scripts/standalone_check.sh` runs set-up C of `docs/standalone.md` on an arm64 CodeBuild host:
  stand-in robot + `robots-sim/bridge` in one network namespace, a standalone `robots-sim/control-cpu:latest-arm64`
  in another, the episode driver, and a check of the robot's true path against every waypoint.
- **A GPU-free practice world** (`--world mujoco`, `robots_sim_control/mujoco_world.py`): the same driver with MuJoCo
  rigid-body physics instead of the unicycle. The scene package's obstacles are static boxes (the boxes the fleet's
  observer scores collisions against), the robot is one body with its footprint on planar joints driven by
  force-limited velocity actuators, and the lidar ray-casts the same boxes (within 1.5 cm of the occupancy map's
  ranges, median). `--events` writes ground truth in the observer's format, and the episode driver's `--events` cuts it
  by its own episode times and scores each episode with `robots_sim_contracts.scoring`, the fleet's scorer. The
  kinematic world writes the same events. Measured: `nav2_waypoints`, unchanged, 2/2 waypoint episodes (seed 7) in the
  MuJoCo world on Graviton CodeBuild (70 s and 46 s) and 2/2 on the fleet (67 s and 45 s).

**Verified.** The standalone check on Graviton (CodeBuild ARM, `aarch64`): two waypoint episodes
through the bridge, wall-clock stamps, no `/clock` (`USE_SIM_TIME=0`); both claimed `done` (67 s and 43 s), the
stand-in robot's true path came within 0.14–0.35 m of all six waypoints and never hit a wall; the audit reported
the missing `/clock` and nothing else. On the fleet, a rover run with `CONTROL_HOST=arm64` (Fargate Graviton,
image pull 36 s, task running 56 s after launch): 2/2 succeeded, episode real-time factor 0.91 and 0.90 (amd64
Fargate: 0.90), round trip 0.21 ms, every recording uploaded. A SmolVLA run asking for `arm64` is refused by the API
(400: the stack needs a GPU).

Per-run credentials: the run's control token and bridge password are fresh per task and passed as ECS environment
overrides (visible to principals with `ecs:DescribeTasks`). The standalone recipe has been run against the kinematic
stand-in robot, not against hardware.

---

## 4. Prior art used

| Project | How it is used |
|---|---|
| Isaac Sim 6.2.0 (`nvcr.io/nvidia/isaac-sim:6.2.0`), ROS 2 bridge, asset library | Simulator, ROS seam, Nova Carter and Spot assets, Spot policy (referenced at run time, not redistributed) |
| ROS 2 `simulation_interfaces` | Plane-2 message and service definitions |
| Nav2 (ROS 2 Jazzy) | Navigation stack in the control image; per-robot overrides in the robot package |
| strands-agents / strands-robots | Agent framework; strands-robots 0.6's `Robot.run`, `Policy`, `Body` and `Clock` for arm policies (§5.12) and its ROS command gate for the agent's motion tools (`STRANDS_ROS_ALLOW=/cmd_vel,/navigate_to_pose`) |
| Amazon Bedrock | Agent model (default `eu.anthropic.claude-sonnet-5-5`) and the agent's `look` vision tool |
| rosbag2 + MCAP | Per-episode bag of contract topics |
| Cloudscape (+ chat components) | Web app UI |
| LeRobot v3 dataset format, mcap-ros2-support | Dataset export (§5.8): the on-disk format LeRobot ≥ 0.4 loads; ROS 2 bag decoding without ROS |

| Isaac Lab 3.0 (pinned commit), rsl_rl | RL training (§5.11): tasks, PPO, pretrained reference checkpoints, video |
| LeRobot SmolVLA | VLA control stack (§5.7) and fine-tuning recipe (§5.10) |
| zenoh-bridge-ros2dds | Plane 1 across hosts (§3.8) |

---

## 5. Architecture as built

### 5.1 Images

| Image | Base | Contains | GPU | Size in ECR (compressed) |
|---|---|---|---|---|
| `robots-sim/sim` | `nvcr.io/nvidia/isaac-sim:6.2.0` | sim app (adapters, sensors, plane-1/plane-2 ROS I/O, observer, health), contracts, CycloneDDS profile | yes | 10.7 GB |
| `robots-sim/control` | `public.ecr.aws/docker/library/ros:jazzy-ros-base-noble` | Nav2, `robot_state_publisher`, rosbag2 MCAP, ffmpeg, supervisor, controllers, the control-side bridge; Python 3.12 venv with strands-agents 1.64.0, strands-robots 0.6.0, boto3; GStreamer + `kvsplugin` (built in a builder stage, §5.6); the VLA venv (PyTorch 2.7.1 cu126, LeRobot 0.6.1) and the SmolVLM2 backbone | yes (gpu control family) | 8.6 GB |
| `robots-sim/control-cpu` | same Dockerfile, `--target cpu` | all of the above but the VLA venv and the backbone (§3.8) | no (Fargate) | 1.3 GB |
| `robots-sim/runner` | same ROS base | lifecycle, plane-2 client, scorer (contracts), reporter, package fetcher (init container), robot-side plane-1 bridge (`zenoh-bridge-ros2dds` 1.10.2, §3.8) | no | 0.3 GB |
| `robots-sim/dataset` | `public.ecr.aws/docker/library/python:3.12-slim-bookworm` | LeRobot v3 converter job (§5.8): pyarrow, mcap-ros2-support, ffmpeg (SVT-AV1, x264), contracts; no ROS, no PyTorch | no | 0.85 GB uncompressed |
| `robots-sim/bridge` | Ubuntu | the robot side of plane 1 for a robot of your own (§3.8): the bridge binary and its allow-list launcher, no ROS | no | small |
| `robots-sim/train` | SageMaker PyTorch training image | SmolVLA fine-tuning (§5.10) | yes | — |
| `robots-sim/rl` | Isaac Lab 3.0 base (cached in ECR as `base-<commit>`) on `isaac-sim:6.2.0` | RL job driver, evaluator, expert recorder, parity check, robots-sim's Isaac Lab tasks, static ffmpeg (§5.11) | yes | — |

- **Base images.** The ROS base comes from ECR Public, which avoids Docker Hub rate limits in CodeBuild.
- **One Dockerfile per image.** Heavy, rarely changing layers come first. The base/app split into two
  Dockerfiles was not needed.
- **Built in-account.** CodeBuild builds the images from a source zip (§8); nothing is built with
  `docker commit`.
- **Data is not in images.** Packages are fetched from S3 by the init container. Isaac's caches (`.cache`,
  `ComputeCache`, `kit/cache`) are host volumes under `/var/robots-sim/cache/`, shared by every run on an
  instance.

### 5.2 Packages

```
packages/
  robots/rover/         robot.yaml (asset, base kinematics, sensors + mounts, odometry noise, safety)
                        contract.yaml (plane-1 map, controller allow/deny)  nav2_overrides.yaml
  robots/quadruped/     same files; sim.policy: isaacsim.robot.policy.examples / spot / physx
  robots/go2/, h1/      Unitree Go2 and H1: bundled specs go2 / h1, own Nav2 overrides
  robots/so101/         SO-101 arm: LeIsaac USD, drive, motor units, two cameras
  scenes/warehouse_demo/ generate.py (layout) -> scene.usda, map.pgm/yaml, scene.yaml (spawns, locations, obstacles)
  scenes/leisaac_kitchen_orange/, so101_table_lift/  table-top scenes: arm mount, tracked objects, director camera
  tasks/waypoint_nav/   ordered waypoints (3 of 8 locations), 360 s, tolerance 0.75 m, no collisions or falls
  tasks/inspection/     2 points with headings, then return to the dock, 480 s
  tasks/operator_chat/  interactive, requires an LLM control stack, 1 episode, scored on safety + places visited
  tasks/pick_orange/, lift_cube/  manipulation goals place and lift; object noise, the arm's start pose
  tasks/pick_one_orange/  PickOrange with one orange (Orange001) and a 60 s timeout: a curriculum step
  controllers/nav2_waypoints/  deterministic baseline: one NavigateToPose per waypoint, up to 2 retries
  controllers/fm_agent/        Strands agent: task mode or chat mode
  controllers/smolvla/         LeRobot SmolVLA policy for the SO-101; runs the model the run names
  controllers/replay/          plays a dataset's recorded actions open loop (REPLAY_DATASET)
  controllers/component/       a policy from a folder: a git path or an uploaded bundle (§5.13)
  models/smolvla_pickorange_*  four SmolVLA PickOrange checkpoints (§5.9)
```

- **Catalog.** `infrastructure/scripts/publish_packages.py` validates the packages, then uploads them and a
  `catalog.json` to `s3://<data>/packages/`. The API serves the catalog from there.
- **Extending.** [extending.md](extending.md) is the how-to for new scenes, robots, tasks and control stacks.
  The tooling behind it:
  - `scripts/new_package.py` scaffolds a package from the commented templates in `templates/`.
  - `scripts/validate_packages.py` checks it offline. The library is `contracts/robots_sim_contracts/validate.py`;
    it also runs in `publish_packages.py` and `pytest`. It catches what otherwise fails only at run time: contract
    vs simulator topics, map/obstacle/location consistency, scene × task compatibility, controller entrypoint and
    static audit.
  - `contracts/robots_sim_contracts/scenegen.py` generates a scene's stage, map and manifest from one box layout.
    `warehouse_demo` is built with it.
- **Robot assets.** `sim.usd` resolves as a URL or absolute path, then a file inside the robot package, then the
  Isaac Sim asset library (`Robot.usd_reference`). A robot can therefore ship its own USD; the package is copied
  into every run.
- **Control-stack code.** The supervisor runs `controller.yaml: entrypoint`, which must be a module in
  `robots_sim_control.controllers` (the package the static audit covers).
- **Verified extension path (dev box):** a scaffolded scene, task and control stack, and a wheeled
  robot whose USD is a file inside its package. Both passed every episode with the scaffolds unchanged.
- **Scene design:**
  - The floor is an invisible PhysX plane collider under a visual-only slab (a scaled cube collider makes a
    differential-drive robot yaw about 80° in 3 s).
  - The layout is deliberately asymmetric (in a mirror-symmetric layout AMCL jumps to the twin aisle).
- **Rover asset.** NVIDIA's Nova Carter; the Clearpath Jackal assets do not drive in a referenced stage (their wheels
  spin but the base does not move).

### 5.3 Topologies

| Topology | Status | How |
|---|---|---|
| **T1 — containers in one ECS task** | built, default | awsvpc; the containers share the task's loopback; CycloneDDS pinned to loopback |
| **T2 — containers on one host** | built (dev box) | `infrastructure/compose/docker-compose.yml`, `network_mode: host`; a unique `ROS_DOMAIN_ID` per concurrent stack |
| **T3 — split hosts** | built | the control stack in its own task, joined to the robot's graph by a Zenoh bridge pair (§3.8) |
| T4 — remote or real robot | standalone recipe | `docs/standalone.md`: the control image and `robots-sim/bridge` next to a robot driver; run against the kinematic stand-in robot |

### 5.4 Where control loops run

| Loop | Runs in |
|---|---|
| Wheel kinematics, legged locomotion policies (bundled or trained), odometry, IMU | sim adapter, at physics rate |
| Nav2 (AMCL, planner, controller), agent | control container |
| Arm joint trajectories (servo PD per physics step) | sim adapter (`ArmAdapter`); the trajectory comes from the control container |
| VLA inference | control container (GPU host) |

### 5.5 Readiness and health

The original design used ECS health checks with `dependsOn: HEALTHY`. As built, readiness is polled by the
runner instead, because a sim cold start (shader compile) would otherwise need a very long `startPeriod`:

- **Init gate.** sim, the robot-side bridge and runner start only after the init container exits with SUCCESS;
  the control container starts at once and fetches its own packages (§3.8).
- **Simulator.** The runner polls the sim's `/healthz` until it reports ready: timeline playing, sim time
  advancing, robot ready (the quadruped standing under its policy), at least 10% finite lidar ranges, and
  camera frames arriving.
- **Control stack.** The runner then polls the supervisor's `/healthz`: Nav2 lifecycle nodes active and the
  robot localised.
- **Failure classification.** A failure before the first episode is classed as an infrastructure failure
  (retryable).
- **Launch timeline (for the operator).** `GET /v1/runs/{id}` returns `launch`: the steps between "start"
  and the first episode, each with a status, what it is doing now, start/finish times and a typical duration
  (`api/robots_sim_api/progress.py`, computed on read from facts the run records):
  - *GPU instance, container images:* while the task has not started, a live `DescribeTasks` (PROVISIONING,
    image pull) and the fleet's Auto Scaling group (cached 10 s): which instance type is being launched, in which
    zone, at which stage (EC2 starting it, booting, registered), the types it falls back to in priority order, and
    the reason of failed launch attempts since the run was created (for example *no g4dn.2xlarge capacity in
    eu-west-2b*). The instance the task lands on (type, id, zone) is recorded on the run on first sight; afterwards the runner's copy of the task's
    own ECS metadata (`ecsTimes`: pull start/stop, the init container's start, finish and exit code).
  - *Simulator:* the sim's `/healthz` is served from the first line of the sim app (before Kit boots) and reports a
    start-up `stage` and its reason: Kit boot, scene load, robot and sensors, ROS 2 interfaces, physics, then
    warm-up (first camera frames, which include RTX shader compilation on a fresh instance; the robot standing up
    or settling; lidar returns). The runner copies it to the run every 5 s (`simStatus`).
  - *Control stack:* polled in parallel while the simulator boots: Nav2 lifecycle nodes active out of total,
    localisation, the arm's joint states, the live-view publisher (`controlStatus`); then the contract check.
  - *Episodes:* reset → control stack starting (a VLA loads its model) → running (simulated time of the
    timeout) → stopping → scoring and upload (`episodeStatus`).
  The web app shows it as a step list with elapsed times ticking locally, the current step in the run list, and
  tells the live-view player what the camera stream is waiting for.
- **Stopped tasks.** If a task stops without a terminal status (pull failure, OOM, instance loss), an
  EventBridge rule on ECS task-state changes invokes the platform's watcher Lambda. The watcher marks the run
  and its unscored episodes failed, with ECS's stop reason.

### 5.6 Live view (Kinesis Video Streams WebRTC)

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart LR
    subgraph ctl["control container"]
        cam["camera topic<br/>(JPEG)"] --> pub["live_view.py<br/>appsrc → jpegdec → x264enc<br/>(constrained baseline) → h264parse"]
        pub --> kvsp["kvsplugin<br/>(WebRTC MASTER)"]
        opus["silent Opus track"] --> kvsp
    end
    subgraph kvs["Kinesis Video Streams"]
        chan["signaling channel<br/>robots-sim-live-N"]
        turn["STUN / TURN relay"]
    end
    subgraph web["browser (web app)"]
        player["LiveViewPlayer<br/>KVS JS SDK SignalingClient<br/>RTCPeerConnection (recvonly) → video"]
    end
    api["API: GET /v1/live-view/{slot}/credentials<br/>15-min viewer-only credentials"]
    kvsp -- "MASTER (task role)" --> chan
    player -- "VIEWER" --> chan
    kvsp -- "H.264 media" --> turn --> player
    api -. "credentials, endpoint, TURN servers" .-> player
```

- **Slots.** The fleet stack creates one SINGLE_MASTER signaling channel per concurrent run (`maxInstances`
  of them, `robots-sim-live-0…`). The API gives each new run a slot no active run holds, as `KVS_CHANNEL`,
  and stores it on the run header (`liveChannel`). A run without a free slot, or with `liveView: false`,
  runs without video.
- **Publisher.** `images/control/robots_sim_control/live_view.py` runs in its own process, started and
  supervised by the control supervisor, so a crash in the native WebRTC stack never touches Nav2 or the
  controller. It subscribes to the robot's camera topic and pushes the JPEG frames into a GStreamer pipeline
  that ends in `kvsplugin` (from aws-samples/amazon-kinesis-video-streams-demos, which pins KVS WebRTC C SDK
  v1.7.3 and producer-c v1.4.0).
  - **Build.** A Dockerfile builder stage on the same base image builds the plugin. The plugin and its
    library closure (13 MB, including its own OpenSSL 1.1) go to `/opt/kvs`. They are on `LD_LIBRARY_PATH` and
    `GST_PLUGIN_PATH` for the publisher process only.
  - **Video format.** H.264 constrained baseline, with SPS/PPS before every IDR, so every browser decodes it
    and a viewer can join mid-stream.
  - **Silent audio track.** With a video-only pipeline, the plugin segfaults on the first viewer offer, so a
    silent Opus track is always fed to it. For the same reason, every real audio sink is ranked out
    (`GST_PLUGIN_FEATURE_RANK`): the plugin's per-viewer receive pipeline would otherwise crash in a container
    without a sound device.
  - **Credentials.** The plugin reads only static credentials from the environment. The supervisor resolves
    the task role's credentials from the ECS container endpoint (or the instance role on a dev box), passes
    them to that one process, and restarts it 15 minutes before they expire. A crashed publisher is restarted
    with back-off (5, 10, 30, 60 s).
  - **Log redaction.** The plugin dumps request headers, including the session token, on HTTP warnings. Its
    output goes through redaction (header values and any long base64 run) before it reaches the log.
- **KVS streams.** Even with `enable-streaming=false`, the plugin describes a KVS *stream* named after the
  channel, and creates it if it is missing. The fleet stack therefore owns one stream per slot (retention 0,
  nothing is ingested), and the task role has no `CreateStream` permission.
- **Viewer:**
  - `GET /v1/live-view/{slot}/credentials` assumes `LiveViewViewerRole`. That role, trusted only by the API
    role, can only ConnectAsViewer, DescribeSignalingChannel, GetSignalingChannelEndpoint and
    GetIceServerConfig on the slot channels.
  - The endpoint returns 15-minute credentials, the WSS endpoint and the TURN servers. The API's own role and
    the publisher's role are never handed out.
  - The channel ARNs and the viewer role reach the API through the fleet config (`liveView` in
    `/robots-sim/fleet/config`).
  - `LiveViewPlayer` re-offers every 10 s until the publisher answers, because a SINGLE_MASTER channel drops
    offers made while no master is connected. It re-fetches credentials after 10 minutes.
- **Network.** The publisher is in a private subnet behind NAT, with no inbound rules. Media flows over STUN
  server-reflexive candidates or the KVS TURN relay.
- **Testing.** `infrastructure/scripts/live_view_test.py` follows the browser's path with a real Chrome
  (Playwright channel `chrome`). Playwright's bundled Chromium has no H.264 decoder. aiortc negotiates ICE
  with this SDK version but never gets media.

### 5.7 Manipulation (fixed-base arms, VLA control)

**Reference benchmark.** LeIsaac's PickOrange (SO-101 arm, Lightwheel kitchen, three oranges and a plate),
ported from Isaac Lab on Isaac Sim 5.1 to the robots-sim simulator on Isaac Sim 6.2, driven by
`wsagi/SmolVLA-PickOrange` (SmolVLA 450M fine-tuned on the 60 LeIsaac demonstrations; published 8/15 oranges on
LeIsaac). A fine-tuned VLA works only in the scene it was trained in, so the benchmark scene was imported rather
than expecting the model to generalise to another table.

**What was reproduced from LeIsaac verbatim:** the robot USD and its mount pose; implicit PD drives
(stiffness 17.8, damping 0.6, effort and velocity limits 10); self-collisions and 4/4 solver iterations; the
fixed root link; 1/60 s physics with one action per step; GPU PhysX; the PhysX contact settings
(`bounce_threshold_velocity` 0.01, `friction_correlation_distance` 0.00625); both cameras' parent links,
offsets (`convention="ros"`), focal lengths and apertures, 640×480 at 30 Hz; the dome light (0.75 grey, 3000);
±3 cm object randomisation; the gripper effort rule (nearest object's mass / 0.15); the joint-unit
calibration (USD joint range ↔ LeRobot motor range); the training prompt; the success test `task_done` (all
oranges within ±0.10 m x/y and ±0.07 m z of the plate, and every joint within 30° of the rest pose).
Not reproduced: the front camera's per-episode pose randomisation (±2.5 cm, ±2.5°).

```mermaid
sequenceDiagram
    participant R as runner
    participant S as sim (ArmAdapter, objects)
    participant C as control (smolvla, GPU)
    R->>S: SetEntityState(robot) - joints to init
    R->>S: SetEntityState(Orange001..Plate) - randomised poses
    R->>C: POST /episode/start
    C->>C: load SmolVLA (about 20 s), then ready.json
    R->>R: episode clock starts when the stack is ready
    loop every control step (Robot.run, §5.12)
        S-->>C: /so101/joint_states, front + wrist JPEG (30 Hz)
        C->>C: the policy acts (a chunk model infers once per chunk, about 0.75 s on a T4; the arm holds)
        C->>S: /so101/joint_trajectory (the step's points, one per 1/60 s physics step)
        S->>S: one point per physics step, then hold
    end
    S-->>R: trace: objects + joint angles (10 Hz)
    R->>R: success test each second (end_on_success) or timeout
```

**Design choices.**
- *A VLA is an ordinary control stack.* It runs in the control container, reads plane-1 topics and sends
  joint trajectories, so the contract audit, recording and isolation work unchanged. Its weights are a model
  package (§5.9), synced into the run; what every model of the kind shares (SmolVLA's SmolVLM2 backbone) is baked
  into the control image at a pinned revision (`fetch_models.py`); the container runs offline from the Hugging
  Face Hub. Its Python environment (`/opt/vla`: PyTorch 2.7.1 CUDA 12.6, LeRobot 0.6.1, the trainer's version, §5.10) is separate from the agent's.
- *Asynchronous by default, lock-step on request.* LeIsaac pauses the simulation while the policy infers. Here the
  simulator keeps running and the arm holds its last target, which is what a real arm does. The run parameter
  `LOCKSTEP=1` switches an arm's simulation to the benchmark mode (`pause_between_trajectories`) for that run: time
  advances only through the control steps the policy wrote, so the episode does not depend on how long inference takes
  (the wait for a trajectory is bounded by `LOCKSTEP_MAX_WAIT_S`, 120 s). `POLICY_DELAY_S` adds wall time before each
  chunk inference to show the difference. Measured on the SO-101 lift (SmolVLA `lift_smolvla_scripted`, 10 seeded
  starts each, suite `20261126-150110-774b`, $2.03): in real time 8/10 with no added delay and 10/10 with 3 s; in lockstep
  1/10 at both delays, with the same episode verdicts (no discordant pair). Lockstep removes the dependence on latency,
  but this model was trained on real-time data, where the arm keeps moving towards its last target while the next chunk
  is inferred, and does worse without that motion; benchmark it in the mode its training data was recorded in.
  Lockstep runs seed the policy's sampling per episode (`seed × 1000 + index`, PyTorch and NumPy) and turn on PhysX's
  enhanced determinism. Two lockstep runs of SmolVLA on the same three starts then gave the same verdicts, with actions
  within a few motor units of each other; they are not identical to the step, because the simulation keeps running
  while the control stack loads its model before the first action (the first chunk came at 11.9 s and 12.9 s of
  simulated time).
- *GPU sharing.* The control container uses the simulator's GPU: under compose both services reserve it; on the
  fleet Docker's default runtime is nvidia (launch template) and the control container sets
  `NVIDIA_VISIBLE_DEVICES=all` while ECS assigns the GPU to the sim container. SmolVLA takes about 1.1 GB.
- *Ground truth.* The observer records every tracked object's position and the arm's joint angles; the
  scorer and the runner's early end use the same `first_success` test.
- *External assets.* The LeIsaac USDs are not committed: `assets.yaml` pins URL + SHA-256; publishing fetches
  them into the package's `fetched/` folder and uploads them with it.
- *Port findings.* The world-to-root-link fixed joint must be defined under the root link (Isaac Lab's
  layout): defined beside it, PhysX does not treat it as the articulation's root joint and the base floats off
  its mount. Validated by rendering dataset joint states and comparing with the dataset's frames
  (`cam_probe.py --q-motor`). The kitchen's cabinet doors are dynamic bodies with triangle-mesh colliders;
  PhysX falls back to convex hulls (as in Isaac Lab).

**Robustness randomisation** (`contracts/robots_sim_contracts/randomisation.py`). A manipulation task declares
its ranges once, in `task.yaml: randomisation` (lift_cube: cube yaw ±0.4 rad, light intensity ×0.5–1.5, each robot
camera's mount ±1 cm per axis and ±0.05 rad per angle). The ranges are level 1; a level scales them (0.5 halves
every range, the light range around 1). The package validator checks the keys and bounds.

| Where | Level from | Object yaw | Lights | Camera mounts |
|---|---|---|---|---|
| robots-sim run | run parameter `RANDOMISATION` (0–2, default 0) | in the episode's instance (the runner places the object) | simulator: every `UsdLux` light's intensity × the factor | simulator: each camera's local pose offset in its parent link |
| Isaac Lab job | request field `randomisation` → `ROBOTS_SIM_RANDOMISATION` | the task's reset event (`pose_range` yaw) | recorder: the scene's lights, shared by all environments (the factor changes when environment 0 starts an episode) | recorder: each environment's camera prims |

Per episode the values are drawn from the run's seed and the episode index (`sample`, `camera_offsets`), so two
runs with the same seed and level meet the same episodes and the same values. The object noise
(`instances.object_noise_m`) is part of the task's episodes and does not depend on the level. In robots-sim the
lights and camera offsets travel in the runner's ground-truth episode marker (`/trace/episode.json`); the observer
reads them and the simulator applies them on change (`sim_app/randomise.py`); the control stack's copy of the
instance has no `randomisation` field. The recorder stores each episode's values with its start, and
`meta/replay.json` keeps the recorded yaw, so a replay places the cube as recorded. The scripted expert closes the
jaw across the turned cube's faces. A suite measures a robustness curve: one policy per level as variants (arm suite
form "Randomisation levels", or `run_compare.py so101:<model>@smolvla+RANDOMISATION=0.5=half`).

### 5.8 LeRobot v3 datasets

A **dataset** is the scored episodes of one or more finished runs of one robot, converted into the
[LeRobot](https://github.com/huggingface/lerobot) v3 format (`codebase_version: v3.0`, LeRobot ≥ 0.4) by a job,
so simulated rollouts can train or fine-tune policies with LeRobot's own loaders. Observations and commands come
from the episode's MCAP bag (what the robot saw and was told, plane 1); the labels come from the ground-truth
trace and the verdict (plane 3). The robot never saw the labels, and the dataset never contains ground-truth
state as an observation.

Feature names follow the strands-robots recording (`observation.state` and `action` named `<joint>.pos`,
`observation.images.<camera>`), and an arm dataset that stores motor units carries `meta/units.json` in the library's
form (`units: lerobot`, per joint the stored range, its radians and the LeRobot norm mode), so a library `Policy`
trained on it reads state and action in the units the dataset stores. Every frame also carries `time.measured`, the
library's field for when the observation was read (here the stamp of the joint-state sample the frame holds, seconds from
the episode's first frame), so a held or stalled sample shows. The other way round, a dataset recorded on a real SO-101 with
strands-robots (`Robot.run(record=...)`) has the features the simulated SO-101 exports (checked by the importer's
layout match, `tests/test_components.py`), so it can be imported from the Hub, trained on and evaluated here. And a robots-sim
dataset replays in the library as it is: `Policy("<dataset>?episode=n")` reads `meta/units.json` and plays the episode on
the library's own SO-101 (`tests/test_dataset.py`), the path a real arm's replay takes. A dataset
made from component runs lists each component's bundle, repository and commit (`components`). The validator checks that a robot package's
motor-unit ranges equal the registry's joint limits (§5.12).

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart LR
    ui["web app / client<br/>POST /v1/datasets {runs, onlySuccess, fps, vcodec}"] --> api["API<br/>check the runs: finished, one robot,<br/>robot.yaml dataset, recordDataset (arms)"]
    api -- "dataset item (queued)" --> ddb[("RunsTable<br/>dataset#id / #dataset")]
    api -- "RunTask on Fargate, DATASET_ID" --> job["converter job<br/>robots-sim/dataset"]
    s3r[("S3 runs/id/ep-NNN/<br/>bag_0.mcap · trace.jsonl · verdict.json<br/>instances.json · packages/robots/")] --> job
    job -- "status, progress, summary" --> ddb
    job --> s3d[("S3 datasets/id/<br/>dataset/ (LeRobot tree) · name.tar")]
```

**What a robot exports** is declared in its package (`robot.yaml: dataset`, checked against the contract by the
validator): the dataset `fps`, LeRobot's `robot_type`, the state and action streams and the cameras.

| Robot | `observation.state` | `action` | Images | fps |
|---|---|---|---|---|
| so101 | `/so101/joint_states`: 6 × `<joint>.pos` in LeRobot motor units (`base.motor_units`) | the joint target being played (`/so101/joint_trajectory`), motor units | `front`, `wrist` 640×480 | 30 |
| rover, quadruped | `/odom`: x, y, yaw, vx, wz (the robot's own odometry, with drift) | `/cmd_vel`: vx, vy, wz; zero once older than `cmd_timeout_s` | `front` 320×240 | 5 |

The so101 layout is LeIsaac's (`LightwheelAI/leisaac-pick-orange`: motor units, `observation.images.front` and
`.wrist`, 30 fps), so a dataset exported here fine-tunes the same policies the control image runs.

**Conversion** (`images/dataset/robots_sim_dataset/`):
- *Bag.* Decoded with the message definitions rosbag2 stores in the MCAP (`mcap-ros2-support`), so the image has
  no ROS. The bag is recorded with `--use-sim-time`: its times are simulated time, the trace's clock. A message
  is timed by its header stamp (when it was sampled or rendered); a command, which has none, by its log time.
- *Resampling.* Every stream is sampled on a fixed grid at `fps` by zero-order hold (the latest message at or
  before the frame time): what the robot itself had at that moment. A trajectory's target at time t is the point
  the simulator is playing (one point per physics step after it arrived, then hold; a new trajectory replaces
  it). Before the first trajectory the arm holds its state.
- *Window.* From the first command (a VLA loads its model and Nav2 plans before anything moves; `trimIdle`, on by
  default) to the end of the bag or of the trace's episode segment, whichever comes first.
- *Package.* The runner uploads the robot package it ran with (`runs/<id>/package/`); the converter reads the
  dataset layout, joint units and rest pose from that snapshot (else, for older runs, from the published
  package). A run whose package declares another layout than the first run's is skipped.
- *Labels.* Per frame: `next.reward` is ground-truth progress (items in the container / items; waypoints reached
  / waypoints); `next.success` says the episode's ground-truth success has been reached (the scorer's own
  `first_success` time; all false in a failed episode); `next.done` marks the last frame. Per episode in
  `meta/episodes`: `success`, `failure_reason`, the verdict's metrics (`verdict/*`) and provenance (`source/*`:
  run, episode, seed, control stack, simulated start). Failed episodes are kept, labelled, unless `onlySuccess`
  is set: they are the negatives a reward model or a success classifier needs.
- *Writer.* The v3 layout is written with pyarrow and ffmpeg, without PyTorch: `meta/info.json`, `stats.json`
  (min, max, mean, std, count, q01…q99; images per channel in [0, 1], sampled as LeRobot samples them),
  `tasks.parquet` (the instruction), `meta/episodes/…parquet`, `data/chunk-XXX/file-YYY.parquet`, and one MP4 per
  camera with the episodes concatenated (`from_timestamp`/`to_timestamp`), rotated at LeRobot's file-size limits.
  Videos use LeRobot's encoder settings: AV1 (SVT-AV1, GOP 2, CRF 30) by default, H.264 on request, and H.264
  for frames under SVT-AV1's 64-pixel minimum.
  - *Exact frame times.* The MP4s use a time scale of 1000 ticks per frame. With ffmpeg's default (a 1/1000 s
    movie time scale), concatenation shifted every later episode of a file by up to 1 ms, which LeRobot's
    0.1 ms timestamp tolerance rejects. Found with Debian's ffmpeg 5.1 (the image's); ffmpeg 9 did not show it.
- *Skips.* An episode without a verdict, bag, instance or trace, with a camera missing from the bag, too short,
  or that fails to convert for any other reason (a truncated bag, an encoder error) is skipped with its reason,
  and nothing of it reaches the dataset (an episode is committed only once its videos are encoded and checked) (in the dataset's summary and `meta/robots_sim.json`). The job fails only if
  no episode is left.

**Recording for a dataset.** The mobile robots' bags already hold their camera. An arm's two 30 Hz VGA cameras
are left out of its bag (≈0.5 GB per episode; the MP4 covers what an operator needs). A run started with
`recordDataset: true` sets `RECORD_DATASET=1`, and the supervisor then also bags the cameras the dataset reads
(≈5 MB per simulated second). The API refuses to export an arm run recorded without it.

**Job and access.** One Fargate task per dataset (4 vCPU, 16 GB, 100 GB ephemeral storage) on the fleet cluster,
next to the GPU capacity provider; the cluster's default strategy is unchanged. The task role reads `runs/*` and
`packages/*`, writes (but can't read back or delete) `datasets/*`, and can get and update only `dataset#…` items;
its updates are conditional on the item existing and not being deleted, so a deleted dataset is never recreated.
A job stops itself after `JOB_TIMEOUT_S` (6 h), and the API runs at most `MAX_ACTIVE_DATASETS` (4) conversions at
once. The stopped-task watcher marks a
dataset failed if its task stops without a terminal status; a dataset deleted while converting has its job
stopped first and is purged by the watcher once the task has stopped (as runs are). Datasets don't expire (run artefacts do, after 180
days). The same converter runs by hand on a local copy of the bucket or on a dev box's `/artifacts`
(`python -m robots_sim_dataset.job --source … --robot … --run … --out …`).

**Limits.** Frame timestamps are float32, as LeRobot stores them: beyond ≈2048 s per episode (a long chat
session) they lose the 0.1 ms precision LeRobot's video lookup expects; the job logs a warning for such episodes.

**Imported datasets.** A public LeRobot dataset on the Hugging Face Hub can be mirrored into the data bucket
(`POST /v1/datasets` with `hub` instead of `runs`; web app: **Datasets → Import from Hugging Face**, or **Mirror it
here** next to a model's training data). It lands in the same `datasets/<id>/dataset/` tree as an export, so
everything downstream (download, training) treats both alike.
- *Pinned.* The API resolves the revision (default `main`) to a commit before it starts the job; the job downloads
  that commit, so the mirror is what the user was shown even if the branch moves. One mirror per commit (409
  otherwise; a failed import does not count).
- *Checked before the job.* Public only (gated and private datasets are refused: no Hub token is stored yet), a
  `meta/info.json` with `codebase_version` v2.1 or v3.0, at most `MAX_IMPORT_GIB` (60) in total.
- *Verified.* Every file is checked against the Hub's record: SHA-256 for LFS files, the git blob id for the rest.
  One file that does not verify fails the import. Only `meta/`, `data/`, `videos/`, `images/` and the card
  (`README.md`, for attribution) are fetched.
- *v2.1 → v3.0 without re-encoding.* v3.0 allows one episode per file, so a v2.1 dataset's per-episode parquet and
  MP4 files are renamed, not rewritten, and only the metadata is generated (`info.json`, `tasks.parquet`,
  `meta/episodes`, `stats.json`: numeric statistics recomputed exactly, with the quantiles v2.1 lacks; image
  statistics aggregated from the dataset's per-episode ones). Then every episode's rows and global index, and every
  video's frame count, are checked.
- *Matched to robots.* The item records `compatibleRobots`: the robots whose export layout (state and action
  names, camera keys) the dataset has, i.e. a policy trained on it gets the same inputs from that robot here, and
  `robotFit` with the reasons for the others. `LightwheelAI/leisaac-pick-orange` matches `so101`;
  `lerobot/svla_so101_pickplace` (cameras `up`/`side`) matches none but is importable.
- *Licence.* The licence the Hub declares is recorded and shown; it is the dataset's, not this platform's.
  No archive is written (the dataset is one download away on the Hub).

Checked on the real `LightwheelAI/leisaac-pick-orange` (v2.1, 60 episodes, 698 MB, 3 min on a laptop): LeRobot 0.4.4
loads the converted mirror, and every compared frame (state, action, both decoded cameras, task) and the statistics
equal those of `MasterProject2026/leisaac-pick-orange-v3`, an independent v3.0 conversion of the same demonstrations.

**Mixtures.** `POST /v1/datasets {mix: [{dataset, episodes?}]}` (`rs dataset --mix A B:20`) makes one dataset of up
to 8 finished ones: each gives its first `episodes` episodes (all by default), so the proportions are set by these
counts. The API checks the sources are finished, fit a common robot and share a frame rate; the job
(`images/dataset/robots_sim_dataset/mix.py`) checks their features match. Nothing is decoded: each source data file
an episode uses is filtered to the chosen episodes and rewritten with new episode, frame and task indices; each video
file is copied unchanged under a new file index, and the episode keeps its timestamp span in it. Episodes keep their
per-episode statistics and robots-sim columns, plus `mix/source` and `mix/source_episode`; global statistics are
aggregated from the chosen episodes'. LeRobot 0.4.4 loads a mixture with every episode's frames aligned, including an
episode whose span starts in the middle of a shared video file (`tests/test_dataset.py`).

**Verified offline** (`tests/test_dataset.py`, with synthetic rosbag2-style bags and traces): LeRobot 0.4.4's
`LeRobotDataset` loads the result (AV1 and H.264, rotated files, episode subsets, `delta_timestamps` action
chunks, a `DataLoader` batch); every decoded video frame of every episode is the camera frame recorded at that
time; the labels match the scorer; a truncated bag or an encoder failure skips only that episode; the job
(with fake DynamoDB and S3) uploads and reports, and writes nothing once its dataset is deleted. Also converted
inside the built image.

### 5.9 Models: one control stack, swappable policies

A **model** is a trained policy, packaged like robots and scenes (`packages/models/<name>/`): `model.yaml`
(policy type, robots and tasks it was trained for, interface, inference settings, source, training data, the
author's reported result) and `assets.yaml`, which pins every checkpoint file by Hugging Face commit and SHA-256.
The weights are `local: false`: they never reach the machine that publishes. Publishing checks the bucket for them
(an object's `sha256` metadata must be the pinned hash) and starts the in-account CodeBuild project
`robots-sim-mirror` for any that are missing (`infrastructure/scripts/mirror_assets.py`: download from the pinned
URL, verify, upload; an object uploaded before without the metadata is hashed in place instead). It waits, re-checks
and fails before writing the catalog if one is still missing. The small files (`config.json`, processors) are
fetched locally so the validator checks each checkpoint against its `model.yaml`. The control container fetches the
run's model with its other packages at start (§3.8). A **control stack** that runs trained policies declares
the policy types it runs and a default (`controller.yaml: models`). A run names a model (`"model"`), the API checks
that the stack runs its policy type and that it was trained for the run's robot, and the stack loads it
(`MODEL`). Swapping the model changes nothing else: robot, scene, task, seed (so the episodes) and the stack's code
stay the same. The verdict and LeRobot exports record the model. Model training will add models of its own the
same way (a package pointing at the trained checkpoint).

**Reference models** (SmolVLA, 450M, for the SO-101 in LeIsaac's PickOrange; all four have the stack's exact
interface, verified by loading each with LeRobot 0.4.4, and again with 0.6.1 (§5.10), and inferring an action chunk):

| Model | Source (pinned commit) | Trained on | Reported by its author |
|---|---|---|---|
| `smolvla_pickorange_15k` (default) | `wsagi/SmolVLA-PickOrange` main | 60 LeIsaac teleoperation demos, 15k steps | 8/15 oranges, 2/5 full rounds (Isaac Sim 5.1) |
| `smolvla_pickorange_30k` | `wsagi/SmolVLA-PickOrange` ckpt-30k | the same run, 30k steps (overfit) | 4/15 oranges, 0/5 |
| `smolvla_pickorange_mp_v2` | `MasterProject2026/pick-orange-v2` | the same 60 demos (LeRobot v3 conversion), an independent training run | not reported |
| `smolvla_pickorange_mimic` | `MasterProject2026/pick-orange-mimic` | LeIsaac's Mimic-generated demos | not reported |

The first two isolate the weights (same data, recipe and statistics, different training length) and come with a
published ranking to reproduce; the other two vary the training run and the data. Considered and left out:
the same author's ACT and Diffusion Policy checkpoints for PickOrange (the stack runs both policy types, §5.10; they
were trained with another LeRobot version), the "subtasked"
SmolVLA variants (trained on sub-task prompts, so they need a controller that sequences prompts), and X-VLA,
π0.5, GR00T and StarVLA checkpoints (other inputs, sizes or runtimes).

`scripts/add_hf_model.py <repo> [--branch|--revision] --name … --robot …` writes a model package from a Hugging
Face checkpoint: the pinned assets and a `model.yaml` filled from the checkpoint's `config.json`.

**Models imported by API.** `POST /v1/models {hub, revision?, robot, name?, task?}` (`rs model import`) does the same
without a release: the API resolves the revision to a commit, reads `config.json` to write `model.yaml`
(`contracts/robots_sim_contracts/hub_model.py`), refuses gated or private repositories, checkpoints over 20 GiB and
policy types no control stack here runs for the robot, and starts the dataset job image's model mirror
(`MODEL_IMPORT=<name>`). The mirror downloads each file LeRobot loads, checks it (SHA-256 for LFS files, the git blob
id for the rest), uploads it to `models/hub/<name>/fetched/`, and writes `model.yaml` last. Once it has succeeded the
model is in the catalog like a trained one (runs fetch it with `MODEL_PREFIX`); `DELETE /v1/models/{name}` removes its
files.

**Models behind a policy server.** A model package can name a server instead of holding weights
(`policy_type: openpi_server`, `server: {url | url_env}`; the validator checks the URL and units). The `policy_server`
control stack (GPU host family, see below) sends each observation (the robot's cameras, its joint state in motor units or
radians, the instruction, under the keys the package's `interface` maps them to, images optionally resized) over
openpi's WebSocket protocol and plays the returned action chunk in the LeRobot stack's loop
(`remote_policy.py`, `openpi_wire.py`: msgpack with NumPy arrays encoded as `openpi_client.msgpack_numpy` does, so
openpi's `serve_policy.py` and its clients interoperate). A run gives the address with the parameter
`POLICY_SERVER_URL` (validated `ws://` or `wss://` URL, forwarded to the control task; the run form asks for it when
the stack is picked). The server must be reachable from the fleet's private network (control tasks may connect out).
`robots_sim_control.serve_policy` serves any LeRobot model package with these keys (the package
`remote_lerobot_so101` maps the SO-101 onto them); tests run the stack's policy against it over a real WebSocket.

**Policy servers on the fleet.** A model whose package (or registered training result) names a server image
(`server: {image: simvla}`) gets its own GPU task for the run: the fleet stack defines one task family per server
image (`robots-sim-policy-<image>`, `POLICY_SERVERS` in `fleet_stack.py`), placed on the control GPU capacity
provider, which scales to zero like the rest of the fleet. The runner starts it before the control task
(`lifecycle.start_policy_server`), waits for its address and passes `ws://<ip>:8000` to the control task as
`POLICY_SERVER_URL`; the control task fetches only the model's `model.yaml` (the server holds the weights). Only the
run's control tasks reach the port (a rule of the control security group to itself). The server task reads the model
from `MODEL_PREFIX` like a control task, and stops with the run. A server image the fleet defines no family for runs too:
a model can name any image of the account's ECR (`server: {image: robots-sim/<name>[:tag], command: [...]}`), and a run
can try a model on another build with the parameter `POLICY_SERVER_IMAGE`. The runner then registers a task definition
from the fleet's server template (`serverTemplate`: the SimVLA server's task, its image and entrypoint replaced; once per
image and command, family `robots-sim-policy-image-<hash>`) and starts that, so a new server needs an image push and no
deploy. Measured: SimVLA run this way (`POLICY_SERVER_IMAGE=robots-sim/simvla:latest`) lifted 2 of 3 seeded starts, its
task made from the template on the first run. Measured on the SimVLA server (`g4dn.2xlarge`, T4):
5.5 min to pull the 18 GB image (compressed) on a fresh instance, then about 300 ms per 30-action chunk.

**SimVLA** (0.5B, [arXiv 2602.18224](https://arxiv.org/abs/2602.18224)) is the non-LeRobot policy robots-sim serves
this way. It was chosen as the smallest model that reaches at least 80 % of the best published result on every
benchmark it reports (LIBERO, LIBERO-Plus, SimplerEnv, RoboCasa; vla-eval leaderboard of 20 Oct 2026: its worst
metric is 84 %; π0.5 is at 58 % on SimplerEnv WidowX, X-VLA at 78 % on LIBERO-Plus). Image `robots-sim/simvla`
(`images/simvla/`): SimVLA's own code at a pinned commit, unchanged, built on the `robots-sim/train` image, with the
SmolVLM-500M-Instruct backbone baked in at a pinned revision; robots-sim adds a LeRobot v3 reader, a joint-space
action space for the robot's joints, the training entrypoint and the openpi-protocol server (`robots_sim_simvla`).
The build runs a self-test (model built, one training step, a save, a reload, a served chunk).

The control stack's arm loop waits for a frame from every camera rendered after the previous chunk. A camera the
renderer stops delivering (a wrist camera pressed into the table returns no frame) is used at its latest frame, with
a log line; the episode ends only when no camera has a new frame for 30 s. The simulator counts the renders that gave
no frame per camera (`image_drops` in its health). The `policy_server` stack needs no GPU but runs on the GPU host
family: on a Fargate control task the SO-101's wrist frames (640 × 480 JPEG at quality 95, several hundred kB when the
camera is close to the textured table) were lost in 28 of 30 episodes of a SimVLA run, while the GPU family's
control tasks lost none in the same suites. The robot-side bridge also gives the lowest Zenoh priority, where the
cameras are, a 16-batch queue and 200 ms for a fragmented message (Zenoh's defaults: 2 batches, 50 ms).

Trained models (§5.10) are models too, but they live in the runs table and S3, not in `packages/`: the API merges them
into the catalog, and a run that picks one passes `MODEL_PREFIX` (where its training job published it), from which
the control container fetches it like a package.

### 5.10 Model training (SageMaker)

**Vocabulary** (the UI uses it the same way). A **policy** is an architecture and its code (SmolVLA, ACT, π0.5;
LeRobot's `policy.type`): what a control stack runs (`models.policy_types`) and what a recipe trains. A **model** is
one trained checkpoint of a policy, pinned to its weights: what a run picks. A **base model** is the checkpoint a
fine-tune starts from. A **recipe** is a policy's training settings. A **training job** turns a dataset and a recipe
into a model ("job", not "run": a run is a simulation). The Models page groups models by policy, because only models
of one policy are interchangeable in a control stack.

```mermaid
flowchart LR
    ds["dataset (§5.8)<br/>exported or imported"] --> api["POST /v1/trainings<br/>dataset · recipe · model name"]
    api --> st["stage<br/>CPU, network on<br/>base weights → S3"]
    st --> sm["smoke<br/>200 steps, isolated<br/>the gate"]
    sm --> tr["train<br/>isolated, Spot-resumable<br/>held-out eval"]
    tr --> reg["register<br/>model.yaml next to the weights"]
    reg --> run["run with the model<br/>(MODEL_PREFIX)"]
    ev["EventBridge:<br/>SageMaker job state"] -. advances .-> api
```

**Trainer.** `images/train` vendors the trainer of
[sample-lerobot-policy-finetuning-on-sagemaker](https://github.com/aws-samples/sample-lerobot-policy-finetuning-on-sagemaker)
(MIT-0; the robots-sim changes are listed in `images/train/README.md`): LeRobot 0.6.1 on the SageMaker PyTorch DLC,
every package pinned by a lock file, one process on one GPU. The control image runs the same LeRobot (0.6.1, torch
2.7.1 cu126 for the T4), so a model loads with the version it was trained with.

**Recipes** (`robots_sim_contracts.training.RECIPES`, checked against the registry YAML by tests):

| Recipe | Starts from | Licence of the base | Notes |
|---|---|---|---|
| `smolvla_base` | `lerobot/smolvla_base` (pinned commit) | unknown (Apache-2.0 tag, no licence text): acknowledgement required | what the published PickOrange models did; the dataset's cameras are mapped onto the base's `camera1..3` with `--rename_map`, which the checkpoint's preprocessor keeps, so the model takes the dataset's keys at inference |
| `smolvla` | the SmolVLM2-500M backbone only | clean (Apache-2.0) | the action expert from scratch (the sample's measured recipe: 20k steps, batch 16, 1 h 23 min on an L40S) |
| `act` | nothing (torchvision's ResNet18 ImageNet initialisation, in the trainer image) | clean (Apache-2.0) | ACT, no language input; 11.9 steps/s at batch 8 on `ml.g7e.2xlarge` |
| `diffusion` | nothing | clean (Apache-2.0) | Diffusion Policy, two observation frames, no language input; 7.0 steps/s at batch 16 on `ml.g7e.2xlarge` |
| `simvla` | the SmolVLM-500M-Instruct backbone (pinned revision, in the image) | clean (Apache-2.0) | SimVLA with its own trainer in the `robots-sim/simvla` image (§5.9); defaults 20k steps, batch 32, chunk 30; the result is served by the fleet's SimVLA policy server, so the model package has a `server` block and no LeRobot checkpoint. 54 training and 6 held-out episodes of the 60 scripted lift demonstrations, 20k steps: held-out error 0.22 × holding still, 6/6 joints |

The SmolVLA recipes pin SmolVLM2 to the commit the control image bakes in. ACT and Diffusion Policy have no Hub
artefacts: their jobs skip the staging stage and mount no hub channel. The same control stack (`smolvla`, the LeRobot
policy stack) runs all four: the policy class comes from the checkpoint's `config.json` type; for a policy with an
observation history (Diffusion Policy) the stack observes that many consecutive camera frames while the arm holds;
ACT's backbone is built empty and loaded from the checkpoint (the control container is offline). Defaults: 20k steps, batch 16, chunk 50, on
`ml.g7e.2xlarge` (RTX PRO Server 6000, 96 GB); also `ml.g7e.4xlarge`, the sample's `ml.g6e` types (L40S 48 GB:
the measured 4.77 steps/s) and `ml.g5.4xlarge` (A10G 24 GB). SageMaker training offers no `ml.g6e` in eu-west-2,
so the training stack leaves them out there; the account has a training quota of 1 for `ml.g7e.2xlarge`,
`ml.g7e.4xlarge`, `ml.g5.4xlarge` and `ml.g6.4xlarge` (one training job at a time: smoke and train run in turn).
The API accepts up to `MAX_ACTIVE_TRAININGS` (8) unfinished training jobs, running or waiting for an instance; a
waiting job holds no instance, so the quotas bound what runs at once.
No step rate is measured on the g7e yet: the smoke test measures it before the training job's time limit is set
(without a smoke test, the L40S rate gives a conservative limit).

**Stages.** Each stage is one SageMaker training job named `rs-<trainingId>-<stage>`. The deterministic name makes
advancing idempotent: the watcher (EventBridge rule on job state changes) and a `GET` of an active training job both
call `advance`, and a second attempt to start a stage fails at SageMaker.
- *stage*: `hub_stage.py` on `ml.m5.4xlarge` with network access copies the recipe's Hub artefacts into
  `training/hub/<recipe>/` (Hugging Face cache layout, `_STAGED.json`). Skipped when that manifest matches.
- *smoke*: 200 steps on the training instance, network isolation, the dataset and hub channels mounted. Gate on its
  `SUMMARY.json`: trainer exit 0, finite held-out error, ≥ 50 % of trainable tensors moved, no bf16 trainable
  parameter, offline reload. Losing to the hold-still baseline is expected after 200 steps and does not fail it. Its
  step rate sizes the training job's limit: 35 min + steps / rate × 3.
- *train*: the full run, network isolation, `keep_checkpoints=3`, checkpoints mirrored to S3 (managed Spot optional;
  an interruption resumes from them), held-out evaluation every 10th frame against hold-still, the published model
  mirrored as plain files to `training/<id>/train/checkpoints/<recipe>/published/`.
- *register*: the platform writes `model.yaml` there (`trained_model_doc`: cameras = the dataset's keys, the
  single-task dataset's prompt byte-identical, action spacing as for the published models trained on the same data,
  else one dataset frame; the held-out result as the reported result). The model joins the catalog, listed under every
  stack that runs its policy for its robot.

Training runs at the cameras' native resolution (no downscale), the resolution the control stack serves.

**Training on the simulator's own episodes**. Every piece is a platform feature: replay runs and model runs
with `recordDataset` record both cameras into the episode bags, a dataset export (`onlySuccess`) keeps the scored
successes, and a fine-tuning job trains on it. One round of reward-filtered self-training (expert iteration: the
policy's own successful episodes, labelled by ground truth, added to its demonstrations) was measured on the SO-101
lift: 120 self-play episodes of `lift_smolvla_scripted` on starts the evaluation does not use (seeds 1000–1002, 82
successes) plus 39 of the scripted demonstrations replayed and recorded in robots-sim. A dataset exported from fleet
runs lists its cameras, state and action in its summary (`features_summary`), which the model registration reads. PPO through the VLA
(an on-policy loop with rendered cameras in Isaac Lab) is not built.

**Access.** The `RobotsSimTraining` stack owns the ECR repository `robots-sim/train` and its CodeBuild project (the
digest goes to SSM `/robots-sim/training/image`; jobs pin it), the SageMaker execution role (reads `datasets/` and
`training/`, writes `training/` only), SSM `/robots-sim/training/config`, the EventBridge rule, and a policy that lets
the API and watcher create, describe and stop `rs-*` jobs and pass that role. The fleet's task role reads
`training/*/published/*` (the model packages). Without the stack the API is in stub mode for training: a training job
is recorded and fails at once with the reason.

**Verified** (CPU, LeRobot 0.6.1, the vendored entrypoint in a local `/opt/ml` layout with a staged hub channel and
network off, 2 steps on a 10-episode dataset, both recipes): dataset check, training, held-out evaluation, smoke
checks (79 % of tensors moved, no bf16), publish, offline reload, the published mirror. The checkpoints with the
generated `model.yaml` load and infer through the control stack's `SmolVLA` class. The four reference models load and
infer with 0.6.1; their action chunks are within 0.4 motor units of 0.4.4's (|action| ≈ 40). Exported and imported
datasets load with 0.4.4 and 0.6.1. The API's state machine against a fake SageMaker (`tests/test_training.py`), the
CDK synth.

**Observability.** What a training job can be watched by (`GET /v1/trainings/{id}/monitor?stage=`, the Monitoring
panel of the training job page, refreshed every 30 s while a stage runs; `training_monitor.py`):

| What | Source |
|---|---|
| Health findings: NaN/inf loss, stalled (nothing logged for 5 intervals, ≥ 10 min), data-bound (data loading > 30 % of a step's compute), slower than the smoke test (< 80 %), time limit at risk (ETA + evaluation > what is left), GPU idle during training (< 40 %), GPU memory, memory or disk near full, unused GPU memory (< 30 %: a larger batch fits), loss rising (1.5× its minimum), held-out error rising over checkpoints (overfitting) or not beating holding still, Spot interruptions, dataset-check failures, errors in the log | computed from everything below |
| Progress: step / total, steps/s, ETA, age of the last point | the metrics series |
| Loss, gradient norm, learning rate, compute vs data-loading time per step, steps/s, GPU memory allocated, per log_freq steps | the trainer's log in CloudWatch Logs: `metrics_tap.py` adds a `[metrics] {json}` line per lerobot line (exact step from tqdm's counter: lerobot rounds its own label) and thins tqdm's per-step bar to one every 30 s (20 350 → 551 lines on the first run); the same lines feed SageMaker metric definitions (`train:loss` … in CloudWatch and the SageMaker console). Jobs from before the tap are parsed from the raw lines |
| GPU and GPU-memory utilisation, CPU, memory, disk | SageMaker host metrics (CloudWatch, 1 min) |
| Job timeline (Starting, Pending, Downloading, Training, Uploading, Interrupted…), elapsed vs limit, billable vs training time (Spot savings) | `DescribeTrainingJob` |
| Inside the job: dataset check, training, held-out evaluation, publish + reload, with durations | the trainer's `===` section lines |
| Dataset check (OK / WARN / FAIL) | the trainer's check of the dataset |
| Checkpoints (step, size, complete, when) | the checkpoint mirror in S3 |
| Held-out error of every kept checkpoint, overall and per joint, against holding still | `eval/eval_<step>.json`: training jobs now evaluate every kept checkpoint (`eval_ckpts`), so the error against the step shows overfitting |
| Log tail (bars left out) | `GET /v1/trainings/{id}/logs` |

The list shows the active stage's progress and ETA from a snapshot the monitor writes on the training item. Verified
on the deployed stack with a 2 000-step job: live progress, series, host metrics, phases, the checkpoint, its
evaluation and SageMaker's final metrics. GPU utilisation is judged over the Training phase only (evaluation idles the
GPU), and deleting a training job deletes its S3 prefix.

**A deployed run** (eu-west-2). Import of `LightwheelAI/leisaac-pick-orange` on Fargate: about a
minute. Training job `smolvla_base`, 20k steps, batch 16, `ml.g7e.2xlarge`: staging 7 min (smolvla_base 0.9 GB +
SmolVLM2 2.0 GB); smoke 375 billable s, 6.70 steps/s (the sample's L40S: 4.77), 86 % of tensors moved, and already
0.68× hold still after 200 steps (the base's robot pretraining); training ≈ 55 min at 6.7 steps/s; held-out error
0.651× hold still, 6/6 joints. Registered as `pick_orange_smolvla_ft` and run with the SmolVLA stack on the T4 fleet
(0.93 GB, ≈ 0.8 s per chunk), on the same seeds as two runs of `smolvla_pickorange_15k`: 0/6 successes and 9/18
oranges in the plate (one episode placed all three but never returned to the rest pose), against 2/6 and 12/18 for
the reference. The pipeline works end to end; closing the gap is a training question (recipe, steps, batch).
SageMaker emits several events per job, so two watcher invocations can race to start the next stage, and the loser
can get ResourceLimitExceeded (the quota of 1 held by the winner's job) instead of "name exists": starting a stage
treats any error as success if a job of that deterministic name exists. Events carry no billing, so a terminal state
is read from the job itself.

### 5.11 Reinforcement-learning training (Isaac Lab on SageMaker)

A second kind of training job, next to the fine-tuning jobs of §5.10, trains a **policy by reinforcement learning in
Isaac Lab**. The result is either a **locomotion policy bundle** a robot's simulated firmware runs in place of
NVIDIA's, or an **expert** that records LeRobot demonstrations.

```mermaid
flowchart LR
    ui["Web app / API<br/>POST /v1/trainings"] --> job["SageMaker job, robots-sim/rl<br/>Isaac Lab 3.0 on Isaac Sim 6.2"]
    job --> train["train (PPO)<br/>checkpoints synced to S3"]
    train --> media["reel + NVIDIA reference<br/>+ evaluation episodes"]
    media --> gate["parity gate in Isaac Sim's<br/>policy runner (locomotion)"]
    gate --> reg["register: model package(s),<br/>expert dataset"]
    reg --> run["fleet runs and suites<br/>(robots-sim, ground truth)"]
```

- **Recipes** (`robots_sim_contracts.training.RL_RECIPES`, `GET /v1/training/recipes` with `kind: "rl"`), all on
  `physics=isaacsim_physx` (with Newton, Kit's video capture lags the physics):

  | Group | Recipes | Result |
  |---|---|---|
  | Locomotion for a robot | `isaaclab_spot_flat` (robot `quadruped`), `_go2_flat` (`go2`), `_h1_flat` (`h1`), `_go2_rough` (`go2`, height scan) | firmware model bundle |
  | Expert data | `isaaclab_so101_lift` (PPO expert on robots-sim's own task `RobotsSim-Lift-Cube-SO101`); `isaaclab_so101_lift_scripted` (scripted grasp, no training) | expert + LeRobot dataset; dataset only |

  A recipe carries its defaults, instance types in preference order, the reel fractions, the evaluation episodes and
  success term, and a `note` for a limitation the web app shows with it (the PPO lift expert's). `isaaclab_cartpole`
  is the RL pipeline's test (`rl_training_test.py`): it has no robot, so it trains no model a run can load and the web
  app does not offer it.
- **Image.** `robots-sim/rl`: Isaac Lab v3.0.0 at a pinned commit on `isaac-sim:6.2.0` (the base is cached in ECR as
  `base-<commit>`, so a rebuild takes about 6 minutes), the job driver and tools in `images/rl/trainer/`, robots-sim's
  Isaac Lab tasks (`images/rl/rl_envs`), a static ffmpeg mirrored into ECR by digest (no apt). CodeBuild
  `robots-sim-rl-image` publishes the digest to SSM `/robots-sim/training/rl-image`. Jobs run **with internet access**
  (Isaac Sim loads assets and pretrained checkpoints from NVIDIA's server) and the request must send `acceptLicence`.
- **The job** (`rl_job.py`):
  1. `train.py` with the recipe's task and overrides; checkpoints are uploaded to S3 by the job itself every
     5 minutes (no SageMaker CheckpointConfig, which stalled jobs and confused Isaac Lab's checkpoint lookup).
     Pruning keeps the checkpoints the reel needs and the newest.
  2. Export the newest checkpoint (`play.py`), build the bundle (`policy.pt`, `env.yaml` normalised for Isaac Sim's
     `RobotPolicyRunner`, `IO_descriptors.yaml`, `agent.yaml`, `BUNDLE.json` with SHA-256 of each) and check it loads
     and gives actions of the declared width. The IO descriptor must be complete only for firmware policies.
  3. **Media** (`media_phase`): training clips; a **progression reel** (each reel checkpoint played with the same seed,
     stitched with captions); **NVIDIA's pretrained checkpoint** fetched without video (Isaac Lab keys checkpoints by
     physics and render backend) and played with video; **evaluation episodes** (`rl_evaluate.py`: one episode per env,
     same seed for every policy, return with a 95 % interval, terminations, the recipe's success term). A reference
     that does no better than the untrained policy is flagged unreliable and not compared. The evaluator also checks
     the robot it spawned against the robot package (`robot_check`; documented equivalents in
     `rl_robot.LIBRARY_EQUIVALENTS`, e.g. H1's `h1_minimal.usd`).
  4. **Parity gate** for a policy a robot's firmware will run (`policy_parity.py`, in the job): the trained policy and
     NVIDIA's bundled one follow the same command schedule in Isaac Sim's `RobotPolicyRunner` on a flat plane, with
     the robot package's speeds, spawn and fall heights; the schedule includes small commands (a 0.2 × maximum turn
     and walk), as Nav2 sends them. It fails on a fall or on tracking worse than the bundled policy by more than
     0.15 per segment. NVIDIA's pretrained policy passes the same gate before it is offered to the robot.
  5. For an expert, the **recorder** (`record_expert.py`): rollouts with the robot package's cameras into a LeRobot v3
     dataset (robots-sim's writer), state and action in the robot's motor units at 30 Hz, only successful episodes
     on the train stage (`record.only_success`); each episode stores its start (cube, base, gripper, jaw positions)
     and the dataset gets `meta/replay.json` for the replay check.
- **Scripted expert** (`isaaclab_so101_lift_scripted`, `scripted: lift`): the same task, scene, task package and
  recorder, but the actions come from `scripted_lift.py`, a top-down grasp from privileged state (open, move above
  the cube, descend, close, lift, hold). Joint targets come from damped least-squares IK on the robot package's USD
  (`arm_kinematics.ArmChain`: the USD's revolute joints, the same kinematics both simulators load) with three goals:
  the pinch point at the target, the fingers pointing down, the jaw closing along a face of the cube; each step moves
  a joint by at most 0.06 rad (1.8 rad/s at 30 Hz). The job has no smoke and no PPO stage (`rl_job.py` records
  directly) and registers only the dataset. Measured: 60 successful demonstrations from 100 attempts in Isaac Lab,
  4 min of recording on a g7e.2xlarge, **20/20 when replayed in robots-sim** (the PPO expert's: 4/20). SmolVLA
  fine-tuned on these 60 demonstrations (8000 steps) lifts the cube in 16/30 robots-sim episodes on unseen cube
  positions; trained on the PPO expert's, 1/30; a SmolVLA of another task, 0/30.
- **Rough terrain** (`isaaclab_go2_rough`, `Isaac-Velocity-Rough-UnitreeGo2`). The policy observes Isaac Lab's
  height scan: a 17 × 11 grid of vertical rays, 0.1 m apart over 1.6 × 1.0 m, turned with the base's yaw, each value
  `base_z − hit_z − 0.5` clipped to ±1. Isaac Sim 6.2's policy runner derives a policy's observations from its IO
  descriptor, which has no height scan (Isaac Lab's `mdp.height_scan` carries no descriptor), so robots-sim adds it
  (`robots_sim_contracts.height_scan`, `height_scan_runner`): the scanner and the term's position, offset and clip come
  from the bundle's `env.yaml`; the binding is the descriptor's terms with the scan inserted as the runner's
  passthrough task-context term; a task-state provider casts the rays with Warp against the scene's terrain (its
  features, `scene.yaml: terrain`, plus the floor: never the robot, as Isaac Lab casts against its terrain mesh only).
  The bundle check counts the scan's width. The go2 firmware (`LeggedAdapter`) does the same for any model whose
  bundle has a height scan. On a terrain scene the adapter applies the training env's startup materials to the robot
  (`apply_scene_properties`, the feet's friction), the scene's ground has the training ground's friction (1.0), and
  PhysX sleep is off on the robot (a quadruped that paused against a step stayed frozen for good). The terrain's steps
  and blocks are solid box colliders, its rough patches a triangle mesh (`terrain.py`, `scenegen`).
  The parity gate's flat-plane checks gate registration as for flat policies; on the terrain scene
  (`rough_terrain_course`) it also walks each policy three times from the start to the far end and reports how far it
  got and whether it fell, without gating on it: in Isaac Sim's runner both NVIDIA's rough Go2 and ours cross in some
  walks and jam a leg against a step edge in others (the drive at its effort limit, 2 rad from its target, the robot
  still). The fleet suite is the measurement. Ours: 3350 iterations in all (1500, then continued), 64/64 Isaac
  Lab evaluation episodes without a fall, mean return 40.7 against NVIDIA's pretrained 38.1.
- **Registration** (`trainings.py`): a firmware policy that passed the gate becomes a model package
  (`policy_type: isaaclab_locomotion`, `model.yaml` next to the bundle); NVIDIA's pretrained policy, if it passed its
  gate, becomes `<model>_isaaclab`, also when ours fails its gate (the job then fails and says so); an expert's dataset becomes a dataset (`origin: isaaclab_expert`). The robot's
  firmware runs a chosen model (`robot.yaml: sim.policy.models`, `FIRMWARE_MODEL=1`; the control stack still sends only
  `/cmd_vel`). The fleet can read models from `published/` and `reference_bundle/` (a test ties the two).
- **Packages drive the envs.** `robots_sim_rl_envs/packages.py` builds the Isaac Lab articulation and cameras from the
  robot package (`rl_robot.arm_spec`: USD, joints, drive, articulation settings, the gripper's per-kg effort rule) and
  the SO-101 lift reads the seat, cube, noise, lift height and the arm's start pose from `scenes/so101_table_lift` and
  `tasks/lift_cube` (`packages.arm_start_pose`, also applied by the simulator's reset). The job downloads those packages.
- **Trainers and what they support** (`contracts/robots_sim_contracts/trainers.py`): an RL recipe names its trainer
  (`trainer`; Isaac Lab's `train.py` when absent, `fauna_lab` for the Sprout recipes, §5.15) and each trainer declares its
  capabilities: `resume` (`resumeFrom`), `spot`, `spot_with_resume`, `init_from` (`initFrom`), `wall_clock_cut`
  (`trainWallMin`), `plugins` (`component`, with the plugin engine its manifest must name), `clip` (`video`), `demo` (Record
  Demo), `shipped_reference`, `reel`; a recipe that exports a shipped checkpoint loses those that need a training. Isaac Lab:
  `resume`, `spot`, `spot_with_resume`, `reel`. fauna-lab: `resume`, `spot`, `init_from`, `wall_clock_cut`, `plugins`, `clip`,
  `demo`, `shipped_reference`. The API checks a request against them (one message per option: "recipe X does not take
  'field'"), lists them per recipe (`GET /v1/training/recipes`: `trainer`, `capabilities`, `pluginEngine`) and per training
  (`capabilities`, which the web page uses to offer Record Demo); the job's hyperparameters, the bundle files a finished job
  must publish and the override grammar come from the trainer too, and `rl_job.py` hands the job to the trainer's module
  (`fauna_job.py` for fauna-lab).
- **Training service, shared with fine-tuning:**
  - *Capacity*: a stage falls back along the recipe's instance types (same GPU count) on quota or capacity errors,
    moves after 15 minutes in `Starting` (`-a2`, `-a3` job names), and waits (`status: waiting`) when none is free.
  - *Spot and resume*: with `spot` the job resumes from its own checkpoints after an interruption; `resumeFrom`
    continues a finished job of the same recipe (`iterations` is the new total). The cost shows what Spot saved.
  - *Multi-GPU*: on `ml.g7e.12xlarge` (2 GPUs) the job runs `train_multigpu.py`; `numEnvs` is per GPU.
  - *Dataset subsets* (`datasetEpisodes`): a fine-tuning job trains on the first N episodes that are not held out. The
    held-out set is the last 10 % of the dataset's episodes (between 1 and 20) for every N, so jobs on different
    subset sizes are evaluated on the same episodes (`heldout_ids`; `check_dataset.py --episodes --heldout`).
  - *Starting from another checkpoint* (`initFrom: <model>`): a fine-tuning recipe (one with a `base_policy`
    artefact, e.g. `smolvla_base`) fine-tunes a catalog model of the same policy type and robot instead of its base
    (a packaged, trained or imported one). The job gets the model's checkpoint as the `init` channel and the trainer
    points `--policy.path` at it (`render_flags.py`); a recipe that trains from scratch refuses it.
  - *Method settings* (`learningRate`, `weightDecay`, `imageAugmentation`, `freezeVisionEncoder`, `chunkSize`, `seed`):
    `training.sft_overrides` checks each against the recipe (ranges; `freezeVisionEncoder` only for SmolVLA recipes;
    `chunkSize` only for recipes that train their chunk from scratch, not `smolvla_base`) and turns them into trainer
    flags (`--policy.optimizer_lr`, `--policy.optimizer_weight_decay`, `--dataset.image_transforms.enable`,
    `--policy.freeze_vision_encoder`, the chunk and seed), passed in the job's `overrides`. A bad value is a 400; a flag
    the trainer rejects fails the smoke stage, not the training. Measured: a 300-step `smolvla_base` job with a learning
    rate, image augmentation and a seed passed the smoke stage and trained ($1.57).
  - *Evaluation run per job* (`evaluate`: scene, task, episodes ≤ 40, seed, controller, params): when the job
    succeeds, the watcher (or the API, whichever sees it first) starts a robots-sim run of the new model
    (`trainings.run_evaluator`; the watcher may run tasks for it).
  - *More demonstrations*: an expert job's `recordEpisodes` (≤ 1000) replaces the recipe's episode count.
  - *Randomisation*: an Isaac Lab job's `randomisation` level (0–2) applies the task's randomisation spec (§5.7).
  - *Cost*: billable seconds × the eu-west-2 list price (`pricing.py`), per stage and attempt.
  - *Monitoring*: one `[metrics]` line per iteration (reward, episode length, env-steps/s, seconds per iteration),
    RL charts and health findings on the training page.
- **Web app.** The training page's result panel (reel, ours vs NVIDIA on the same episodes, progression table, parity table, time, cost, "Run it
  in the simulator", "Continue training").
- **Transfer report** (`api/robots_sim_api/transfer.py`, `GET /v1/trainings/{id}/transfer`, `GET /v1/models-transfer`):
  per policy of a training job (ours, NVIDIA's pretrained one registered with it, the bundled firmware policy in the
  same suites) the Isaac Lab evaluation, the parity result and every robots-sim run and suite that used it; for an
  expert's dataset, the replays and the policies run on its recorded starts. Joined from the training record and the
  run headers on each request (nothing stored). The training page shows it as "Transfer to robots-sim" and
  "Demonstrations in robots-sim"; the Models page shows each model's robots-sim episodes and successes. Example (Go2):
  NVIDIA's Isaac Lab checkpoint returns 33.7 in Isaac Lab and falls in 10/10 robots-sim episodes; ours returns 42.4
  and succeeds 10/10.
- **Evaluating demonstrations before training on them (replay check).** The `replay` control stack plays a dataset's
  recorded actions open loop in robots-sim; with the run parameter `REPLAY_DATASET` the runner places the scene's
  objects where each recorded episode started (`robots_sim_contracts/replay.py`, `meta/replay.json`, backfilled for
  older datasets by `infrastructure/scripts/make_replay.py`). The same parameter on a SmolVLA run puts the VLA on the
  same starts, so a suite compares policy and demonstrations episode by episode. Measured on the SO-101 lift PPO
  expert: 4/20 replayed demonstrations succeed in robots-sim (all succeeded in Isaac Lab), and a SmolVLA trained on
  them lifts 1/20; the scripted expert's: 20/20. The expert uses absolute joint targets that can move the arm into the table within one 33 ms step and
  bat the cube into the gripper; robots-sim plays the same targets as interpolated trajectories, and the strike rarely
  repeats. The replay stack plays each recorded target for as many physics steps as it lasted in the recording
  (a 30 Hz recording of the task acting every second 1/60 s step: two), which is how Isaac Lab applied it
  (the PPO expert's 4/20 above was measured with one target per physics step, twice as fast; the scripted expert
  replays 20/20 either way).
  A job reports the replay of its own demonstrations as its metric (`evaluate.replay`: a replay run on the fleet when
  it finishes).
- **An RL expert whose demonstrations transfer** (`isaaclab_so101_lift`). Three changes, each measured:
  1. *Arm actions* (`armAction`, `ROBOTS_SIM_SO101_ARM_ACTION`): `absolute` (Isaac Lab's default, the striking
     expert), `relative` (target = position + a clipped step), and `limited` (absolute targets, but the drive's
     target is at most 0.025 rad from the joint each physics step, 1.5 rad/s: `held_mdp.RateLimitedJointPositionAction`).
     With `relative` or `limited` and Isaac Lab's lift rewards, with or without robots-sim's grasp-stage terms
     (`pinch_reach`, `grasp`, `open_approach`, `lift_held`, off by default), no run learnt to lift in 1500 or 3000
     iterations (0 successes in 304 recording attempts each).
  2. *A reset curriculum* (`env.events.reset_object_position.params.prob`): that share of the episodes starts with
     the open gripper 7 cm over the cube or with its pinch point at the cube (half each), poses from the scripted
     expert's IK (`ScriptedLift.ik` on the package USD) for a 9 × 9 grid over the cube noise, interpolated at reset.
     With 0.5 and `limited` actions the expert learns to grasp: 62/64 and 64/64 Isaac Lab evaluation episodes lifted
     (two seeds, 1500 iterations, 43 min on ml.g7e.8xlarge, about $10). Its demonstrations are recorded from the
     task's start pose only (the recorder does not apply training overrides).
  3. *The recorder keeps a lift only with the cube between the jaws* (`record.min_grip_rad`: the gripper open by at
     least 0.05 rad for most of the frames the cube is up). On this expert it rejected none.
  Replayed in robots-sim: 11/20 and 12/20 with the old replay timing, **18/20** at the physics rate (dataset
  `20261123-093852-4acebd`, 60 demonstrations from 63 attempts). The PPO action std stays scalar: with
  `std_type: log` four runs did not learn and ended on a NaN std.

**Sprout recipes.** The Sprout's walking policies are RL recipes too (`trainer: fauna_lab`, §5.15): a job of this image that
runs fauna-lab's trainers instead of Isaac Lab's `train.py` and registers a deploy bundle instead of a `policy.pt` bundle.

**Dev bench.** `infrastructure/scripts/dev_job.py` runs scripts from a local folder inside the deployed RL image without a
rebuild: the files go to `s3://<data bucket>/dev/<run>/code/` as the job's `code` input channel, the job's entry point is
overridden (`ContainerEntrypoint`) to run one of them with the image's Isaac Lab Python, and the script writes its results to
`dev/<run>/out/` (hyperparameter `out_s3`) as it goes; the training role may read and write `dev/*`. `--remote-debug` sets the
job's `RemoteDebugConfig` (the role has the Session Manager channel actions) and `dev_job.py shell <job>` opens a shell in the
container; `--hold-s` keeps a job alive after its script. `infrastructure/scripts/render_probe.py` is built on it: a matrix of
capture variants of the Sprout clip, each its own Isaac Lab process (Kit settings are fixed at start), two to four at a time
on one GPU, each measured frame by frame (physics, Fabric and USD poses, and the robot's pixels in an instance-id segmentation
of the rendered frame; `images/rl/trainer/fauna_render_probe*.py`, `fauna_render_check.py`).

**GPU regions.** G instances are often out of capacity in the home region, so an RL job may run in other regions, listed in
the CDK context `gpuRegions` (deployment configuration, not under version control). Only SageMaker, its logs and its metrics are regional; the data stays in the home bucket: an RL job
has no input channel (SageMaker requires channels to be in the job's region: checked, a channel in a home-region bucket is refused), its hyperparameters name home-bucket URIs and the trainer reads and writes them across regions.
`infrastructure/scripts/add_region.py <region>` sets a region up (idempotent): a registry replication rule copying every
`robots-sim/*` image to the region, a regional bucket (the dev bench's code channel and job output), a SageMaker role
`RobotsSimTrainingRegional-<region>` (trust for that region; the home role's permissions with the region swapped), an SSM
`/robots-sim/training/config` and image parameters there (regional instance types: those with a training quota of 1 or more), and
a rule forwarding training-job state changes to the home event bus, where the watcher Lambda already listens. The CDK context
`gpuRegions` gives the home config's `regions` field and the API's permissions for them.
In the API, a place a job can run is a **slot** (`slot()`, `robots_sim_contracts.training`): an instance type, plus `@<region>`
when not at home. For an RL job's smoke and train stages the fallback chain is the home types, then the same types in each
region that has a config and a replicated image; "busy" is per slot (the quota is per type and region). The training and its
stage record the `region` the job runs in; polls, events, cancel, logs, metrics and the console links use it. Fine-tuning,
demo and evaluation jobs stay in the home region (they use input channels). `dev_job.py` takes the
region from `ROBOTS_SIM_REGION`.

### 5.12 The control loop: strands-robots `Robot.run`

Every learned-policy stack for an arm runs one loop, the one of the strands-robots library (`strands-robots` 0.6,
`Robot.run`): pacing on the simulation's clock, a hold when the policy returns nothing, deadline accounting, the
check of the policy's requirements (cameras, state size) before the first step, the joint-limit check on every
write, the unit conversion and the stop event. robots-sim supplies the three things the loop needs
(`images/control/robots_sim_control/`):

| Piece | What it is |
|---|---|
| `body.ContractBody` | the library's `Body` over the robot's plane-1 topics (`ArmIO`): joint positions in radians, camera frames, and an action written as trajectory points. A control step of `period` seconds writes `period / physics_dt` identical points, so the simulator, which applies one point per physics step, holds each target for the step it was meant for. |
| `body.SimClock` | the library's `Clock` following the simulator's `/clock`, so a step lasts simulated time whatever the real time per step is. |
| `policies.ChunkPolicy`, `RecordedPolicy` | strands `Policy` objects: a chunk model (a LeRobot checkpoint in this process, or a policy server over the openpi protocol) queues its chunk and returns one action per step in radians, converting motor units itself; a dataset episode plays its recorded actions and ends the run when they end. |

The robot description the library needs is generated from the package (`robots_sim_contracts.description.urdf_from_robot`:
joints, limits, in a URDF written to a temporary file), so the limits it enforces are the package's.

The control stacks `smolvla`, `policy_server`, `replay` and `component` all start `controllers/policy_runner.py`
(`CONTROLLER` says which policy to build); they keep their names so runs, suites and the web app stay valid. A run ends
when the runner's ground-truth success test or the timeout stops the episode (`stop_event`); the stack claims
`stopped` with the library's `RunResult` (steps, holds, deadline misses, simulated seconds). The control image has
three Python environments: `/opt/venv` (agents: strands-agents and strands-robots 0.6), `/opt/policy` (strands-robots 0.6, boto3, msgpack,
websockets; `runtime: policy`) and `/opt/vla` (the same plus PyTorch and LeRobot; `runtime: vla`). Where each stack runs
follows `controller.yaml: host` and `runtime` (`robots_sim_contracts.hosts`).

Timing: one control step is `model.step_s` (1/60 s by default, 1/30 s for models trained on 30 Hz data). Measured
against the loop it replaced, on the same seeded starts of the SO-101 lift (30 episodes, seed 42): SmolVLA 20/30
against 18/30 before (paired, no difference, McNemar p = 0.73), SimVLA 15/30 against 16/30 (p = 1.0), the scripted
demonstrations replayed 20/20. A policy whose cameras the robot lacks, or whose state size differs, is refused by the
requirements check before the first step (tested with the library's `Robot` over a fake contract, `tests/test_interop.py`).

Robot packages can name their strands-robots registry entry (`robot.yaml: registry: so101`). The validator checks the
joint names and order, the gripper joint and the LeRobot motor ranges the package restates against the registry,
and accepts a difference only when `registry_overrides` gives the reason. A package can also leave the motor units to the registry
(`base.motor_units: registry`, per-joint entries for a real arm's calibration); it then needs strands-robots wherever it
is loaded, so the shipped packages still state them.

### 5.13 Components, bundles and experiments

**A component** is a folder in a git repository (or on a laptop) that a run uses in place of a catalog entry:

```
my_policy/
  component.yaml      name, kind: policy, entrypoint: module:function, robots, runtime (policy | vla), params (defaults)
  my_policy/policy.py def make_policy(robot, params, instruction): ...  -> a strands-robots Policy (acts in radians)
  requirements.txt    optional; every line pinned (name==version)
```

`rs push <folder | git+url#path=dir@ref>` (the client clones a `git+` source with the user's own git credentials, so
private repositories work as they do for the user) validates it (`robots_sim_contracts.component.validate`: schema, the
entrypoint module exists, pinned requirements, no symbolic links, at most 500 files and 20 MB, the contract's static
audit as a lint) and uploads it as a **bundle**: `s3://<data>/sources/<hash>/`, where the hash covers the paths and
contents of the files. A bundle that exists is not uploaded again. Next to the files go `_provenance.json` (repository,
commit, path, whether the folder differed from the commit) and `_manifest.json` (the checked manifest, which the
dependency-free API reads). Weights do not belong in a component; a model package holds them.

A run names it: `POST /v1/runs {"robot", "scene", "task", "component": {"bundle", "params", "git"}}`. The API reads the
manifest, checks the robot and the parameter names, selects the control stack `component`, and records the bundle,
entrypoint, parameters and provenance on the run (a suite variant may be a component too, so two folders, or two
commits of one, compare like two models). The control task fetches the bundle, checks the files against the hash,
checks `component.yaml` against what the API validated, installs `requirements.txt` into `<folder>/.deps`, imports the
entrypoint and builds the policy. Installed requirements are cached as one archive per requirements hash in
`s3://<data>/cache/deps/`, so a repeated run, and every later commit that leaves the requirements alone, installs
nothing (measured: first episode installs and caches, the second reads the cache). The component runs on CPU Fargate
in the `policy` environment; a component with `runtime: vla` runs in the PyTorch and LeRobot environment on the GPU
control host (the runner picks the host from the component's runtime; `examples/components/torch_probe` reports
`torch 2.7.1+cu126 on cuda (Tesla T4)`).

**Training from a folder.** A component of kind `recipe` has two entrypoints: `entrypoint`, `train(dataset, out,
params) -> metrics`, and `policy`, `make_policy(robot, params, instruction)`. `rs train component --component <folder>
--dataset <id> --model-name <name>` starts a SageMaker job on the training image (PyTorch, LeRobot, pyarrow): the
dataset is its `train` channel and the bundle its `code` channel; a bootstrap (`api/robots_sim_api/component_training.py`)
installs the folder's pinned requirements, calls `train()` with `out` under the job's checkpoint directory, and writes a
SUMMARY.json. When the job completes, the API registers the model (`policy_type: component`, the bundle and its `policy`
entrypoint, the trainer's metrics). A run of that model uses the control stack `component`: the control task fetches the
model's files and builds the policy from the same folder with `params["model_dir"]` pointing at them, so the code that
trained a model and the code that runs it are one commit. `examples/components/bc_state` is one (a ridge regression from
the joint state and time to the next target).

**`rs`** (`client/`, `pip install ./client`) is the command line and the Python SDK (`robots_sim_client.Client`):
`rs run`, `rs suite` (variants are `robot:model@stack=label` or component paths), `rs watch`, `rs diff`, `rs push`,
`rs new autoresearch <folder>`, `rs experiment run|train`, `rs dataset`, `rs model import`, `rs train`, `rs costs`, `rs cancel`
and `rs local run`. It signs in with `ROBOTS_SIM_TOKEN`, as a named user (`ROBOTS_SIM_USER` with a password or its SSM
parameter, §5.14), or with a throw-away
Cognito user created with the caller's AWS credentials.

**The laptop tier** (`rs local run <component>`, `client/robots_sim_client/local.py`): the component's policy runs against
the same seeded episodes (cube starts, timeout, lift-and-hold test) in a MuJoCo world built with strands-robots
(`Robot("so101", sim=...)` and a cube on the ground plane). 20 s of simulated time take about 0.2 s of wall time. Contacts and
rendering differ from Isaac and there are no cameras yet, so it serves the edit loop, not a result; a policy that needs
a camera the world lacks is refused by the library's requirements check.

**The MuJoCo engine in the cloud** (run parameter `ENGINE=mujoco`). The same episodes, as a platform run: the API
starts one engine task (`robots-sim-mujoco`: the control-mujoco image on Fargate, 2 vCPU, 8 GB, no GPU) instead of the simulation
task; it fetches the run's packages, component and model, plays each episode of `runs/<id>/instances.json` through
`robots_sim_contracts.mujoco_world` (the laptop tier's code), and writes the episodes' verdicts and the run's status into
the runs table itself (`robots_sim_control.mujoco_engine`). Suites, comparisons, experiments (`engine: mujoco` in
`experiment.yaml`) and the web app read these runs like Isaac ones; a suite with one variant per engine is the
engine-against-engine comparison. Measured on lift: 10 episodes in 84 s from the request (71 s of it the Fargate start),
under one cent; the same 10 episodes on Isaac Sim took 20 min and $0.47, with the same verdicts (suite
`20261126-201929-0155`).

- *What it runs.* An arm policy: a component, a model a recipe trained, or a LeRobot checkpoint of a model-running stack
  (SmolVLA, ACT, Diffusion Policy; not a model behind a policy server). Tasks: lift, and place tasks (items into a
  container, scored per item by the platform's `score_manipulation`, the Isaac scorer) whose scene has a MuJoCo version.
- *Scenes.* A scene package's `mujoco:` section (`packages/scenes/leisaac_kitchen_orange/scene.yaml`) gives the floor,
  the static furniture as boxes, and each object as an MJCF file at the USD's origin, so instances, seeds and
  randomisation are the Isaac task's. PickOrange is the first: three oranges and a plate on the kitchen counter.
- *The arm.* The SO-101 that strands-robots loads, with its jaw collision hulls replaced by MuJoCo Menagerie's jaw pads
  (`robot.yaml: mujoco.jaw_pads`, STLs pinned in `assets.yaml`): the registry's convex hulls fill the gap between the
  jaws and push an orange away before they close. The grasp is not assisted (no welding an object to the gripper).
- *Cameras.* The robot's `front` and `wrist` cameras from `robot.yaml` (pose, field of view, 480x640), rendered only
  when the policy, the recorder or the video asks for frames: with EGL on the GPU host (SmolVLA's 120 s episode in
  about 76 s of wall time), with OSMesa on Fargate (136 s for the same episode).
- *Episode length.* `EPISODE_TIMEOUT_SCALE` scales every instance's timeout (the scorer uses the scaled one), and
  `STALL_STOP_S` ends an episode in which no joint has moved more than 1° and no item more than 1 cm for that long
  (`endReason: stalled`). A failing policy then costs seconds instead of the full timeout.
- *Visual randomisation.* `VISUAL_RANDOMISATION` (0–2) varies, per episode and seeded by the instance
  (`World.randomise_visuals`), the lights' brightness and position, the colours of everything but the oranges, and each
  camera's pose and field of view. Level 1 is about ±30 % light, ±15 % colour, ±1 cm and ±1.5° of camera pose. Recorded
  data is then not one rendering.
- *What each episode keeps.* `runs/<id>/<episode>/camera.mp4` (the robot's cameras side by side at 5 fps of simulated
  time, H.264 with PyAV; `mujoco_record.VideoTap`; off with `recordVideo: false`), `trace.jsonl` and `verdict.json`,
  linked from the episode's `artifacts` like an Isaac episode's. A place task's verdict has the items in the container
  at the end, at the peak and ever, per item, and the run's metrics their mean with a 95 % interval
  (`stats.items_stats`: `itemsPlacedMean`, `itemsPlacedCI95`, `itemsPlacedFraction`).
- *Privileged policies.* A component with `privileged: true` receives the world (true object poses): the scripted
  pick-and-place expert (`examples/components/pick_place_expert/`) that records demonstrations (14/20 PickOrange
  episodes on the GPU host, seed 7). The API refuses a privileged component on Isaac, where the control side sees only
  the robot's sensors. The expert has two modes for data that teaches recovery, and the recorder stores the label the
  world exposes (`World.label`, the policy's `last_label`) instead of the executed action:
  - *DART* (`noise_deg`, `noise_hold_s`): it executes the transit moves (approach, lift, carry, retreat) with joint
    noise and records the clean plan; the descent, grasp, lowering and release run the clean plan. Measured locally on
    6 episodes of seed 7: items placed per episode 2.7 without noise, 2.2 at 2°, 1.8 at 3°. With noise in the grasp
    too, 2° placed none.
  - *DAgger* (a run with both the privileged component and a `model`): the model (a LeRobot checkpoint, loaded with
    the engine's `model_factory`) drives in segments of `segment_s`, the expert drives a share `beta` of them, and the
    expert's action from the measured state (`closed_loop`) is the label of every frame.
- *Where a checkpoint infers.* On the control GPU capacity by default (`robots-sim-mujoco-gpu`: the `control` image, one
  T4 on a g4dn.xlarge, priced as the instance); with `params.ENGINE_HOST=cpu` in a larger Fargate task (8 vCPU, 16 GB)
  with no GPU, where SmolVLA measured 4.97 s per inference. Components always run on Fargate (2 vCPU, 8 GB).
- *Inference settings.* Run parameters `ACTION_STEPS` (actions executed per predicted chunk) and `INSTRUCTION` (the
  language instruction in place of the task's) apply to a LeRobot model on both engines.
- *Datasets.* With `recordDataset` the engine writes `mujoco_episode.npz` per episode (joints, commanded targets, one
  JPEG per camera per frame at the dataset's rate; `contracts/robots_sim_contracts/recording.py`), which the converter
  turns into LeRobot v3 episodes like an Isaac bag.

**An experiment** (`rs experiment run [folder]`) is the evaluation command of an autoresearch project (the
`auto-research.json` convention of sample-aws-autoresearch: `modifiable_files`, `read_only_files`,
`evaluation_command`, `metric_name`, `metric_direction`). The folder is a git project with `experiment.yaml`
(scene, task, robot, candidate, baseline, metric, episodes, seeds, budget). It starts one suite with the candidate and
the baseline on the same seeded episodes, waits, and writes `metrics.json`: the sample's result contract (`metric`,
`status: ok | invalid`, `metrics`, `notes`) plus the confidence interval, the gain over the baseline, the paired test,
cost, wall time, run ids, commit and experiment hash. The exit code says what happened: 0 scored, 1 the candidate failed
(invalid component, or no scored episode), 2 the project or request is wrong, 3 a budget would be exceeded (nothing
started), 75 an infrastructure failure that persisted after two retries (never scored as zero), 76 not finished yet
(see *Long jobs*).

- *Metric.* `success_rate`, `items_placed` (a place task's mean items in the container at the end of an episode),
  `falls` or `collisions`. With `items_placed` the result also has `paired_items`: the mean difference to the
  baseline per episode and an exact two-sided sign test on the episodes where they differ (`stats.paired_items`).
- *Shared run parameters.* `params:` in `experiment.yaml` go to both sides and into the experiment hash (for the
  PickOrange demo `EPISODE_TIMEOUT_SCALE: 0.75` and `STALL_STOP_S: 20`).
- *The baseline is scored once.* The baseline's episodes are stored under `<project>/baselines/<experiment hash>.json`
  after its first scored run. A later experiment with the same definition starts a one-variant suite (the candidate)
  and pairs it with the stored episodes by index; `baseline_cached: true` says so. This halves the episodes per
  experiment after the first.
- *Long jobs.* A caller with a time limit per command (an agent's shell) passes `--train-wait MIN` and `--eval-wait MIN`:
  when the training (or the mixture) or the suite is still running after that, the command writes
  `status: training | evaluating` and exits 76. The next call with the same commit finds the training in the cache
  and the suite in `<project>/pending/<commit>-<hash>.json`, so nothing is started or paid twice.
  `rs experiment train` only starts or looks at the candidate's training (`status: trained` when done).

- *Budgets.* `budget.episodes` and `budget.usd` cap the whole project through a ledger kept beside the results
  (`s3://<data>/experiments/<project>/ledger.json`); `budget.wall_min` caps one experiment.
- *Cache.* A result is stored under the project, the commit and a hash of everything that decides it except the candidate's files
  (scene, task, robot, baseline, episodes, metric, stage, seed). A repeat of a committed experiment returns the stored result in
  under a second. A project with uncommitted changes (the files `rs` itself writes aside) is not cached.
- *Sealed seeds.* `--sealed` runs the confirmation stage on seeds derived (HMAC) from a secret the search does not use
  (`RS_SEALED_SECRET`, or the SecureString parameter `/robots-sim/sealed-seed-secret`); the seed is not in the result.
- *Infrastructure failures.* A run with infrastructure failures is retried; a run that failed with a controller or policy
  exception is the candidate's.
- *Candidate file and training.* `candidate:` may name a file of the project (`candidate.yaml`), so the harness is
  read-only and the candidate is the searcher's. Besides a controller, model, component and `params`, it holds
  `inference` (`action_steps`, `instruction`) and an optional `training:` block (recipe, `initFrom`, `dataset` as an id
  or `{mix: [...]}`, steps, batch size, ...). `rs experiment run` then mixes the datasets and trains first, each cached
  in the store by the hash of its inputs (a repeated block neither mixes nor trains again once it has succeeded; a
  failed one is not kept, so the same block tries again), evaluates the trained model against the baseline, and adds the mixture's and training's cost to the ledger
  and the result (`training_cost_usd`, `training_id`, `trained_model`). A failed training is the candidate's failure
  (exit 1), one that failed for capacity an infrastructure failure (exit 75).

Measured on the deployed platform (3 episodes per side, a hold-only candidate against SmolVLA): 4 min 43 s from command to
`metrics.json`, $0.16; the repeat of the same commit returned in 0.3 s. Several
experiments run at once: each is a suite, and a run that finds the fleet full waits for capacity, which the experiment's
log says. `--screen` runs the candidate alone in MuJoCo on the worker (free, seconds) before a platform experiment.

**Trust model.** The platform is deployed by its users into an AWS account they own (a learner, a researcher, a team).
Components and experiments are their own code: a component runs in the control container with the control task's role
like every other control stack, can read packages, sources and the dependency cache and write `runs/*`, and installs its
requirements with pip as written. The checks on a component (hash, manifest, static audit) catch mistakes, not attacks.
Ground truth stays out of the control side's reach because a controller must not score itself, and sealed seeds and
budgets exist so a search does not overfit the seeds or overspend, not to contain a hostile candidate.

### 5.14 The AI Researcher extension

robots-sim installs into [sample-aws-autoresearch](https://github.com/aws-samples/sample-aws-autoresearch) as a
**domain extension**: an external system that the AI Researcher uses through its own API, as its own per-project
identity, with every call's cost counted in the project's budget. The AI Researcher's side (manifests, per-project
credentials, the cost poll, hooks, the web app) is in that repository's design.

robots-sim provides:

- **The package.** `integrations/autoresearch/build.py --profile <p> --region <r> --out <dir>` reads the platform's
  stack outputs and writes `<dir>/robots-sim/`: `extension.json` (from `extension.template.json`), the skill
  (`skill/SKILL.md`) and the `rs` wheels (`robots_sim_client`, `robots_sim_contracts`). The AI Researcher deploys it with
  `./scripts/deploy.sh -c extensions=<dir>/robots-sim`.
- **One user per project.** The manifest's provider is a Cognito user in robots-sim's pool, in the group `automation`
  (isolated: it sees and uses only its own items and those people made, never another project's; and it may cancel, retry or
  delete only what it created, §9), named `ar-<project>-<6 hex of the project's creation time>`
  so a project that reuses a name starts with no history. Its password is the SecureString
  `/auto-research/projects/<id>/ext/robots-sim/password`; `rs` signs in from `ROBOTS_SIM_USER` and
  `ROBOTS_SIM_PASSWORD_PARAM` and has no AWS rights on robots-sim.
- **The client's environment.** `ROBOTS_SIM_API_URL`, `ROBOTS_SIM_CLIENT_ID`, `ROBOTS_SIM_REGION`, the user and the
  password parameter, and the researcher's shell limit `BASH_DEFAULT_TIMEOUT_MS` / `BASH_MAX_TIMEOUT_MS` (4 h: a
  fine-tune takes 1–3 h). The demo's `evaluate.sh` waits for a training and for an evaluation at most
  `(limit − 10 min) / 2` each (`--train-wait`, `--eval-wait`) and otherwise exits 76, so it works with any limit.
- **Metering.** The cost source is `rs costs --json --since <project creation time>`: `GET /v1/costs` lists the
  user's calls with their estimates, status and costs. A finished call counts its cost; a running one counts its
  estimate until its cost so far is higher. The AI Researcher adds the total to the project's spend.
- **Hooks.** `health`: `rs get /v1/me`. `on_stop`: `rs cancel --mine`. When the budget is spent: disable the user,
  so every further call gets a 401. When the project is deleted: delete the user.
- **The skill.** What `rs` can do and what each call costs, the candidate file and its training block, the MuJoCo
  tools (the privileged expert, DART and DAgger, visual randomisation, `pick_one_orange`), the method settings, the
  metric's fields, exit codes 75 and 76, and that the harness's "training time budget" does not apply to robots-sim
  jobs.

**The Sprout.** The extension's `engine: fauna` experiments (`client/robots_sim_client/experiment_train.py`, §5.15) are scored by a
training job's evaluation rather than by a run of a control stack; the skill has a reference file for them
(`skill/references/fauna.md`), and `integrations/demos/sprout-walk-open` is the demo. The skill's engine-specific parts are one
reference file per engine, so a project reads only its own.

**The demos** `integrations/demos/` in this repository:  `so101-pickorange-isaac-sim` improves the checkpoint on Isaac Sim, where one evaluation takes 1-2 h. `so101-pickorange-mujoco` make the published SmolVLA PickOrange checkpoint, trained on Isaac Sim data, work in MuJoCo. It completed none of 20 episodes there (one orange reached the
plate once). The read-only harness scores `items_placed` over 30 seeded episodes (seed 42) with
`EPISODE_TIMEOUT_SCALE: 0.75` and `STALL_STOP_S: 20`; the agent edits `candidate.yaml` and its components. Project
settings that fit it: experiment timeout 300 min, patience 8, a budget of about $150. A first run (before the dense
metric, the cached baseline, the stall stop and the rollout videos) spent $75.77 on 7 experiments: its fine-tunes
raised the oranges placed per episode from 0.10 to 0.85 while the success rate stayed at 0–1 of 20, and the run
stopped on its patience.


### 5.15 Sprout: fauna-lab, deploy bundles and their evaluation

Fauna Robotics' Sprout humanoid walks with policies trained by [fauna-lab](https://github.com/Fauna-Robotics/fauna-lab)
(Apache-2.0; the robot model and the example policies are CC BY 4.0) in Isaac Lab 3.0.0 on Isaac Sim 6.2, the pair of the RL
image (§5.11). The workbench pins one commit of it in the image (`FAUNA_LAB_COMMIT`, `images/rl/fetch_fauna_lab.py`: the source
archive, with each Git LFS file fetched from GitHub's media endpoint and checked against the SHA-256 and size of its pointer),
installs the packages Isaac Lab's venv lacks at fauna-lab's locked versions, and runs its trainers from the platform.

- **Recipes** (`contracts/robots_sim_contracts/fauna_recipes.py`, `trainer: fauna_lab`): `fauna_sprout_walk` (HIM PPO) and
  `fauna_sprout_compliant_walk` (FIM PPO), and for each an `..._example` recipe that exports the checkpoint Fauna ships (in the
  image) without training. A request's `hyperparameters` are an allowlist with a type and range per path: environment paths
  (`env.rewards.<term>.weight`, push, commands, curriculum), runner paths (`agent.algorithm.*`, `agent.actor_critic.*`) as
  numbers, integers, booleans, `[low, high]` pairs, integer lists and enumerated strings. Terminations, the evaluation and the
  robot are not offered.
- **The job** (`images/rl/trainer/fauna_job.py`, the `fauna_lab` trainer's module, §5.11): fauna-lab's `train.py`
  through `fauna_train.py` (which also applies the runner overrides, for which fauna-lab has no flag), export of the newest
  checkpoint to a **deploy bundle** (`policy.onnx`, `settings.json`, `metadata.json`), validation by fauna-lab's validator and by
  `fauna_runtime.load_bundle`, then the evaluation below. Same `[metrics]` lines, SUMMARY.json and smoke gate as §5.11. Spot and
  `resumeFrom` / `initFrom` work through fauna-lab's own resume (the job syncs checkpoints to S3 and restarts from its own); no reel yet.
- **The bundle runtime** (`contracts/robots_sim_contracts/fauna_runtime.py`): NumPy and ONNX Runtime, no Isaac or ROS import.
  It reads a bundle, refuses what the robot would refuse (schema, 50 Hz, joint lists, inputs outside the robot's observations,
  missing outputs, hashes) and what a candidate could abuse (operators outside the standard domains, weights stored outside the
  bundle folder), feeds the observations and the carried state, and returns motor targets, stiffness and damping. 0.13 ms per
  step on a CPU for the 27-joint bundle.
- **The evaluation** (`images/rl/trainer/fauna_evaluate.py`): 64 episodes of 20 s (1000 control steps) in fauna-lab's
  environment with a fixed harness: commands redrawn every 5 s from fixed ranges, two pushes, fixed tolerances (0.25 m/s,
  0.35 rad/s) and fall rule, all from numpy generators seeded by (seed, episode) so every policy meets the same episodes. The
  exported **graph** is run through `fauna_runtime` and its `actions` output steps the environment, as fauna-lab's `run.py`
  steps it with the wrapper's. `tracking_score` is the share of steps within tolerance, zero after a fall. The result is in the
  job's SUMMARY.json (`evaluation.ours`, with per-episode values) and in the training's `media.evaluation`.
- **The clip** (`images/rl/trainer/fauna_video.py`, `fauna_clip.py`, `fauna_render_check.py`): one 10 s clip
  (`media/clips/walk.mp4`) of the policy, with `video: true` at training time, for the shipped examples, or afterwards with
  **Record Demo** (`POST /v1/trainings/{id}/demo`, `{force: true}` to record again: a separate SageMaker job, stage `demo`, that
  plays the training's newest checkpoint with its plugin and overrides and attaches the clip; a failed demo never changes the
  training's status). The robot follows a fixed command schedule (stand, walk, turn, step sideways), simulated on `cuda:0`, and
  is filmed by fauna-lab's recorder from a camera pinned behind and beside its start. Headless, the camera's USD prim and the
  renderer's own camera are both moved (`set_kit_renderer_camera_view`): moving the prim alone leaves the renderer looking
  elsewhere. Every frame is checked: an instance-id segmentation of the same render product gives the robot's pixels, and their
  centroid is compared with the projection of the simulated root position (`fauna_render_check.verdict`). The clip is
  published only when the renderer drew the robot where the physics put it (`pass`), or when the policy itself does not walk
  (`robot-did-not-walk`, shown as it is); otherwise the media's errors give the verdict and the clip is dropped. The verdict
  is kept in `media.renderCheck`. On the CPU the headless viewport is not updated (the robot stays in its first pose), which
  is why the clip is simulated on the GPU.
- **Plugins** (`images/rl/trainer/fauna_plugin.py`): a pushed component (`kind: recipe`, `engine: fauna_lab`) adds code to the vendor's
  trainer through an `api` object the platform owns: `register(api, params)` adds algorithms, actor-critics, hooks, environment
  patches or a replacement rollout engine, and `train(ctx, params)` replaces the single training session by the plugin's own
  pipeline around the vendor's launcher (it may choose which checkpoint is exported). Every registration is printed and recorded in the
  job's summary. What a plugin cannot change is fixed elsewhere: the exported bundle must pass the deploy-bundle checks and the
  evaluation runs in another process on the exported graph. Components come from one organization's own researchers and are not
  sandboxed beyond that.
- **Experiments** (`client/robots_sim_client/experiment_train.py`, `engine: fauna`): the score of a candidate is its training
  job's evaluation, compared episode by episode with a baseline model's (same harness required), under `limits` on the
  training block and `constraints` on the evaluation.
- **Catalogue.** The robot package `sprout` (model assets pinned in `assets.yaml`, `scripts/pin_fauna_assets.py`), the models
  the jobs register (`policy_type: fauna_bundle`, `weights: .`), and workbench scenes for it. The API refuses runs on the robot
  until the simulator has an adapter for the bundles (`sim.policy.adapter_available`).

---

## 6. Run lifecycle (T1)

```mermaid
sequenceDiagram
    autonumber
    participant C as web app / client
    participant A as API Lambda
    participant D as DynamoDB + S3
    participant E as ECS (GPU fleet)
    participant I as init
    participant S as sim
    participant K as control
    participant R as runner
    C->>A: POST /v1/runs {robot, scene, task, controller, episodes, seed, params, liveView, message}
    A->>A: validate against the catalog (stack offered by the robot, profiles, chat needs an LLM stack)
    A->>D: run header + rows ep-001…, runs/{id}/instances.json (seeded instances)
    A->>E: RunTask (RUN_ID, ROBOT, SCENE, TASK, CONTROLLER, EPISODES, SEED, … as overrides)
    A-->>C: 202 queued (+ live-view slot)
    Note over E: no free instance: managed scaling starts one (≈5 min)<br/>first run on a new host also compiles RTX shaders
    E->>I: start
    I->>D: fetch packages to /packages
    E->>S: start (after init SUCCESS)
    E->>K: start (after init SUCCESS)
    E->>R: start (after init SUCCESS)
    S->>S: boot Isaac Sim, load scene + robot, play → /healthz ready
    K->>K: URDF + Nav2 params from the packages → Nav2 up, localised → /healthz ready
    R->>S: wait for /healthz
    R->>K: wait for /healthz, then /audit (fail-closed)
    loop each episode without a verdict
        R->>S: plane 2: SetEntityState(robot, start pose)
        R->>S: plane 3: open the trace segment
        R->>K: /episode/start (AMCL pose, MP4 + MCAP recorders, controller process)
        opt chat session
            R->>K: relay operator messages (/episode/message)
            K-->>R: transcript (agent replies, tool calls)
            R->>D: chat items
        end
        K-->>R: claim, or timeout (sim time) / controller exit / fall
        R->>K: /episode/stop
        R->>R: close the trace segment, score from ground truth → verdict
        R->>D: verdict, trace, video, MCAP, trajectory, controller log, episode row
    end
    Note over K,C: whole run: control streams the camera to the run's KVS slot, the web app joins as viewer
    R->>D: run header → succeeded / failed
    R-->>E: exit → the task stops
```

**Reset instead of restart.** The simulator and the Nav2 stack stay up for the whole run. Only the
controller process and the recorders restart per episode. Runs of 30 episodes on one boot pass (H1: 30/30 with the
bundled policy and with NVIDIA's pretrained one), as do 20-episode arm runs.

**Chat sessions:**

- A session is a run of the `operator_chat` task with an LLM control stack: one episode, up to 3600 s of
  simulated time, ending on `/end` or after 15 minutes without an operator message.
- Operator messages are DynamoDB items with itemId `chat#<ms>#<id>`. The runner forwards them to the
  supervisor and writes the agent's replies, tool calls and tool results back as chat items. The web app polls
  `GET /v1/runs/{id}/chat?after=…`.
- The verdict is about safety (collisions, falls) and lists the named places visited.

---

## 7. Data and artefacts

| Artefact | Producer | Format | Where |
|---|---|---|---|
| Run header, episode rows, chat messages | API, runner | DynamoDB items (`runId`, `itemId`: `#run`, `ep-NNN`, `chat#…`) | `RunsTable` |
| Task instances | API | JSON | `runs/<id>/instances.json` |
| Ground-truth trace | sim observer → runner | JSON lines | `runs/<id>/<ep>/trace.jsonl` |
| Verdict + metrics | runner scorer | JSON (also on the episode row) | `runs/<id>/<ep>/verdict.json` |
| Trajectory plot | runner | PNG on the occupancy map | `runs/<id>/<ep>/trajectory.png` |
| Robot-visible recording | control supervisor | MCAP (rosbag2) of contract topics | `runs/<id>/<ep>/bag_0.mcap` |
| Robot package snapshot | runner | the run's `robot.yaml` + `contract.yaml` | `runs/<id>/package/` |
| Camera video | control supervisor (ffmpeg) | MP4 | `runs/<id>/<ep>/camera.mp4` |
| Controller log / agent transcript | controller | text / JSON lines | `runs/<id>/<ep>/controller.log` |
| Live snapshot | control → S3 (the runner stamps the run) | JPEG | `runs/<id>/live/front.jpg` |
| LeRobot v3 dataset (§5.8) | converter job | parquet + MP4 + JSON (the LeRobot tree), and the same as one `.tar` | `datasets/<id>/dataset/`, `datasets/<id>/<name>.tar` |
| Dataset record | API, converter job | DynamoDB item (`runId` `dataset#<id>`, `itemId` `#dataset`): runs, options, status, summary | `RunsTable` |

Run artefacts expire after 180 days (S3 lifecycle rule); datasets do not. Run metrics (success rate with Wilson interval,
durations, infrastructure failures) are aggregated when the run is read, not stored.

---

## 8. AWS deployment

One CDK app (`infrastructure/cdk`, aws-cdk-lib 2.275.0) with three stacks. The region is a context value
(`-c region=…` or `cdk.context.json`, which is not under version control, as are all deployment settings); nothing in the
app names an account or a region.

**RobotsSimPlatform**
- Cognito user pool: plain usernames, case-insensitive, email optional; no self sign-up; admin-created users
  (`scripts/add_user.sh`).
- DynamoDB `RunsTable`, on demand, with point-in-time recovery.
- Data bucket (packages, runs, build sources), private.
- HTTP API with a Cognito JWT authorizer on every `/v1` route, backed by an API Lambda (Python 3.12, arm64).
- Watcher Lambda for stopped tasks.
- Web app in a private S3 bucket behind CloudFront (Origin Access Control, security headers).

**RobotsSimFleet**
- **AMI.** EC2 Image Builder takes the ECS-optimised AL2023 GPU AMI and runs
  `infrastructure/ami/install_nvidia_driver.sh`:
  - removes the AMI's R580 driver (580.178.04), including its GRID `.run` leftovers and the boot-time kmod
    loader;
  - installs and version-locks **595.58.03**, the driver Isaac Sim 6.2.0 is tested on (open kernel module via
    DKMS, from NVIDIA's amzn2023 repo);
  - adds a boot unit that regenerates the CDI spec, and clears the ECS agent state.

  The build runs on a CPU instance. A validate phase checks DKMS, the RPM and the CDI unit. `-c gpuParentAmi`
  pins the parent AMI (otherwise the latest recommended ECS GPU AMI is read at deploy time).
- **Images.** ECR repositories `robots-sim/{sim,control,control-cpu,runner,dataset,bridge}` (keep the last 5
  images, 10 for `control-cpu` and `bridge`, which also get `<tag>-arm64` images from the CodeBuild ARM project
  `robots-sim-images-arm64`; `control-cpu` is the control Dockerfile's `cpu` target). CodeBuild project
  `robots-sim-images` (privileged, LARGE) builds them from `s3://<data>/builds/source.zip`, uploaded by
  `infrastructure/scripts/build_images.sh`. Images are tagged `:latest` and `:<source hash>`; a full build takes
  about 35 minutes. Every image carries BuildKit's inline cache and the control image's KVS builder stage is pushed as
  its own cache tag (`control:kvs-cache`), so a code-only change to the control stacks rebuilds `control` and
  `control-cpu` in about 3 minutes (21 minutes without the cache).
- **Network.** A VPC over 3 AZs with private subnets (no public IPs, no ingress) and one NAT gateway. S3 and
  DynamoDB gateway endpoints keep image layers and artefacts off the NAT. Rejected traffic goes to flow logs.
- **Capacity:**
  - ECS cluster `robots-sim` with Container Insights.
  - ASG of single-GPU instances, on demand, in prioritised order: **g4dn.2xlarge** (T4, 8 vCPU, 32 GB), then
    g6.2xlarge, g5.2xlarge, g4dn.4xlarge. g4dn.2xlarge is the smallest that meets Isaac Sim's 32 GB RAM
    requirement; the others are capacity fallbacks (`-c instanceTypes`).
  - 0 to `-c maxInstances` instances (default 2), scale-in protection, a capacity provider with managed scaling,
    termination protection and draining. The fleet scales back to 0 when idle (observed about 15 minutes after
    the last task).
  - ECS agent config: image pull inactivity timeout 30 minutes, image cleanup disabled, IMDS blocked for awsvpc
    tasks.
  - User data pre-pulls the sim image and records the driver version.
  - 200 GB gp3 root volume.
  - **Control GPU capacity (§3.8):** a second ASG (g4dn.xlarge → g6.xlarge → g5.xlarge, 0–2 instances,
    `-c controlGpuInstanceTypes`, `-c controlGpuMaxInstances`, the same AMI, 100 GB, pre-pulls the control image)
    behind the capacity provider `robots-sim-control-gpu`; only GPU control tasks name it.
- **Task definition `robots-sim-run`:**
  - **Packing: one task per instance.** The sim container reserves the GPU (`gpu_count=1`), and g4dn.2xlarge
    has 3 ENIs.
  - **Resources:** init 128 CPU units; sim 4096 CPU units, 1 GPU, 14–26 GB memory, 4 GB shared memory;
    bridge 128 CPU units; runner 512 CPU units.
- **Control task definitions (§3.8):** `robots-sim-control-arm64` (Fargate Graviton, `control-cpu:<tag>-arm64`),
  `robots-sim-control-cpu` (Fargate, 4 vCPU, 8 GiB, 40 GiB,
  `robots-sim/control-cpu`) and `robots-sim-control-gpu` (EC2 on the control GPU provider, 1 GPU, 3584 CPU units,
  8–14 GiB, `robots-sim/control`), role `ControlTaskRole`, security group `ControlSg` (8082 from the simulation
  tasks; the simulation group `TaskSg` accepts 7447 from it). Both log to `/robots-sim/runs` (`control/…`).
  - **Logs** go to the `/robots-sim/runs` log group.
- **API wiring:**
  - The SSM parameter `/robots-sim/fleet/config` holds the cluster, task family, subnets, security groups and
    container names. The API reads it at run time (cached 5 minutes; re-checked every 60 s while absent), so
    the stacks have no cross-stack cycle and deploying the fleet needs no API redeploy.
  - IAM for the API: `ecs:RunTask` on the task family in this cluster, `ecs:TagResource` on RunTask,
    StopTask/DescribeTasks in the cluster, ListContainerInstances/DescribeContainerInstances in it and Auto
    Scaling DescribeAutoScalingGroups/DescribeScalingActivities (launch timeline), and PassRole for the task and
    execution roles.
  - An EventBridge rule sends ECS task-state changes (STOPPED) to the watcher.
- **Live view:** the KVS signaling channels and streams `robots-sim-live-0…` (one per instance), and
  `LiveViewViewerRole` (§5.6).
- **Policy servers (§5.9):** one task definition per image in `POLICY_SERVERS` (`robots-sim-policy-simvla`, image
  `robots-sim/simvla`, port 8000) on the control GPU capacity; the runner starts it next to the control task.
- **MuJoCo engine (§5.13):** task definitions `robots-sim-mujoco` (Fargate, the `control-mujoco` image: CPU PyTorch,
  LeRobot, MuJoCo and OSMesa; 2 vCPU and 8 GB, or 8 vCPU and 16 GB for a checkpoint with `ENGINE_HOST=cpu`) and
  `robots-sim-mujoco-gpu` (the `control` image on the control GPU capacity, one T4) for runs with `ENGINE=mujoco`.
- **Datasets (§5.8):** the cluster also has the FARGATE capacity providers (its default strategy stays the GPU
  ASG). Task definition `robots-sim-dataset` (Fargate, x86-64, 4 vCPU, 16 GB, 100 GB ephemeral storage) with its
  own `DatasetTaskRole`; logs in `/robots-sim/datasets`. The fleet config's `dataset` entry tells the API how to
  start it; the API may run it and pass its role.
- **Task role (simulation task):** read `packages/*`; read and write `runs/*`; the RunsTable; RunTask on the two
  control task families, Describe/Stop/Tag on the cluster's tasks, PassRole for the control and execution roles.
- **Control task role:** read `packages/*` and trained models; put its own recordings only (§3.8); Bedrock invoke
  (foundation models and inference profiles); KVS ConnectAsMaster on the slot channels (plus DescribeStream and
  GetDataEndpoint on their streams). The watcher may also StopTask in the cluster (a run's control task).

**RobotsSimTraining** (optional; §5.10, §5.11)
- ECR `robots-sim/train` (LeRobot trainer on the SageMaker PyTorch DLC), `robots-sim/rl` (Isaac Lab RL) and
  `robots-sim/simvla`, each with its CodeBuild project; the built digests are published in SSM.
- `SageMakerExecutionRole`: reads `packages/*`, `training/*` and `sources/*` (a recipe from a folder), writes and
  prunes `training/*`, writes its own logs and metrics.
- API and watcher permissions to create, describe and stop training jobs named `rs-*`, pass that role,
  and read the training objects, logs and host metrics; an EventBridge rule sends job-state changes to the watcher.

**Cost while idle:** NAT gateway (≈$0.05/h plus data), DynamoDB and S3 storage, CloudFront. **While running:**
≈$0.94/h per g4dn.2xlarge (on demand, eu-west-2), plus the control task: Fargate 4 vCPU / 8 GiB ≈$0.20/h, or a
g4dn.xlarge ≈$0.62/h for a GPU stack; plus Bedrock tokens for agent runs.

---

## 9. External API

All `/v1` routes require a Cognito ID token. CORS is limited to the web app's origin. Members of the Cognito group
`automation` (an automated client's user, such as an AI Researcher project's) are **isolated** (`api/robots_sim_api/isolation.py`):
each sees and uses only what it created, what people (users outside the group) created, and everything the models and datasets
people made were made from, whoever made it (`shared_lineage` in `app.py`: the datasets, runs, models, training jobs and plugin
bundles a person's training job, imported model or dataset names, transitively), so an agent keeps full access to its
baselines' resources; the packaged catalog (robots, scenes, tasks, control stacks, packaged models) is never isolated. People's
runs and suites are not lineage roots: a person who evaluates one project's model does not publish it to the others. A record created by a member carries
`scope: isolated` next to `createdBy` (also a training's expert dataset, and a pushed component's `_provenance.json`, which lists
every member that pushed the same content). For another member's items the lists leave them out (before their limit), the detail
routes of runs, suites, datasets, imported models and trainings (with their sub-routes, `compare` and Record Demo) answer 404, the
catalog leaves out its trained and imported models (also from the model lists of control stacks and robots), and a request that names one (`resumeFrom`, `initFrom`, a run's or suite's
`model`, a `dataset`, a dataset's `runs`, a `component` bundle) is refused as if it did not exist. This check runs before the
ownership check, so its answer never names another creator. Members may also cancel, retry or delete only the runs, datasets,
models and training jobs they created. People are not restricted: the web app shows every project's runs and training jobs as
they happen. Records from before the rule were stamped by
`infrastructure/scripts/backfill_item_scope.py`. Names stay unique across users, so the models and dataset mixtures `rs experiment run` creates are named after the project, a hash of the robots-sim user and the hash of what they are (`candidate._item_name`): a re-created project (a new user) never asks for a name an earlier project's hidden item holds. Every call that starts work returns an `estimate` (an upper bound for a run:
every episode to its timeout).

```
GET  /v1/me                                       {user, fleet: live|stub}
GET  /v1/catalog | /v1/catalog/{robots|scenes|tasks|controllers}
GET  /v1/catalog/scenes/{name}/preview            presigned map preview
POST /v1/runs                                     → 202 run (status queued, or failed with the reason); "model" for a stack that runs models
GET  /v1/runs | /v1/runs/{id}                     header + episodes + aggregated metrics + launch timeline (§5.5; the list: current step)
POST /v1/runs/{id}/cancel | /retry                retry re-launches only episodes without a verdict
DELETE /v1/runs/{id}                              delete the run and all its resources (see below) → 200, or 202 while its task stops
GET  /v1/runs/{id}/live                           active?, current episode, live-view slot channel, presigned snapshot
GET  /v1/runs/{id}/chat?after=<itemId>            chat messages, agentReady
POST /v1/runs/{id}/chat                           {text} (≤ 2000 chars; /end ends the session)
GET  /v1/runs/{id}/episodes/{eid}/artifacts       presigned URLs
GET  /v1/live-view/{channel}/credentials          15-minute KVS viewer credentials + signaling endpoint + TURN servers for a slot
GET  /v1/costs[?since=]                           the caller's own runs, dataset jobs and trainings: estimate, status, cost; totals
POST /v1/components/uploads                       {bundle, files: [{path, size, sha256}], manifest, git} → presigned PUTs (checksummed)
POST /v1/components/uploads/{bundle}/complete     checks the uploaded checksums, writes the manifest that completes the bundle
POST /v1/datasets                                 {runs, name, onlySuccess, fps, vcodec} → 202 dataset (the converter job starts)
GET  /v1/datasets | /v1/datasets/{id}             status, summary; when done, presigned .tar and info.json + the S3 URI
DELETE /v1/datasets/{id}                          the dataset's files and record (its runs are kept) → 200, or 202 while its job stops
```

- **Deleting a run.** A run's resources are its DynamoDB items (header, episodes, chat), everything under
  `runs/<id>/` in S3 (instances, traces, verdicts, trajectory plots, videos, MCAP bags, live snapshot) and the
  CloudWatch log streams of every task it ran (`taskArns` on the header, including retries). Live-view slots
  and GPU instances are shared, so freeing them needs nothing. A finished run, or one whose task no longer
  exists, is purged at once; the header goes last, so a failure part-way can be retried. If the run's task is
  still alive, the API stops it and marks the header `deleting`, and the stopped-task watcher purges the run on
  ECS's STOPPED event, after which nothing can write to it any more. A repeated DELETE after 15 minutes purges
  regardless, in case the event was lost. The S3 deletion is limited to one run's own `runs/<id>/` prefix.
  Live tasks are found by the `startedBy=run:<id>` tag every RunTask sets, not only by the stored ARN. A run
  without stored task ARNs leaves its log streams to the log group's 30-day retention.
- **Stub mode.** Without a fleet, the API stays in stub mode: runs are recorded and failed immediately, never
  faked.
- **Validated parameters:** `AGENT_MODEL_ID`, `AGENT_MAX_TOOL_CALLS`, `SIM_RTF`, `EPISODE_TIMEOUT_SCALE`,
  `CONTROL_HOST` (a host family the stack fits, §3.8); with `ENGINE=mujoco` also `ENGINE_HOST`, `STALL_STOP_S` (3–120)
  and `VISUAL_RANDOMISATION` (0–2) (§5.13). A run's estimate scales with `EPISODE_TIMEOUT_SCALE`.
  `recordDataset` (run option) bags what the LeRobot export reads (§5.8).
- **Datasets.** `POST /v1/datasets` accepts 1–20 finished runs of one robot whose package has a `dataset`
  section, with at least one scored episode; for an arm, every run must have been recorded with
  `recordDataset`.
- **Limits:** at most 20 episodes per run, 20 runs per dataset.

---

## 10. Security (as built)

- **Sign-in required everywhere:**
  - No self sign-up; passwords of 12+ characters with complexity rules; optional TOTP MFA.
  - Every API route needs a JWT; unauthenticated calls get 401.
- **No public data paths:**
  - Both buckets block public access (direct access gets 403).
  - The site is reachable only through CloudFront (OAC).
  - Artefacts are reachable only through short-lived presigned URLs from the API.
- **Fleet network:**
  - No inbound access to instances; private subnets. The only ingress between tasks (§3.8): control tasks →
    simulation tasks on TCP 7447 (the bridge: the run's password, the contract only) and simulation tasks →
    control tasks on TCP 8082 (the control API: the run's bearer token).
  - Instances are reached for debugging through SSM only.
  - Tasks cannot reach instance metadata.
- **Ground-truth isolation:**
  - separate volume for `/trace`, in the simulation task only;
  - separate ROS domain for plane 2; the control stack in its own task, its own DDS domain and its own role,
    reaching the robot only through the bridge's contract allow-list (§3.8);
  - runtime and static contract audit before every run, fail-closed;
  - the agent's command gate pre-approves only `/cmd_vel` and `/navigate_to_pose`.
- **Least-privilege IAM:**
  - The API can run tasks only of the `robots-sim-run` and `robots-sim-dataset` families in the robots-sim cluster.
  - The task role is scoped to the data prefixes and the runs table, and may start and stop only the control
    task families. The control task's role cannot read `runs/` or the runs table, and writes only its own
    recordings.
  - The dataset converter's role reads `runs/*` and `packages/*`, writes `datasets/*`, and updates only
    `dataset#…` items (DynamoDB leading-key condition).
- **Live view:** browsers get 15-minute, viewer-only KVS credentials for the slot channels, never the API's
  or the publisher's role. The publisher's credentials stay in its own process, and its logs are redacted.
- **Retention:** run artefacts expire after 180 days; DynamoDB has point-in-time recovery.

---

## 11. Repository layout

The README's table lists every top-level folder. Within them: `contracts/robots_sim_contracts/` is the dependency-free
library every side shares (packages, instances, scoring, statistics, audits, components, datasets, training registry);
`images/<name>/` holds one container image each (Dockerfile and its Python package); `packages/` the robot, scene,
task, controller and model packages; `client/` the `rs` command line and SDK; `examples/` components and an
SDK walkthrough; `integrations/autoresearch/` the AI Researcher extension (§5.14) and `integrations/demos/` its
projects; `tests/` the offline tests (`python -m pytest`, no AWS account needed).

---

## 12. Risks and constraints

| # | Item | Status |
|---|---|---|
| R2 | RMW and library mismatch between Isaac's bundled ROS libs and the control image | Resolved: CycloneDDS on both sides, standard messages only. |
| R3 | Reset fidelity | Resolved for the measured cases: articulation-aware teleport plus policy reset; 30 episodes per boot pass for H1, 20 per boot for the arm. |
| R4 | Plane-2 services visible to the controller | Resolved: separate domain, deny patterns, and the runtime audit. |
| R5 | awsvpc ENI density | Not binding: one GPU task per instance by design. |
| R7 | Locomotion policy fidelity in the standalone app | Measured per policy by the parity gate (§5.11). NVIDIA's bundled Go2 policy does not turn in place, so Go2's Nav2 settings avoid in-place turns; NVIDIA's pretrained Go2 checkpoint falls in Isaac Sim's runner and is not offered. |
| R8 | Nav2 on a legged base | Works with per-robot overrides (polygon footprint, looser progress checker, slower turns; for Go2 no rotate-to-heading and a higher angular acceleration, because RPP ramps from the measured turn rate). |
| R9 | Isaac Sim and driver drift | Pinned: Isaac Sim 6.2.0, driver 595.58.03 baked into the fleet AMI; Isaac Lab at a pinned commit. |
| R10 | Isaac Sim EULA and NGC redistribution | Images are built in the deploying account from NGC; a deploying account accepts the NVIDIA Omniverse licence itself, and RL and VLA recipes require `acceptLicence`. |
| R11 | Licences of robot assets and policies | Assets and NVIDIA policies are referenced from the Isaac Sim asset root at run time, not redistributed. |
| R12 | GPU capacity in eu-west-2 | g7e, g5 and g6 training capacity is intermittent (a g7e.12xlarge waited 47 min; g6.12xlarge never started) and the training quota is one job per instance type; the training service falls back and waits (§5.11). The fleet's GPU group allows 2 instances; a run that ECS cannot place is queued again. |
| R13 | Real-time factor of legged and arm runs on a T4 | ≈0.4-0.55: episodes take about twice their simulated time. |
| R14 | Transfer of demonstrations between simulators | Demonstrations recorded in Isaac Lab are not guaranteed to work in robots-sim (the striking SO-101 PPO expert: 4/20 on replay; the reset-curriculum expert with rate-limited actions: 18/20; the scripted expert: 20/20); the replay check measures it (§5.11). |

---

## 13. What was verified

**End to end, from the deployed API, on the ECS fleet (g4dn.2xlarge, driver 595.58.03):**

| Run | Result |
|---|---|
| Rover, Nav2 waypoints, 2 episodes | 2/2 succeeded, 3/3 waypoints each; all artefacts in S3; live snapshot shown |
| Live video (KVS WebRTC), rover and quadruped | headless Google Chrome via `live_view_test.py`: 320×240 H.264 decoded at ≈4.4 fps (rover, 5 Hz camera at RTF ≈0.9) and ≈2 fps (quadruped, RTF ≈0.4); the deployed web app plays it after sign-in on the run page |
| Quadruped, Nav2 waypoints, 2 episodes | 2/2 succeeded, 0 collisions, 0 falls |
| Rover and quadruped chat sessions (fm_agent) | succeeded (localisation, drive to the loading bay, look, `/end`) |
| Failed task | the watcher marks the run failed with ECS's stop reason |
| Fleet scale-in | back to 0 instances after the last task |
| SO-101 PickOrange, SmolVLA, 2 × 2 episodes | one full success (3/3 oranges), then 1/3, 2/3, 0/3; live video 640×480 at ≈11 fps |
| H1 patrol suite, 30 episodes per policy | NVIDIA bundled 30/30, Isaac Lab pretrained 30/30, trained in robots-sim 26/30 |
| Go2 patrol suite, 10 episodes per policy | bundled 10/10, trained in robots-sim 10/10, NVIDIA's Isaac Lab checkpoint 0/10 (falls) |
| SO-101 lift, SmolVLA and SimVLA through the strands-robots loop, 30 seeded starts (seed 42) | SmolVLA 20/30, SimVLA 15/30; against the previous loop on the same starts: no difference (McNemar p = 0.73 and 1.0) |
| SO-101 scripted demonstrations replayed through the loop (20 recorded starts) | 20/20 |
| A component from a folder (pinned dependency installed, then read from the cache) and a `rs experiment run` | 4 min 43 s, $0.16; repeat 0.3 s from the cache |
| fm_agent on strands-robots 0.6, waypoint tours and a chat session | rover 3/3, Spot 3/3; chat: pose, drive to the loading bay, look, end |
| A control stack from a folder (kind controller) in a scripted search, then sealed seeds | `given` 3/3, `nearest` 1/3; sealed 3/3; $1.03 |
| A policy server from an image the fleet defines no task for | SimVLA 2/3 from its task made from the server template |
| `rs train` (Cartpole RL recipe) | succeeded, $2.42 |
| The MuJoCo engine against Isaac Sim, the same model and 10 seeded lift starts | MuJoCo 84 s, < $0.01; Isaac 20 min, $0.47; same verdicts |
| A recipe from a folder (`bc_state`): trained, registered, then run | job 6 min, $0.12; the model ran 5 lift episodes from the same folder (0 lifts: a state-only model) |
| SO-101 lift suite on 20 recorded starts | PPO expert replay 4/20, SmolVLA fine-tuned on that expert's data 1/20 |
| SO-101 scripted demonstrations replayed (2 × 20 recorded starts) | 20/20 and 20/20 |
| SO-101 lift, ACT / Diffusion Policy / SmolVLA on the same 60 scripted demonstrations, 30 seeded starts | 4/30, 5/30, 15/30 (SmolVLA better than each, McNemar p = 0.013) |
| SO-101 lift data size, SmolVLA on 25 / 50 / 100 / 200 / 280 scripted demonstrations, 30 seeded starts | 15, 14, 24, 20, 15 of 30 (100 better than 25, 50 and 280; McNemar p ≤ 0.012) |
| SO-101 lift robustness, randomisation level 0 / 0.5 / 1 / 2 | trained unrandomised: 16, 19, 17, 8 of 30; trained on level-1 demonstrations: 10, 15, 14, 7 of 30 |
| SO-101 lift, SmolVLA trained on each dataset, 30 seeded starts | scripted demonstrations 16/30, PPO expert's 1/30, another task's 0/30 (McNemar p = 3 × 10⁻⁵ against the latter) |
| RL recipes on SageMaker | every recipe of §5.11 trained, evaluated and published |
| MuJoCo PickOrange, scripted expert, 3 episodes with `EPISODE_TIMEOUT_SCALE` 0.75, `STALL_STOP_S` 20, `VISUAL_RANDOMISATION` 1 | 2/3 successes, 2.33 of 3 oranges per episode; the failed episode ended at its scaled 91.8 s |
| MuJoCo DAgger run (SmolVLA 15k driving, the expert relabelling, `beta` 0.3, `recordDataset`) | per episode a 1 800-frame recording whose labels differ from the executed actions, an H.264 video (front and wrist, 5 fps), the trace and the verdict |
| `rs experiment run` of the PickOrange harness (3 episodes, `items_placed`) | first experiment: candidate and baseline, `--eval-wait` exit 76 then resumed the same suite, $0.14; the next commit ran the candidate only (`baseline_cached`), $0.07 |
| `smolvla_base` with `learningRate`, `imageAugmentation`, `seed`, 300 steps | smoke stage passed with the flags, trained, $1.57 |

**Manipulation port, measured against LeIsaac** (SmolVLA-PickOrange; published on Isaac Sim 5.1: 8/15 oranges,
2/5 strict successes). robots-sim on Isaac Sim 6.2, T4, async mode: 12/27 oranges (44 %), 2/9 strict
successes (dev box seed 1: 6/15 and 1/5; fleet, two runs: 6/12 and 1/4). The offline replay of training frames through the
policy reproduces the recorded actions within 3–5 motor units per joint, so the policy pipeline (state units,
image layout, normalisation, prompt) matches training. Pausing the simulation while the policy infers (as
LeIsaac's evaluation does) did not help: 0/15 on the same seed.

**Also verified:**
- Platform smoke test (`smoke_test_api.py`): anonymous calls rejected, catalog, run validation, run launch.
- Unauthenticated access to the data bucket is denied.
- 442 offline tests pass, 5 skipped without an optional tool such as USD or the Zenoh bridge (including validation of every package, the LeRobot export loaded with LeRobot 0.4.4, and
  checks that the fleet's roles can read and write every file the services exchange).

---

## 14. References

- Isaac Sim — [ROS 2 Reference Architecture](https://docs.isaacsim.omniverse.nvidia.com/latest/ros2_tutorials/overview/ros2_reference_architecture.html) ·
  [ROS 2 installation](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_ros.html) ·
  [`isaacsim.ros2.sim_control`](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/py/source/extensions/isaacsim.ros2.sim_control/docs/index.html) ·
  [ROS 2 Control (in-process)](https://docs.isaacsim.omniverse.nvidia.com/latest/ros2_tutorials/robot_control/tutorial_ros2_control.html) ·
  [Isaac Sim 6.2 requirements (tested driver)](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html)
- ROS — [simulation_interfaces](https://github.com/ros-simulation/simulation_interfaces) ·
  [Gazebo + Simulation Interfaces](https://gazebosim.org/docs/latest/ros2_sim_interfaces/) ·
  [nav2_docker](https://github.com/ros-navigation/nav2_docker)
- Zenoh — [zenoh-plugin-ros2dds](https://github.com/eclipse-zenoh/zenoh-plugin-ros2dds) · [rmw_zenoh](https://github.com/ros2/rmw_zenoh)
- Policies — [openpi remote inference](https://github.com/Physical-Intelligence/openpi/blob/main/docs/remote_inference.md) ·
  [LeRobot async inference](https://huggingface.co/docs/lerobot/main/en/async) ·
  [Isaac Lab-Arena](https://developer.nvidia.com/isaac/lab-arena)
- AWS — [ECS awsvpc networking](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/task-networking-awsvpc.html) ·
  [ECS GPU workloads](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/ecs-gpu.html) ·
  [Guidance: Physical AI for Robotics](https://docs.aws.amazon.com/solutions/physical-ai-for-robotics-on-aws/)
- Community — [strands-labs/robots](https://github.com/strands-labs/robots)

Content from external sources was rephrased for compliance with licensing restrictions.
