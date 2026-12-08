# Extending robots-sim: new scenes, robots, control stacks and policies

This guide explains how to add the things people most often need: a **simulation scene**, a **robot**
(including your own robot asset), a **control stack**, and a **policy or control stack from a folder** of your own
repository (a component, no image build), for mobile robots (navigation) and for arms (manipulation). Tasks, which connect them, are covered too. Each
section gives the steps, the files and fields you edit, the rules the system enforces, and how to check your
work before anything reaches the deployed fleet.

- [How extensions work](#how-extensions-work)
- [The workflow](#the-workflow-same-for-every-kind)
- [Adding a scene](#adding-a-scene)
- [Adding a robot](#adding-a-robot)
- [Adding a task](#adding-a-task)
- [Adding a control stack](#adding-a-control-stack)
- [Manipulation: arms, table-top scenes, VLA control stacks](#manipulation-arms-table-top-scenes-vla-control-stacks)
- [A policy from a folder (a component)](#a-policy-from-a-folder-a-component) · [An autoresearch project](#an-autoresearch-project)
- [External assets (assets.yaml)](#external-assets-assetsyaml)
- [Test on a GPU dev box](#test-on-a-gpu-dev-box)
- [Publish and run](#publish-and-run)
- [Troubleshooting](#troubleshooting)
- [Reference](#reference): [robot.yaml](#robotyaml) · [contract.yaml](#contractyaml) ·
  [nav2_overrides.yaml](#nav2_overridesyaml) · [scene.yaml](#sceneyaml) · [task.yaml](#taskyaml) ·
  [controller.yaml](#controlleryaml) · [validator checks](#what-the-validator-checks)

---

## How extensions work

Robots, scenes, tasks and control stacks are **packages**: folders under `packages/`, one per item.

```
packages/
  robots/<name>/       robot.yaml, contract.yaml, nav2_overrides.yaml (mobile) [, usd/… your robot asset]
                       [, assets.yaml -> fetched/: third-party files downloaded at publish time]
  scenes/<name>/       navigation: generate.py (optional), scene.usda, map.pgm, map.yaml, scene.yaml
                       manipulation: scene.usda, scene.yaml (tracked objects) [, assets.yaml]
  tasks/<name>/        task.yaml
  controllers/<name>/  controller.yaml          (+ the code: images/control/robots_sim_control/controllers/<module>.py)
```

- **Publishing:** `infrastructure/scripts/publish_packages.py` uploads the folder to S3 and writes the catalog the
  web app shows.
- **At run time:** every run copies the published packages into its containers. The simulator, the control stack
  and the runner all read the same files.
- **No image rebuilds for data:** a new scene, robot or task is only data, so it never needs an image rebuild and
  is live as soon as it's published.

**What needs what:**

| You add / change | Edit | Image rebuild? | Then |
|---|---|---|---|
| A scene | `packages/scenes/<name>/` | no | validate → publish |
| A robot with a USD you supply, or from the Isaac Sim library | `packages/robots/<name>/` | no | validate → dev-box test → publish |
| A legged robot with a policy Isaac Sim ships (Spot, ANYmal, Go2) | `packages/robots/<name>/` | no | validate → dev-box test → publish |
| A fixed-base arm (joint-position drives, cameras on any link) | `packages/robots/<name>/` | no | validate → dev-box test → publish |
| A table-top scene with tracked objects, a manipulation task | `packages/scenes/<name>/`, `packages/tasks/<name>/` | no | validate → dev-box test → publish |
| A task | `packages/tasks/<name>/` | no | validate → publish |
| A control stack | `packages/controllers/<name>/` + a Python module | **control image** | validate → dev-box test → build the control image → publish |
| A policy (arm) or a control stack (any robot) from a folder | a component folder anywhere (`component.yaml`) | no | `rs local run` → `rs push` → `rs run` / `rs suite` |
| A VLA or other model-based control stack | as a control stack + its weights in `images/control/fetch_models.py` | **control image** | see [VLA control stacks](#a-vla-control-stack) |
| A new base type, a custom locomotion policy, a new sensor type | `images/sim/sim_app/` | **sim image** | see [what needs code](#what-needs-code) |

**How the pieces connect.** Robots, tasks and control stacks declare *capability profiles*: `core`,
`base_wheeled`, `base_legged` or `manipulator`, and `sensors`.
- A robot is offered every control stack whose `compatible_profiles` overlap its `profiles` (and, if the stack
  lists `robots`, only those robots: a policy trained for one embodiment).
- A task can run on a robot under the same rule.
- A navigation task picks its waypoints by *name* from the scene's `locations`, so it runs in any scene that
  defines those names. A manipulation task names the scene's tracked *objects*. Scenes and tasks have a `kind`
  (`navigation`, the default, or `manipulation`), and the two kinds never mix.

The validator prints both matrices: which stacks each robot gets, and which scene × task pairs work.

---

## The workflow (same for every kind)

```bash
python3 scripts/new_package.py <kind> <name>     # 1. scaffold from a commented template
#    kinds: robot-wheeled | robot-legged | robot-arm | scene | scene-manipulation | task | task-manipulation
#           | control-stack | control-stack-arm
#    <name>: lower-case letters, digits, underscores; it becomes the folder, the package name, the ROS namespace
# 2. edit the files it lists (every field is commented in the template; reference tables below)
python3 scripts/validate_packages.py             # 3. offline checks (no AWS, no GPU); fix every ERROR
# 4. robots and control stacks: run it on a GPU dev box (docker compose), see "Test on a GPU dev box"
IMAGES=control infrastructure/scripts/build_images.sh            # 5. control stacks only: ship the code
python3 infrastructure/scripts/publish_packages.py --bucket <DataBucketName>   # 6. publish (validates again)
```

The new item appears in the web app at once: on the Scenes or Robots page, and in the New simulation form.
`publish_packages.py` refuses to publish if the validator finds errors.

`python -m pytest` also validates every package in the repository. A broken package fails the tests.

---

## Adding a scene

A scene package is four files that must agree with each other:

| File | What it is | Used by |
|---|---|---|
| `scene.usda` (or `.usd`) | the 3D world: floor, walls, obstacles as PhysX colliders, lights; no robot | the simulator |
| `map.pgm` + `map.yaml` | the occupancy map the robot localises and plans on | Nav2 in the control stack |
| `scene.yaml` | the manifest: spawn poses, named locations, obstacle footprints | tasks, the ground-truth scorer, the web app |

If the map doesn't match the stage, AMCL mislocalises. If the obstacle list doesn't match the stage, collisions
are scored wrongly. That's why the recommended way generates all four from one description.

### Option A (recommended): generate the scene from a layout

```bash
python3 scripts/new_package.py scene small_hall --display "Small hall (2 shelf rows)"
# edit packages/scenes/small_hall/generate.py: the room, the boxes, the named locations
python3 packages/scenes/small_hall/generate.py         # writes scene.usda, map.pgm, map.yaml, scene.yaml
python3 scripts/validate_packages.py
```

`generate.py` describes the scene with `contracts/robots_sim_contracts/scenegen.py`:

```python
LAYOUT = Layout(
    name="small_hall",                                  # = the folder name
    display_name="Small hall (2 shelf rows)",
    room=((-8.0, 8.0), (-5.0, 5.0)),                    # inner wall faces in metres; walls are added for you
    obstacles=[Box("ShelfNorth", -1.0, 2.5, 8.0, 0.8, 2.0, (0.15, 0.35, 0.75)),   # name, cx, cy, sx, sy, sz, colour
               Box("Pillar", 4.5, 1.0, 0.4, 0.4, 2.0)],
    locations={"dock": (-6.5, 0.0, 0.0),                # name -> (x, y, yaw in radians)
               "loading_bay": (6.5, 0.0, 0.0)},
    spawns=["dock"],                                    # where robots may start
)
```

From this you get:

- **Stage:** the walls and every box as colliders, an invisible collision plane as the floor, yellow markings at
  the named locations (handy in the camera view), and lights.
- **Map:** a 5 cm occupancy map with the same boxes.
- **Manifest:** the spawns, the locations and the obstacle footprints.

The bundled `warehouse_demo` is built exactly this way (`packages/scenes/warehouse_demo/generate.py`). Edit the
layout and re-run it; never edit the outputs by hand.

### Option B: bring your own USD stage

Use this for an existing environment, such as a CAD conversion or a scene from the Isaac Sim asset library. You
provide the four files yourself:

1. **Stage** (`scene.usda` or `.usd` in the package; anything it references must be in the package or at a URL):
   - `defaultPrim` is `World`. The robot is added at `/World/Robot`.
   - `upAxis = "Z"` and `metersPerUnit = 1`.
   - Every obstacle the robot can hit has a collider (`PhysicsCollisionAPI`).
   - The floor is a collider. Prefer a large invisible `Plane` with a collider: a big scaled cube as the floor
     made the wheeled robot yaw about 80° in 3 s.
   - No robot in the stage. A `/World/PhysicsScene` is optional; the simulator adds one and sets its rate.
2. **Map** (`map.pgm` + `map.yaml`, ROS `map_server` format, `mode: trinary`, 8-bit binary PGM):
   - It must be in the **world frame**: map coordinate (x, y) is world (x, y) in the stage (`origin` = world
     position of the bottom-left pixel).
   - Build it with Isaac Sim's occupancy-map generator (`isaacsim.asset.gen.omap`) on the stage, or by
     rasterising your obstacle footprints.
   - A SLAM map works too, if you then align it to the world frame.
3. **Manifest** (`scene.yaml`, see the [reference](#sceneyaml)):
   - `spawns` and `locations` in world coordinates.
   - `obstacles` as axis-aligned boxes (`center`, `size`) covering everything the robot can collide with. The
     ground-truth scorer flags a collision when the robot's footprint comes within 2 cm of one of these boxes.
     It does **not** read the USD.
   - `map_frame_equals_world: true`.

For a `.usd` (binary) stage the validator can't check `defaultPrim`, the up axis or the units. Test the scene on
a dev box before publishing.

### Rules every scene must follow

| Rule | Why | Checked by |
|---|---|---|
| Name the usual start location `dock` and list it in `spawns` | The bundled tasks start at `dock` (and `inspection` returns there) | validator (scene × task table) |
| Use the bundled location names where they make sense: `aisle_ab_west`, `aisle_ab_east`, `aisle_bc_west`, `aisle_bc_mid`, `aisle_bc_east`, `loading_bay`, `north_corner`, `south_corner`. Or [write a task](#adding-a-task) with your own names | Tasks pick waypoints by name; names the scene lacks are skipped | validator (scene × task table) |
| Every spawn and location is on a free map cell, inside the map, outside every obstacle box | Otherwise the robot starts in a wall or a goal is unreachable | validator (ERROR) |
| Keep goals at least the robot's footprint radius + about 0.3 m away from obstacles | Nav2's inflation keeps the robot away from walls | validator (WARN per robot) |
| Avoid mirror-symmetric layouts | A 2D lidar can't tell identical aisles apart, so AMCL jumps to the twin (measured: 4.6 m error) | your eye |
| Keep it textured enough to see something | The agent's `look` tool and the live view show the camera image | your eye |

Locations carry a heading (`yaw`). Tasks with `heading_tolerance_rad` set (such as `inspection`) score it.

---

## Adding a robot

The simulator plays the robot's *embedded controller*. For wheeled robots that's wheel kinematics and a motor
watchdog; for legged robots, an RL locomotion policy. It also provides sensors and odometry with realistic drift.
The control stack only ever sees ROS 2 topics, exactly as on the real robot. So adding a robot means describing
its hardware in `robot.yaml`; no code is involved for the supported base types.

**Supported out of the box:**

| Base | Requirements | Reference package |
|---|---|---|
| **Wheeled**, differential or skid-steer | A USD with one articulation and revolute wheel joints | `packages/robots/rover` (NVIDIA Nova Carter) |
| **Legged**, quadruped or humanoid | One of the policies Isaac Sim 6.2 ships (`spot`, `go2`, `h1`, `anymal`), or a policy bundle trained with an Isaac Lab recipe and listed under `sim.policy.models` | `packages/robots/quadruped` (Spot), `go2` (Unitree Go2), `h1` (Unitree H1) |

**Sensors:** one 2D lidar (PhysX ray casts, gravity-levelled), any number of RGB cameras (JPEG over ROS), an IMU,
and odometry with a per-episode drift.

**Legged robots under Nav2.** A locomotion policy that does not follow small or in-place commands stalls Nav2's
controller: Regulated Pure Pursuit ramps its command from the measured turn rate, so a robot that does not start
turning keeps receiving the same small command. Check a policy with the parity gate of an RL recipe (its schedule
includes small turns and walks) and tune `nav2_overrides.yaml` accordingly. NVIDIA's Go2 policy does not turn in
place; `packages/robots/go2/nav2_overrides.yaml` therefore sets `use_rotate_to_heading: false`, a yaw goal
tolerance of π and `max_angular_accel: 6.0`. A run with `params: {"SIM_DEBUG": "1"}` logs the base command the
simulator receives.

### Wheeled robot, step by step

```bash
python3 scripts/new_package.py robot-wheeled my_amr --display "My AMR"
```

1. **The asset.** Set `sim.usd` in `robot.yaml` to one of:
   - **your own USD, inside the package**: put it at `packages/robots/my_amr/usd/my_amr.usd`, with every texture or
     mesh it references (relative paths inside the package). The whole package folder is copied into every run.
   - **an asset from the Isaac Sim 6.2 library**: `Isaac/Robots/<Vendor>/<Model>/<file>.usd`.
   - **a URL**: `omniverse://…`, `https://…`.

   The USD must contain **one articulation** (a prim with `ArticulationRootAPI`) with **revolute joints for the
   wheels**. Casters may be passive joints. The robot's own built-in sensors are ignored; the package declares the
   sensors.

2. **Find the joint and link names.** Run the probe on a GPU dev box. It loads the robot into a scene and prints
   the articulation roots, `dof_names`, `link_names` and the prim tree as JSON:

   ```bash
   docker run --rm --gpus all -e ACCEPT_EULA=Y -e NVIDIA_DRIVER_CAPABILITIES=all -v "$PWD/packages:/packages:ro" \
     --entrypoint /isaac-sim/python.sh robots-sim/sim:dev /opt/robots-sim/sim_app/probe.py \
     --scene /packages/scenes/warehouse_demo/scene.usda --robot /packages/robots/my_amr/usd/my_amr.usd
   ```

   For Nova Carter it reports `"articulation_roots": ["/World/Robot/chassis_link"]` and
   `"dof_names": ["joint_caster_base", "joint_wheel_left", "joint_wheel_right", …]`.
   - Copy the wheel joint names into `base.left_joints` / `base.right_joints`.
   - Set `sim.base_link_prim` to the articulation root's link, relative to `/World/Robot` (here `chassis_link`).

3. **Kinematics:**
   - `base.wheel_radius` and `base.track_width` (the distance between the left and right wheel contact points), in
     metres.
   - `base.kinematics: diff`, or `skid` for several wheels per side. Raise `slip_factor` above 1 if a skid-steer
     robot under-turns.
   - `max_linear` and `max_angular` clip `/cmd_vel`.

4. **Physics:**
   - `sim.physics_dt` is the physics step (0.01 = 100 Hz suits most wheeled robots).
   - `sim.render_dt` is the control and render frame; it must be a whole multiple of `physics_dt`.
   - `sim.spawn_z` is the height of the robot prim's origin at spawn (a few cm above the floor).

5. **Sensors.** Each sensor has a `mount: [x, y, z, roll, pitch, yaw]` in `base_link` (metres, radians):
   - Mount the lidar where its beams clear the robot's own body.
   - Mount cameras above or in front of any housing or glass.
   - The **first camera** is the one used for the live view, the episode video and the agent's `look` tool.
   - The control stack builds its URDF (frames only) from these mounts.

6. **Footprint and safety:**
   - `footprint.polygon` is the robot's outline in `base_link` (metres). It's used for collision scoring and is
     copied into Nav2.
   - `footprint.radius` is its circumscribed radius.
   - `safety.max_tilt_rad` and `fall_height` define the tipped-over and fallen incidents.

7. **`nav2_overrides.yaml`:** copy the same polygon into both costmaps' `footprint`, and set the speeds (≤ the
   `base` limits) and the inflation radius.

8. **`contract.yaml`:** the scaffold already matches the template's sensors. If you rename or add sensors, update
   `robot_io.provides` and `controller.allow_topics`. The validator tells you exactly which topics don't match.

9. **Check it:** `python3 scripts/validate_packages.py`, then [run it on a dev box](#test-on-a-gpu-dev-box) with
   `ROBOT=my_amr` and check that it drives straight, turns in place and reaches the waypoints.

### Legged robot, step by step

```bash
python3 scripts/new_package.py robot-legged my_dog --display "My quadruped"
```

- **Policy:** set `sim.policy.spec` to `spot`, `anymal` or `go2`. Each Isaac Sim policy spec brings its own robot
  USD, joint order, gains and observation layout, so there is no `sim.usd` for legged robots.
- **Physics rate:** set `sim.physics_dt` to the policy's training rate (Spot: 0.002 = 500 Hz). The simulator
  checks it at start and refuses to run on a mismatch.
- **Body and spawn:** set `sim.base_link_prim` to the trunk link (Spot: `body`) and `sim.spawn_z` to the standing
  trunk height. Too low and the robot spawns inside the floor; too high and it drops.
- **Settling:** `base.stand_settle_s` is how long the policy holds a zero command after spawn or reset before the
  robot counts as ready.
- **Speed:** legged robots simulate slower. Spot runs at a real-time factor of about 0.4 on a T4 (500 Hz physics),
  so episodes take about 2.5× wall time.
- **Rest of the package:** sensors, footprint, safety (`fall_height` matters for legged robots), Nav2 and contract
  work as for wheeled robots.

### What needs code

These need changes to the sim image (`images/sim/sim_app/`) and a rebuild (`IMAGES=sim build_images.sh`):

- **A new base type** (Ackermann, omnidirectional, a mobile manipulator): a new `Adapter` in `adapters.py`,
  selected by `base.type`. Fixed-base arms are supported already (`base.type: arm`, see
  [Adding an arm](#adding-an-arm)).
- **A legged robot with your own trained policy:** a policy spec for `isaacsim.robot.policy.examples`
  (`RobotPolicyRunner`), or a new adapter.
- **A new sensor type** (depth camera, 3D lidar): a sensor model in `sensors.py` plus its topics in `ros_io.py`
  and in `expected_robot_io()` (`contracts/robots_sim_contracts/validate.py`).

---

## Adding a task

```bash
python3 scripts/new_package.py task patrol --display "Patrol"
```

A task is the instruction a control stack gets, how its episodes are generated, and how ground truth judges them.

- **Episode generation (seeded):**
  - Each episode starts at `instances.spawn`, offset by up to `start_noise_m` / `start_noise_rad`.
  - It then visits `waypoints_per_instance` locations drawn from `instances.candidates`, plus an optional
    `return_to`.
  - The same seed always gives the same episodes, so two control stacks can be compared on identical episodes.
- **The instruction:** `{waypoints}` in it is replaced with the chosen locations and coordinates.
- **Success**, judged from ground truth only:
  - every waypoint reached within `waypoint_tolerance_m`;
  - in order if `ordered`;
  - with the location heading within `heading_tolerance_rad` if that is set;
  - at most `max_collisions` collisions, and no fall unless `allow_fall`.
- **Chat tasks:** `interactive: true` (with `requires_llm: true`) makes it an operator chat session, like
  `tasks/operator_chat`.

Candidates that a scene doesn't have are skipped. The validator's scene × task table shows where your task can
run.

---

## Adding a control stack

A control stack is what decides how the robot moves:

- `nav2_waypoints`, a scripted baseline;
- `fm_agent`, a Strands agent on Amazon Bedrock;
- or your own planner, policy or agent.

It runs in the **control container**, the robot's companion computer. There, Nav2 and `robot_state_publisher`
are already up and the robot is localised.

```bash
python3 scripts/new_package.py control-stack my_stack --display "My control stack"
# -> packages/controllers/my_stack/controller.yaml
# -> images/control/robots_sim_control/controllers/my_stack.py   (a working Nav2 waypoint follower to start from)
```

### What the module must do

The supervisor runs `python -m <entrypoint>` once per episode, with `EPISODE_DIR` set. The module must:

1. **Read the episode:** `Episode()` gives `instruction`, `waypoints` (`{name, x, y, yaw}` in the map frame) and
   `timeout_s`.
2. **Drive the robot through the robot's contract only.** `Robot()` gives:
   - `go_to(x, y, yaw, timeout_s)`, which sends a Nav2 NavigateToPose and returns `(ok, reason)`;
   - `current_pose()`, the AMCL pose;
   - `camera_jpeg(topic)`, the latest image from a robot camera;
   - `recover()`, which clears the costmaps;
   - `stopped`, which turns True when the episode is being stopped.

   You may also create your own `rclpy` nodes on the topics and actions in `contract.yaml` (`allow_topics`,
   `allow_actions`), for example `/cmd_vel`, `/scan` or the cameras.
3. **Start-up:** a stack that needs time before it can act (loading a model) creates `Episode(ready=False)` and
   calls `ep.ready()` when it can; the runner starts the episode's clock only then (at most
   `CONTROLLER_READY_TIMEOUT_S`, 300 s). `Episode()` is ready at once.
4. **Claim once:** `ep.claim("done" | "failed" | "stopped", **details)`. The claim is what the stack believes. The
   verdict comes from ground truth, and a "done" claim that ground truth contradicts is reported as such.
5. **Stop promptly:** on SIGINT or SIGTERM, return within about 10 s. The runner stops the stack at the episode
   timeout, when it claims, or when the robot falls.

### Rules (enforced)

- **Static contract audit.** It runs before every run and in the validator. The module may not import simulator
  APIs (`omni`, `isaacsim`, `pxr`, `carb`), use the simulator-control service interfaces, or touch the
  ground-truth trace. It scans the whole file, comments included. Ground truth is physically out of reach anyway:
  it's on a volume the control container doesn't mount and on a ROS domain it doesn't join.
- **Entrypoint location.** `controller.yaml: entrypoint` must be a module in
  `images/control/robots_sim_control/controllers/`, the package the audit covers. Anything else is refused at run
  time.
- **Runtime audit.** Before the first episode, the live ROS graph must show every topic in the robot's contract,
  and nothing matching its `deny_patterns`.

### Dependencies, LLMs, chat

- **Python dependencies:** add them to the venv line in `images/control/Dockerfile` (pinned versions) and rebuild
  the control image. Stacks run with `/opt/venv/bin/python`, which also sees the ROS packages.
- **LLM stacks:** set `uses_llm: true` and `model_id_default`. The task role can call Bedrock. Users can override
  the model per run (`params.AGENT_MODEL_ID`). `fm_agent.py` is the reference: a Strands agent whose
  motion tools go through strands-robots' ROS command gate (`STRANDS_ROS_ALLOW` names the allowed surfaces).
- **Chat mode:** operator messages arrive as lines in `EPISODE_DIR/inbox.jsonl`. Replies and tool calls go to
  `EPISODE_DIR/transcript.jsonl`, and `/end` ends the session. See `fm_agent.py`.

### Ship it

Order matters, because the package points at code that must already be in the image:

```bash
python3 scripts/validate_packages.py                         # entrypoint exists, static audit clean
IMAGES="control control-cpu" infrastructure/scripts/build_images.sh   # ~3 min for a code change; new runs use :latest
python3 infrastructure/scripts/publish_packages.py --bucket <DataBucketName>
```

---

## Manipulation: arms, table-top scenes, VLA control stacks

The same four kinds of package describe manipulation; only their contents differ:

| | Navigation | Manipulation |
|---|---|---|
| Robot | wheeled / legged base, `/cmd_vel` | fixed-base arm, `/<ns>/joint_trajectory` |
| Scene | stage + occupancy map + named locations + obstacle boxes | stage + arm mount (`spawns`) + **tracked objects** |
| Task | visit named locations | put `items` into a `container` (+ optional rest pose) |
| Ground truth (plane 3) | robot pose, collisions, falls | every tracked object's position + the arm's joint angles, 10 Hz |
| Between episodes (plane 2) | teleport the robot | arm joints back to their initial positions; each object placed at its randomised pose |
| Control stack | Nav2 client, agent | trajectory player, scripted motion, VLA policy |

The reference set is the [LeIsaac](https://github.com/LightwheelAI/leisaac) **PickOrange** benchmark, ported from
Isaac Lab (Isaac Sim 5.1) to the robots-sim simulator (Isaac Sim 6.2):

| Package | What |
|---|---|
| `robots/so101` | SO-101 arm, LeIsaac's USD, drive gains, wrist + front cameras and LeRobot joint units |
| `scenes/leisaac_kitchen_orange` | Lightwheel's kitchen: 3 oranges and a plate (fetched, Apache-2.0) |
| `tasks/pick_orange` | LeIsaac's `task_done`: all oranges on the plate, then the arm at its rest pose |
| `controllers/smolvla` | `wsagi/SmolVLA-PickOrange`, a 450M SmolVLA fine-tuned on the 60 LeIsaac demonstrations |

### How an arm is simulated

- **The arm.** The USD is referenced at `/World/Robot`, its root link is bolted to the world at the scene's mount
  pose (`sim.articulation.fix_root_link`: a fixed joint defined under the root link, with the articulation root
  moved to the robot prim, as Isaac Lab does; a fixed joint defined elsewhere is ignored by the PhysX parser and
  the base floats), and every joint in `base.joints` gets a PD position drive with
  `base.drive` (SI units, written through the physics tensor API).
- **Commands.** `/<ns>/joint_trajectory` (`trajectory_msgs/JointTrajectory`, positions in radians). The adapter
  applies **one point per physics step**, then holds the last point; a new trajectory replaces the one playing.
  `time_from_start` is informational. Joint names may come in any order; unknown or missing joints, non-finite
  values or more than `base.trajectory_max_points` points are rejected. The e-stop clears the trajectory and
  holds.
- **State.** `/<ns>/joint_states` (radians) once per rendered frame, the cameras at `rate_hz`. No `/odom`, `/tf`
  or IMU.
- **Grasping.** With `base.gripper_effort_per_kg`, the gripper's effort limit follows the mass of the tracked
  object nearest to the jaw (LeIsaac's rule: a light orange isn't crushed or flung, a heavy plate can be held).
- **Timing.** Physics at `physics_dt` (1/60 s for the SO-101, LeIsaac's env step), cameras every `render_dt`
  (1/30 s). On a T4 with two VGA cameras and SmolVLA the simulator runs at a real-time factor of about 0.33
  with GPU PhysX (`sim.physics_device: cuda`, as Isaac Lab) and 0.55 on the CPU; everything is timed in
  simulated seconds, so that only stretches wall time.

### Adding an arm

```bash
python3 scripts/new_package.py robot-arm my_arm --display "My arm"
```

1. **The asset.** Put the USD in the package (`usd/my_arm.usd`, with everything it references) or, for a large
   third-party file, declare it in `assets.yaml` (see [external assets](#external-assets-assetsyaml)) and point
   `sim.usd` at `fetched/…`. It needs one articulation with revolute joints.
2. **Names.** Run the probe on a dev box to list the articulation, `dof_names` and links (the probe command of
   [Wheeled robot, step 2](#wheeled-robot-step-by-step), with `--robot /packages/robots/my_arm/<usd>`). Fill in
   `base.joints` (the order controllers use), `base.gripper_joint`, and `sim.base_link_prim` (the root link).
3. **Drives and reset pose.** `base.drive` (stiffness, damping, effort and velocity limits, SI units) and
   `base.init_joint_positions` (radians, one per joint). If a policy was trained in Isaac Lab, copy its
   `ImplicitActuatorCfg` values: they are already SI.
4. **Cameras.** `parent` is the link a camera rides on. `pose` is its position and orientation in that link;
   `convention: ros` means the quaternion rotates a camera that looks along +Z with +Y down, which is Isaac Lab's
   `OffsetCfg(convention="ros")`, so LeIsaac/Isaac Lab camera offsets can be copied verbatim. Intrinsics are
   `focal_length` and `horizontal_aperture` (USD millimetres; vertical aperture follows the aspect ratio).
5. **Optional:** `rest_pose_deg` + `rest_tolerance_deg` (for tasks with `require_rest_pose`),
   `gripper_effort_per_kg`, and `motor_units` (the real driver's joint units, used by policies trained on real
   LeRobot data: motor value = linear map of `joint_deg` onto `motor`), and a `dataset` section to export its
   runs as LeRobot v3 datasets (copy `packages/robots/so101/robot.yaml`; the validator checks that every stream
   it names is a contract topic). Arm runs meant for a dataset are started with `recordDataset`, which bags the
   cameras.
6. **Contract.** The scaffold matches one `front` camera; add two lines per extra camera. The validator lists
   any mismatch.
7. **Check it:** validate, then on a dev box run the scaffolded arm control stack
   (`new_package.py control-stack-arm my_arm_demo`) and render the cameras with
   `cam_probe.py` (below).

### Adding a table-top scene

```bash
python3 scripts/new_package.py scene-manipulation my_table --display "Table with two bins"
```

- **`scene.usda`** is a small wrapper with `defaultPrim = "World"`, Z up, metres. It references your
  environment under `/World/Scene` (a file in the package, or `fetched/…` from `assets.yaml`) and adds a light if
  the environment has none. A referenced file's own default prim becomes `/World/Scene`, so its
  `/Root/Cube` is `/World/Scene/Cube`.
- **`scene.yaml`**: `kind: manipulation`; `spawns` holds the arm mount `{x, y, z, yaw}` (world frame, the root
  link's pose); `objects` lists every rigid body to track: `name`, `prim` (absolute stage path of the body with
  `RigidBodyAPI`), `pose` (`xyz`, `quat_wxyz`: where the stage puts it), `mass` (kg) and `role` (`item`,
  `container` or `fixture`). Read poses and masses from the USD (e.g. with `usd-core`); the scene
  `leisaac_kitchen_orange` shows the result.
- The objects' poses are ground truth only: the simulator never publishes them to the control stack.
- Check the cameras' view on a dev box:

  ```bash
  docker run --rm --gpus all -e ACCEPT_EULA=Y -e NVIDIA_DRIVER_CAPABILITIES=all -v "$PWD/packages:/packages:ro" \
    -v /tmp/probe:/out --entrypoint /isaac-sim/python.sh robots-sim/sim:dev /opt/robots-sim/sim_app/cam_probe.py \
    --robot my_arm --scene my_table --out /out     # one PNG per robot camera (+ a world-anchored copy of each)
  ```

### Adding a manipulation task

```bash
python3 scripts/new_package.py task-manipulation sort_cubes --display "Put the cube in the bin"
```

- `instruction` is given **verbatim** (no placeholders): a VLA expects the phrasing of its training data.
- `success` with `goal: place` (default): `items` (object names) must all be within `container_xy_m` (x and y) and
  `container_z_m` (z) of the `container` at the same moment, and, with `require_rest_pose`, the arm within
  `rest_tolerance_deg` of `rest_pose_deg`. With `goal: lift`: every item at least `lift_m` above its start for
  `hold_s` seconds (`tasks/lift_cube`). `end_on_success` ends the episode as soon as that holds.
- `instances`: the arm `spawn`, the `objects` to randomise and `object_noise_m` (uniform in x and y), `settle_s`
  (the arm holds still after the reset) and optionally `arm_joint_positions`, the arm's start pose.
- **Demonstrations from another simulator:** before training on a dataset recorded elsewhere, run the `replay`
  control stack with `params: {"REPLAY_DATASET": "<dataset id>"}`: it plays the recorded actions with the objects
  where each recorded episode started (the dataset needs `meta/replay.json`; `infrastructure/scripts/make_replay.py`
  writes it for a dataset that stores its starts). The success rate is what those demonstrations can teach here.
- The verdict reports success, `itemsInContainer` at the end, `itemsPeak` (the most in place at once, a per-item
  partial score), which items were ever in place, and whether the arm ended at rest.

### Writing an arm policy

An arm policy is a strands-robots `Policy`: `act(obs, *, instruction)` returns the next action (joint positions in
radians, in the robot's joint order, as an array, or a dict by joint name) or `None` to hold. `hz` is the control rate.
The loop that calls it (`Robot.run` over `body.ContractBody` and `body.SimClock`, design §5.12) gives it
`obs.joints.positions` (radians), `obs.images` (camera name to RGB array) and `obs.t` (simulated seconds), checks the
robot's limits on every write and refuses to start a policy whose `requirements()` (cameras, state size) the robot
cannot meet. The quickest way to a new policy is a component folder (next section). The LeRobot and policy-server
stacks use `policies.ChunkPolicy`, which wraps a model with `infer(frames, task) -> (steps, joints)` in motor units.

A stack that needs something else than a `Policy` (a scripted controller that talks to ROS directly) is an ordinary
control stack module that uses `controllers/arm.py` (`ArmIO`): `joint_positions()`, `image(cam)` and
`image_stamp(cam)`, `send_trajectory(points, step_s)`, `wait_sim_until(t)`, `wait_images_after(t)` and
`units.to_motor()` / `to_rad()`. The rules for control stacks (static audit, entrypoint location, claims) are the
same as for mobile robots. An arm has no Nav2: the control container is ready as soon as the arm's joint states arrive.

### A policy from a folder (a component)

```
hold/
  component.yaml        name: hold_pose · kind: policy · entrypoint: hold.policy:make_policy · robots: [so101]
                        runtime: policy · params: {gain: 1.0}
  hold/__init__.py
  hold/policy.py        def make_policy(robot, params, instruction): return MyPolicy(...)
  requirements.txt      optional, every line pinned: tabulate==0.9.0
```

`make_policy` receives `robot` (`name`, `joints`, `cameras`, `doc`: the robot package), the run's `params` over the
defaults in `component.yaml`, and the instruction. Run it from the repository:

```bash
pip install ./contracts ./client strands-robots==0.6.0 mujoco==4.0.1
rs local run ./hold --episodes 5                  # seconds, on this machine (MuJoCo; needs strands-robots and mujoco)
rs push ./hold                                    # validates, uploads the bundle, prints its hash
rs run so101 --scene so101_table_lift --task lift_cube --component ./hold --episodes 5 --wait
rs suite ./hold=mine so101:lift_smolvla_scripted@smolvla=reference \
   --robot so101 --scene so101_table_lift --task lift_cube --episodes 30     # two policies, the same starts
rs suite "git+https://host/org/repo.git#path=policies/hold@main=theirs" ./hold=mine --robot so101 ...
```

A component runs in the control image's `policy` environment (strands-robots, NumPy, boto3, msgpack, websockets) plus
what `requirements.txt` pins. Every result records the repository, commit and path (`component.git` on the run).
Weights belong in a model package, not in the folder (files over 5 MB are refused).

**A control stack from a folder** is the same with `kind: controller`: the entrypoint is a `main() -> int` that uses
the packaged stacks' API (`robots_sim_control.controllers.base`: `Episode` for the instance and the claim, `Robot` for
Nav2, the pose, the camera, `drive`, `scan`; `controllers.arm.ArmIO` for an arm), runs in the control image's agent
environment, and is offered for every robot it lists. The run's parameters reach it as `COMPONENT_PARAMS` (JSON).
`examples/components/greedy_waypoints` is one: `rs run rover --scene warehouse_demo --task waypoint_nav --component
examples/components/greedy_waypoints`.

### A trainer from a folder (a recipe)

`kind: recipe` adds a trainer to a policy: `entrypoint: pkg.train:train` (`train(dataset, out, params)`: read the LeRobot
v3 dataset under `dataset`, write the model's files to `out`, return metrics) and `policy: pkg.policy:make_policy` (as
for a policy, with `params["model_dir"]` = the trained files). The job runs on the training image (PyTorch, LeRobot,
pyarrow, NumPy) on a single GPU.

```bash
rs train component --component examples/components/bc_state --dataset <dataset id> --model-name my_bc --wait
rs run so101 --scene so101_table_lift --task lift_cube --model my_bc --episodes 5 --wait
```

The model appears in the Models page and the run form under the component stack; its runs record the bundle and commit.

### An autoresearch project

```bash
rs new autoresearch my_lift && cd my_lift && git init && git add . && git commit -m start
$EDITOR experiment.yaml src/           # the candidate is the folder `src/` (the sample's layout); the baseline is a catalog stack and model
rs experiment run .                    # writes metrics.json; exit codes in design §5.13
```

The project follows the `auto-research.json` convention (`modifiable_files`, `read_only_files`, `evaluation_command:
rs experiment run .`, `metric_name`, `metric_direction`), so an autoresearch agent can point at the folder without
changes. `experiment.yaml` sets the scene, task, robot, metric, episodes, development seed and the budgets; `--sealed`
confirms on the platform's sealed seeds.

### A VLA control stack

`controllers/smolvla.py` holds the LeRobot model loader and `controllers/policy_runner.py` runs it. Per control step the
loop (design §5.12) gives `ChunkPolicy.act` the newest frames; when its queue of actions is empty the policy:

1. waits until a frame from every camera has arrived (it holds meanwhile);
2. builds the LeRobot observation: `observation.state` = joint angles in the robot's motor units, each camera as
   an RGB image (`model.cameras` maps robot cameras to model inputs), `task` = the instruction;
3. runs the LeRobot pre-processor, `predict_action_chunk` and the post-processor (normalisation, tokenisation);
4. converts the actions (motor units) to radians and returns one per control step.

While the model infers (about 0.75 s on a T4 next to Isaac Sim), the arm holds its last target. Each episode
writes `agent_trace.json` (per chunk: inference time, simulated time, steps), uploaded with the episode.

To add another VLA:
- **Python:** VLA stacks set `runtime: vla` and run in `/opt/vla` (PyTorch 2.7.1 CUDA 12.6 + LeRobot 0.6.1),
  separate from the agent venv. Add pinned packages to its line in `images/control/Dockerfile`.
- **Weights:** add `(repo, commit, local_dir)` to `images/control/fetch_models.py`. They are baked into the image
  at build time and the container runs offline from the Hugging Face Hub, so every run uses the same weights.
  Check the checkpoint's `config.json` against the LeRobot version: a newer config field (`use_peft`,
  `compile_model`) means it needs a newer LeRobot.
- **Embodiment:** set `robots: [<robot>]` in `controller.yaml` when the policy only works for one robot (its
  cameras, joint units, action space); otherwise every arm would be offered it.
- **GPU:** the control container shares the simulator's GPU (on the fleet: Docker's default runtime is nvidia and
  the container sets `NVIDIA_VISIBLE_DEVICES=all`; under compose both services reserve the GPU). SmolVLA needs
  about 1.1 GB next to Isaac Sim on a 16 GB T4. Without a GPU it falls back to the CPU and logs a warning.
- **Scene:** a fine-tuned VLA only works in the scene it was trained on. Port that benchmark scene (as
  `leisaac_kitchen_orange` was) rather than expecting it to generalise.

---

## A robot whose policy is a deploy bundle (the Sprout)

A legged robot whose vendor trains its walking policy with its own tools, and ships it as a **bundle** (a graph, its settings and
a contract that says which observations the robot computes), fits next to the Isaac Lab legged robots without a policy spec of
Isaac Sim's. The Sprout (design §5.15) is the example; the pieces:

1. **The robot package** (`packages/robots/sprout`): `sim.policy.runner: fauna_bundle` (instead of `spec: go2`),
   `sim.policy.fauna.robot_generation` (what the bundles' `settings.json` names), `sim.policy.models.policy_types: [fauna_bundle]`,
   and a `physics_dt` that the bundle's control step (0.02 s) is a whole number of. Until the simulator has an adapter for the
   bundle, set `sim.policy.adapter_available: false`: the API refuses runs on the robot with a clear reason and the catalogue
   still lists it with its models. The model files are `assets.yaml` entries pinned by commit and SHA-256
   (`scripts/pin_fauna_assets.py` writes them from a checkout).
2. **Models** are packages with `policy_type: fauna_bundle` and `weights: .` (the bundle's files beside `model.yaml`). The
   validator loads them with the bundle runtime (`fauna_runtime.load_bundle`), which refuses a bundle the robot would refuse
   (schema, 50 Hz, joint lists, inputs the robot does not compute, missing outputs, wrong hashes) and one a candidate could abuse
   (operators outside the standard ONNX domains, weights stored outside the bundle folder). Models trained here are registered by
   the training job, not published by hand.
3. **Training** is an RL recipe with `trainer: <name>` (contracts `fauna_recipes.py`): the job in `images/rl/trainer` runs the
   vendor's trainer from a checkout pinned in the image, exports the bundle, checks it, and scores it. The recipe's `overrides` are
   an allowlist with a type and range per path; anything the candidate may change in the search is listed there and nothing else.
4. **The evaluation** (`fauna_evaluate.py`) runs the **exported graph** through the bundle runtime in the vendor's own
   environment, on episodes drawn from a seed, so every policy meets the same commands and pushes. A new robot of this kind needs
   its own harness (what is commanded, what counts as tracking, what counts as a fall) written once and fixed in the image.
5. **Experiments** with `engine: fauna` (`client/.../experiment_train.py`) score a candidate by its training job's evaluation
   against a baseline model's, under `limits` (iterations, environments, wall-clock minutes) and `constraints` on the evaluation.
6. **Plugins** (`kind: recipe`, `engine: fauna_lab` components) let a candidate add an algorithm, a critic, or changes to the
   environment to the vendor's trainer without a fork (`fauna_plugin.py`); the bundle checks and the separate evaluation process
   keep the result honest. A plugin has `register: pkg.mod:fn` (algorithms, critics, hooks, environment patches, a replacement
   rollout engine), or `train: pkg.mod:fn` (a pipeline around the vendor's launcher: stages, seed populations, distillation), or
   both. The algorithm examples in `examples/components/` take a `base` parameter (the vendor has an HIM and a FIM PPO).
7. **Continuing and interrupting.** A training takes `resumeFrom` (a finished job: `iterations` is the total), `initFrom` (a catalogue
   model, or the vendor's example policy: `iterations` is the extra count), `trainWallMin` (cut at a wall-clock limit and export the
   newest checkpoint) and `spot` (checkpoints go to S3 every five minutes and a restarted job resumes from its own).

What is not there yet: a simulator adapter that runs the bundle at 50 Hz with the actuator model the vendor trains with, so runs
and suites on the robot are not available.

## External assets (assets.yaml)

Large third-party files (robot USDs, scene archives) are not committed. A package lists them in `assets.yaml`:

```yaml
assets:
  - name: kitchen_with_orange
    url: https://github.com/LightwheelAI/leisaac/releases/download/v0.1.0/kitchen_with_orange.zip
    sha256: d314c54b63a17e91402bfaddf26e21ff614adf2430fa092b78897f15b8adea34   # shasum -a 256 <file>
    dest: fetched/            # inside the package; fetched/ is git-ignored
    unzip: true               # extract a .zip into dest (otherwise the file is saved there)
    licence: "Apache-2.0 (LeIsaac, LightwheelAI)"
```

- `python3 scripts/fetch_assets.py` downloads and verifies them for development (cache:
  `~/.cache/robots-sim/assets`); it is idempotent.
- `publish_packages.py` fetches them before validating and uploads them with the package, so runs get them
  through the normal package sync. `devbox_up.sh` fetches them on the dev box.
- A wrong hash stops the download. The validator reports a path under `fetched/` that isn't fetched yet as a
  WARN (not an ERROR), so a fresh clone validates.

**Library assets: a USD from the Isaac Sim asset library, with everything it uses.** For a robot (or scene)
whose USD lives in the Isaac Sim asset library, a `library` entry copies it into the package together with its
whole dependency tree, so the package has all of its USD in our S3:

```yaml
assets:
  - name: nova_carter
    library: Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd     # path in the library (library_root: default 6.2)
    manifest_sha256: aa2a76bc1274f16d1a986609f2e99b724702dbba5c4bf897a6d7747bd6501427
    dest: fetched/isaac/                                        # files keep their library path below dest
```

- The fetch follows sublayers, references, payloads and every asset-valued attribute (textures, MDL modules),
  keeps library-relative paths (so references still resolve), and writes `<root>.manifest.json` with every file
  and its SHA-256. `manifest_sha256` pins that list: a changed, added or missing file fails the fetch. Leave it
  out the first time; the fetch prints the value to pin. Kit's built-in MDL modules (`OmniPBR.mdl`) are not
  library files and are skipped (Isaac Sim provides them). It needs `usd-core` to read the layers.
- The bundled `rover` (Nova Carter: 820 files, 468 MB with sensors and textures) and `quadruped` (Spot, as
  Isaac Sim's policy spec loads it: 8 files, 5 MB) use it. The simulator still loads them from the asset
  library at run time; the copy makes the package self-contained and gives the web app its 3D preview.
- Copies are cached in `~/.cache/robots-sim/assets/library/`. Publishing uploads only new or changed files, and
  a run's init container downloads only the run's own robot, scene, task and control stack.

---

## Test on a GPU dev box

The same three images run under docker compose on one GPU instance: the fastest way to see a new robot drive or
a new stack behave. The host needs the pinned NVIDIA driver; any instance from the fleet AMI has it, as does one
prepared with `infrastructure/ami/install_nvidia_driver.sh`. Its instance role needs read access to the data
bucket's `dev/` prefix.

Your working tree goes to the box through S3, and commands run over SSM (no SSH, no open ports).
`push_code.sh` packs `contracts/`, `images/`, `packages/` and `infrastructure/compose/`, uploads them to
`s3://<DataBucket>/dev/code.tgz`, and runs a script on the box:

```bash
cat > /tmp/try_my_amr.sh <<'EOF'
export CODE_S3=s3://<DataBucketName>/dev/code.tgz
export ROBOT=my_amr SCENE=small_hall TASK=patrol CONTROLLER=my_stack EPISODES=2 SEED=3
aws s3 cp $CODE_S3 /tmp/c.tgz --only-show-errors && rm -rf /tmp/cx && mkdir -p /tmp/cx && tar xzf /tmp/c.tgz -C /tmp/cx
bash /tmp/cx/infrastructure/compose/devbox_up.sh all     # unpacks to /opt/robots-sim-src, builds the 3 images, starts
EOF
infrastructure/scripts/push_code.sh <instance-id> <DataBucketName> /tmp/try_my_amr.sh 1500
```

Then read the logs on the box (with `infrastructure/scripts/ssm_run.sh <instance-id> - <<<'…'`):

```bash
tail -n 30 /var/log/robots-sim/runner.log            # readiness, episodes, verdicts
grep '\[sim' /var/log/robots-sim/sim.log | tail      # real-time factor, lidar, camera, odometry vs ground truth
grep -E '\[control|\[controller' /var/log/robots-sim/control.log | tail
ls /tmp/robots-sim/artifacts/ep-001/                 # camera.mp4, bag/, controller.log, claim.json
cd /opt/robots-sim-src && docker compose -p robots-sim -f infrastructure/compose/docker-compose.yml down   # stop
```

The probe (for joint and link names) runs on the same box once the images are built: the `docker run …
probe.py` command in [Wheeled robot, step 2](#wheeled-robot-step-by-step), from `/opt/robots-sim-src`.

**What "working" looks like:**
- The runner prints `simulator ready` (with `scan_finite` well above 0.1 and `images` > 0) and then
  `control stack ready`.
- Every episode ends with a verdict.
- The sim log's `odom=(…)` drifts slowly away from `gt=(…)` rather than jumping.

The two dev-box checks that prove these templates are:
- the scaffolded scene, task and control stack with the rover;
- a wheeled robot whose USD is a file inside its package.

Both passed every episode without changes beyond the scaffold.

---

## Publish and run

```bash
python3 infrastructure/scripts/publish_packages.py --bucket <DataBucketName>     # validates, then uploads
```

- **The web app:** the item shows up at once on the Scenes or Robots page (a table, one row per package) and in
  New simulation. Its detail page (`#/scenes/<name>`, `#/robots/<name>`) shows everything in the package, with a
  **3D preview** of its USD in the browser: publishing converts the package's own stage to a GLB
  (`contracts/robots_sim_contracts/usd_preview.py`: geometry and flat colours, simplified to ≤200k triangles;
  needs `usd-core`, installed by `infrastructure/cdk/requirements.txt`). Only files in the package are used: a
  robot whose USD comes from the Isaac Sim asset library needs it copied into the package as a
  [library asset](#external-assets-assetsyaml) (the bundled rover and quadruped are); without one its page says
  there is no preview. Runs started from now on fetch the new packages.
- **The API:** `POST /v1/runs` with the new names.
- **Combinations:** the API rejects ones that can't work (a control stack the robot isn't offered, a task the
  robot's profile can't do, a chat task without an LLM stack) with a 400 and the reason.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Validator: `robot_io.provides lists [...], which the simulator does not serve` | contract.yaml names don't follow robot.yaml (namespace, camera names, lidar topic) | Use the names the validator prints; see [contract.yaml](#contractyaml) |
| Run fails: `contract audit failed: missing topics` | Same as above (the package wasn't validated) | Run the validator, fix, publish |
| `simulator did not become ready`, `scan_finite` = 0 | Lidar mounted inside the robot's body, or no colliders in the scene | Raise or move `sensors.lidar.mount`; check the stage has colliders |
| Robot sinks, flies or jitters at spawn | `spawn_z` wrong, or the floor is a scaled cube | Set `spawn_z` to the resting height; use a collision plane as the floor |
| Robot drifts sideways or yaws while driving straight | Wrong wheel joints, `track_width` or `wheel_radius`; uneven floor collider | Check with the probe; drive `/cmd_vel` with a constant speed and compare odom against `gt=` in the sim log |
| Robot never moves | Wheel joint names don't match the USD; base link wrong | Probe the USD; set `left_joints`, `right_joints`, `base_link_prim` |
| AMCL jumps or is lost | Map not in the world frame or doesn't match the stage; symmetric layout | Regenerate from the layout (option A); break the symmetry |
| Waypoints never reached | Location too close to an obstacle for this footprint | Validator WARN "footprint touches an obstacle"; move the location |
| Collisions not scored (or scored where there's no contact) | `scene.yaml: obstacles` doesn't match the stage | Option A, or list every obstacle box |
| Legged robot falls at start | `physics_dt` / `spawn_z` not the policy's values | Use the spec's training dt and standing height |
| Stack refused: `entrypoint ... must be a module in .../controllers/` | Entrypoint outside the audited package, or the control image not rebuilt | Put the module there; `IMAGES=control build_images.sh` |
| Static audit fails on a comment | The audit scans the whole file | Reword the comment (no simulator API names) |
| Camera image is noise | The sim container lacks the NVIDIA `ngx` capability | `NVIDIA_DRIVER_CAPABILITIES=all` (already set in the image, task and compose) |

---

## Reference

### Profiles

| Profile | Means |
|---|---|
| `core` | `/clock`, joint states, e-stop (mobile robots also `/odom`, `/tf` odom→base_link). Every robot has it |
| `base_wheeled` / `base_legged` | Drives through `/cmd_vel`. Exactly one base profile per robot |
| `manipulator` | A fixed-base arm commanded through `/<ns>/joint_trajectory` |
| `sensors` | The robot has the lidar / camera / IMU its tasks and stacks rely on |

### robot.yaml

| Field | Required | Meaning |
|---|---|---|
| `name` | yes | = folder name |
| `display_name`, `description`, `asset_note` | | Shown in the web app (`asset_note`: source and licence of the asset) |
| `namespace` | yes | ROS namespace for `/<ns>/imu`, `/<ns>/joint_states`, `/<ns>/camera/<cam>/…`, `/<ns>/estop` |
| `profiles` | yes | `core` + `base_wheeled`/`base_legged` (+ `sensors`) |
| `sim.usd` | wheeled | Package file, Isaac asset path (`Isaac/…`) or URL. Package file first, then asset library |
| `sim.policy.{runner,spec,engine}` | legged | `isaacsim.robot.policy.examples`, `spot`/`anymal`/`go2`, `physx` |
| `sim.base_link_prim` | yes | The chassis/trunk link, relative to the robot prim; it becomes `base_link` |
| `sim.spawn_z` | yes | Robot origin height at spawn (m) |
| `sim.physics_dt`, `sim.render_dt` | yes | Physics step; control/render frame (a whole multiple) |
| `base.type` | yes | `wheeled`, `legged` or `arm` |
| `base.max_linear`, `base.max_angular`, `base.max_lateral` | yes (`max_lateral` optional) | `/cmd_vel` clipping (m/s, rad/s) |
| `base.cmd_timeout_s` | yes | Stale command → stop (simulated s) |
| `base.kinematics`, `wheel_radius`, `track_width`, `slip_factor`, `left_joints`, `right_joints`, `wheel_damping` | wheeled | See above |
| `base.stand_settle_s` | legged | Seconds standing still after spawn or reset before ready |
| `sensors.lidar.{name,frame,topic,rate_hz,beams,range_min,range_max,mount}` | if a lidar | 2D lidar |
| `sensors.cameras[].{name,frame,rate_hz,width,height,hfov_deg,jpeg_quality,mount}` | per camera | RGB camera; the first is the "main" one |
| `sensors.imu.{frame,rate_hz,mount}` | | IMU |
| `odometry.{rate_hz,linear_noise,angular_noise}` | yes | Drift model (relative 1-sigma of a per-episode scale error) |
| `footprint.polygon`, `footprint.radius` | yes | Outline in `base_link` (m) and circumscribed radius |
| `safety.max_tilt_rad`, `safety.fall_height` | yes | Incident thresholds (`fall_height: null` to disable) |
| **Arms** (`base.type: arm`) | | `odometry`, `footprint`, `spawn_z`, `max_linear`… are not used |
| `sim.usd` | arm | As for wheeled robots (`fetched/…` for assets.yaml files) |
| `sim.articulation.{fix_root_link, self_collisions, solver_position_iterations, solver_velocity_iterations}` | | Articulation settings (defaults: true, true, 4, 4) |
| `sim.physx.{bounce_threshold_velocity, friction_correlation_distance, enable_stabilization}` | | Scene-wide PhysX settings the robot's tasks were tuned with |
| `sim.physics_device` | | `cpu` (default: fastest for one robot) or `cuda` (GPU PhysX, the solver Isaac Lab trains with; slower on a T4) |
| `base.joints`, `base.gripper_joint` | arm | Commanded joints, in controller order; the gripper among them |
| `base.drive.{stiffness, damping, max_effort, max_velocity}` | arm | PD position drives (N m/rad, N m s/rad, N m, rad/s) |
| `base.init_joint_positions` | arm | Radians, one per joint; applied at every reset |
| `base.gripper_effort_per_kg`, `base.effort_link` | | Gripper effort = nearest object's mass × this (link: `jaw`) |
| `base.rest_pose_deg`, `base.rest_tolerance_deg` | | Rest pose for tasks with `require_rest_pose` |
| `base.motor_units.<joint>.{joint_deg, motor}` | | Real driver units (LeRobot calibration) for policies |
| `base.trajectory_max_points` | | Longest accepted trajectory (default 400) |
| `sensors.cameras[].{parent, pose{xyz, quat_wxyz, convention}, focal_length, horizontal_aperture, clipping}` | per camera | Camera on any link with pinhole intrinsics (instead of `mount` + `hfov_deg`) |
| **LeRobot export** (`dataset`, optional) | | Without it the robot's runs can't be exported as datasets ([design §5.8](design.md#58-lerobot-v3-datasets)) |
| `dataset.robot_type` | | LeRobot's `robot_type` (default: the robot name) |
| `dataset.fps` | | Dataset frame rate, 1–120 (default 30); the bag is resampled onto it |
| `dataset.state.{source, topic, units}` | if `dataset` | `joint_state` (arm: `<joint>.pos`, `units: motor` or `rad`) or `odometry` (x, y, yaw, vx, wz) |
| `dataset.action.{source, topic, units}` | if `dataset` | `joint_trajectory` (the target being played) with `joint_state`, or `twist` (vx, vy, wz; zero once stale) with `odometry` |
| `dataset.cameras` | | `sensors.cameras` names → `observation.images.<name>` (default: all) |

### contract.yaml

| Section | Must contain |
|---|---|
| `robot_io.provides` | Exactly what the simulator serves: `/clock`, `/odom`, `/tf`, `/<ns>/joint_states`, `/<ns>/imu`, the lidar topic (if any), and `/<ns>/camera/<name>/image_raw/compressed` + `/camera_info` per camera |
| `robot_io.consumes` | `/cmd_vel` (arms: `/<ns>/joint_trajectory`; arms provide no `/odom`, `/tf`, `/<ns>/imu`) |
| `robot_io.services` | `/<ns>/estop`, `/<ns>/estop_reset` |
| `controller.allow_topics`, `allow_actions` | What stacks may use (the robot's sensor topics, `/cmd_vel`, `/amcl_pose`, `/map`, Nav2 actions) |
| `controller.deny_patterns` | The reference list, unchanged: ground truth and simulator control must never be visible |

### nav2_overrides.yaml

Deep-merged over `images/control/config/nav2_base.yaml`. The base runs AMCL, NavFn,
`RegulatedPurePursuitController` as `FollowPath`, and the costmaps with obstacle and inflation layers. Override
the costmap `footprint` (your polygon, as a string), `inflation_radius`, the `FollowPath` speeds and lookahead,
and `behavior_server.max_rotational_vel`. Leave the map, initial pose, frames and `use_sim_time` alone; they're
filled in at bring-up.

### scene.yaml

| Field | Meaning |
|---|---|
| `name`, `display_name`, `description` | `name` = folder name |
| `stage` | Stage file in the package |
| `map` | Map YAML in the package (its `image` is the PGM) |
| `map_frame_equals_world` | Must be `true` |
| `spawns` | `{name: {x, y, yaw}}`: where robots may start (world frame, m, rad) |
| `locations` | `{name: {x, y, yaw}}`: named places tasks pick waypoints from (include the spawns) |
| `obstacles` | `[{name, center: [x, y], size: [sx, sy], height}]`: axis-aligned footprints for collision scoring |
| `bounds` | Optional `{x: [x0, x1], y: [y0, y1]}` |
| `director_camera` | Optional overhead view recorded per episode (artifact `director`), simulator side only: `mode: follow` (`offset` [dx, dy, dz] from the robot's base) or `fixed` (`xyz`, `look_at`); `width`, `height` (even, ≤ 1920×1080), `focal_length` (mm) |

#### scene.yaml (manipulation)

| Field | Meaning |
|---|---|
| `kind` | `manipulation` |
| `stage` | Stage file in the package (it may reference `fetched/…`) |
| `spawns` | `{name: {x, y, z, yaw}}`: arm mounts (the root link's world pose) |
| `objects` | `[{name, prim, role, mass, pose: {xyz, quat_wxyz}}]`: tracked rigid bodies (role: item, container, fixture) |
| `director_camera` | Optional, as for navigation scenes (usually `mode: fixed`) |

### task.yaml

| Field | Meaning |
|---|---|
| `name`, `display_name`, `description` | |
| `compatible_profiles` | Robots with any of these profiles can run it |
| `instruction` | Text for the control stack; `{waypoints}` is replaced |
| `timeout_s` | Simulated seconds per episode |
| `interactive`, `requires_llm`, `idle_timeout_s` | Chat sessions |
| `success.{waypoint_tolerance_m, ordered, heading_tolerance_rad, max_collisions, allow_fall}` | Ground-truth success criteria |
| `instances.{spawn, candidates, waypoints_per_instance, return_to, start_noise_m, start_noise_rad}` | Episode generation |

#### task.yaml (manipulation)

| Field | Meaning |
|---|---|
| `kind` | `manipulation` |
| `compatible_profiles` | `[manipulator]` |
| `instruction` | Given verbatim |
| `success.goal` | `place` (default: `items` into a `container`) or `lift` (`items` above `lift_m` for `hold_s` seconds) |
| `success.{items, container, container_xy_m, container_z_m, require_rest_pose, end_on_success}` | Ground-truth success (place) |
| `success.{items, lift_m, hold_s, end_on_success}` | Ground-truth success (lift) |
| `instances.{spawn, objects, object_noise_m, settle_s}` | Episode generation (object poses = scene pose + uniform x/y noise) |
| `instances.arm_joint_positions` | Optional `{joint: rad}`: the arm's pose at every reset, on top of the robot's `init_joint_positions`; an Isaac Lab task of the same scene reads it too, so a policy starts where it was trained |

### controller.yaml

| Field | Meaning |
|---|---|
| `name`, `display_name`, `description` | |
| `entrypoint` | `robots_sim_control.controllers.<module>`, run with `python -m` per episode |
| `compatible_profiles` | Robots whose profiles overlap these are offered this stack |
| `robots` | Optional: only these robots (a policy trained for one embodiment) |
| `runtime` | `default` (`/opt/venv`) or `vla` (`/opt/vla`: PyTorch + LeRobot, GPU) |
| `models.policy_types`, `models.default` | Stacks that run trained policies: the LeRobot `config.type` values they load, and the model package a run uses when it names none |
| `requires` | `[nav2]`, `[nav2, bedrock]`; `gpu` makes the default host family `gpu` |
| `host` | Where its control task runs (design §3.8): `family` `cpu` (Fargate, 4 vCPU / 8 GiB, no PyTorch), `gpu` (g4dn.xlarge, T4) or `arm64` (Fargate Graviton, CPU only), `memory_mib`, `gpu_memory_gb`; default `gpu` for `runtime: vla` or `requires: [gpu]`, else `cpu`. The validator checks it fits; a run may ask for another family with the parameter `CONTROL_HOST` |
| `uses_llm`, `model_id_default`, `max_tool_calls` | LLM stacks: can run chat tasks; default model; tool budget |

### model.yaml

`python3 scripts/add_hf_model.py <hf repo> [--branch b | --revision sha] --name <pkg> --robot <robot> [--task t]`
writes the package (and its `assets.yaml`: every file the policy loads, pinned by commit and SHA-256) from the
checkpoint's `config.json`; fill in `description` and `reported` from the model card. Files over 10 MB (the
weights) are marked `local: false`: `scripts/fetch_assets.py` never downloads them, and `publish_packages.py` has
the in-account CodeBuild project `robots-sim-mirror` copy them into the data bucket, so no checkpoint needs to fit
on your laptop.

| Field | Meaning |
|---|---|
| `name`, `display_name`, `description` | |
| `policy_type` | LeRobot `config.type` (`smolvla`); a stack lists the types it runs |
| `robots`, `tasks` | What it was trained for (a run's robot must be listed) |
| `source.{hub, branch, revision, url}`, `licence` | Where the checkpoint comes from (the revision is a commit) |
| `weights` | Folder of the checkpoint in the package (default `fetched`, filled from `assets.yaml`) |
| `interface.cameras` | Robot camera → model image input (`front: observation.images.front`) |
| `interface.state`, `interface.action` | `dim` (= the robot's joints) and `units` (`motor` needs `base.motor_units`) |
| `interface.prompt` | `task` (the task's instruction) or the fixed prompt the model was trained with |
| `inference.{action_steps, step_s}` | Actions sent per inference, seconds per action |
| `training.*`, `reported.*` | Shown on the Models page (base model, datasets, steps; the author's result and setting) |

### What the validator checks

`scripts/validate_packages.py` (library: `contracts/robots_sim_contracts/validate.py`) runs offline, in
`publish_packages.py` and in the tests.

- **ERRORs** stop publishing:
  - schema, names, profiles;
  - contract ↔ robot.yaml topics;
  - `render_dt` a whole multiple of `physics_dt`;
  - the local USD exists;
  - the legged policy spec exists;
  - stage `defaultPrim`, up axis and units (`.usda`);
  - the map is readable;
  - spawns and locations free and outside obstacles;
  - the controller entrypoint location, the module exists, has `main()`, and passes the static audit.
- **WARNs** don't stop publishing:
  - untested policy specs;
  - topics outside the allow list;
  - missing Nav2 footprint;
  - empty obstacle lists;
  - locations a robot's footprint can't reach;
  - robots with no compatible stack.
- **Matrices:** robot → offered control stacks; scene × task (can the task generate episodes there).
