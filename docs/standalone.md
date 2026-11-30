# Running a control stack standalone

The control image runs anywhere Docker does: next to a simulation run (what the platform does, design §3.8), on a
laptop or an edge device (amd64 or arm64), against a real robot. It needs the robot's **contract topics** and
nothing else. This guide covers three set-ups:

| | The robot side | The control side |
|---|---|---|
| **A. Remote robot** | `robots-sim/bridge` next to the robot's ROS 2 driver | `robots-sim/control-cpu` anywhere that reaches the robot on one TCP port |
| **B. On the robot's LAN** | the robot's driver as it is | the control image on the LAN, joining the robot's DDS graph directly (no bridge) |
| **C. Try it without a robot** | `robots_sim_control.kinematic_robot` + `robots-sim/bridge` | `robots-sim/control-cpu` |

In every set-up you drive episodes with `robots_sim_control.episodes` (below). There is no simulator, so there
is no reset, no ground truth and no scoring: an episode ends when the control stack claims it is done (or fails,
or times out), and its recordings (MP4, MCAP, controller log) are what you have.

## Images

| Image | Tags | What it is |
|---|---|---|
| `robots-sim/control-cpu` | `latest` (amd64), `latest-arm64` | Nav2, `robot_state_publisher`, the agent stack (Strands on Bedrock), recorders, the control-side bridge, the episode driver, the kinematic stand-in robot. No PyTorch: no VLA stacks. |
| `robots-sim/control` | `latest` (amd64) | the above plus the VLA environment (PyTorch, LeRobot, SmolVLM2) for NVIDIA GPUs |
| `robots-sim/bridge` | `latest` (amd64), `latest-arm64` | the robot side of the bridge: `zenoh-bridge-ros2dds` 1.10.2 and the launcher that writes its allow-list from the robot package's `contract.yaml`. No ROS install needed. |

They are in this account's ECR (`<account>.dkr.ecr.eu-west-2.amazonaws.com/robots-sim/...`):
`aws ecr get-login-password | docker login --username AWS --password-stdin <registry>`, then `docker pull`.
`infrastructure/scripts/build_images.sh` builds them (`<name>@arm64` for the arm64 build, natively on Graviton).

A GPU VLA stack on a Jetson needs a JetPack (L4T) base image with NVIDIA's PyTorch build; that image is not built
(the arm64 image is CPU-only: Nav2 and agent stacks).

## What the robot must provide

The robot package's `contract.yaml: robot_io` is the interface. For the rover, for example: `/odom`, `/tf`
(`odom → base_link`), `/scan`, `/rover/imu`, `/rover/joint_states`, `/rover/camera/front/image_raw/compressed` (+
`camera_info`), and it consumes `/cmd_vel` and serves `/rover/estop`, `/rover/estop_reset`. A robot of your own
needs its own robot package (`docs/extending.md`): sensors, mounts, base limits, Nav2 overrides, and a map of the
place it drives in (a scene package).

- **Clock.** In simulation every stamp is simulated time (`/clock`). A real robot stamps with its own clock and
  publishes no `/clock`: run the control stack with `USE_SIM_TIME=0`. Keep the robot's and the control host's
  clocks synchronised (NTP/chrony): TF and AMCL compare stamps across them.
- **DDS.** The bridge uses CycloneDDS; it interoperates with a driver on Fast DDS or CycloneDDS over UDP (the
  driver must not be restricted to shared memory). Use the robot's `ROS_DOMAIN_ID`.

## A. Remote robot (bridge on the robot)

On the robot's computer (or a host next to it), with its robot package in `./packages/robots/<robot>`:

```bash
docker run -d --name robots-sim-bridge --init --network host \
  -v "$PWD/packages:/packages:ro" -e PACKAGES_DIR=/packages \
  -e ROBOT=rover -e ROS_DOMAIN_ID=0 -e DDS_PROFILE=lan -e BRIDGE_PASSWORD="$BRIDGE_PASSWORD" \
  <registry>/robots-sim/bridge:latest-arm64
```

It listens on TCP 7447 (`BRIDGE_LISTEN=tcp/0.0.0.0:7447`) and routes exactly the contract: the robot's `provides`
out, its `consumes` in, its services; anything else on the robot's graph (and anything else the control side
publishes) stays where it is. Only a peer with `BRIDGE_USER` (default `robots-sim`) and `BRIDGE_PASSWORD` gets in.
`--network host` with `DDS_PROFILE=lan` (CycloneDDS defaults, discovery range `SUBNET`) finds a driver on this
host or elsewhere on the robot's LAN, as a stock ROS 2 driver announces itself on the network interface. Only when
the driver is pinned to loopback (`ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`, or a CycloneDDS profile on `lo`, as in
the simulation task and set-up C) leave the default `DDS_PROFILE=loopback`.

On the control host:

```bash
docker run -d --name robots-sim-control --init -p 8082:8082 \
  -v "$PWD/packages:/packages:ro" -e PACKAGES_DIR=/packages -e FETCH_PACKAGES=0 \
  -e ROBOT=rover -e SCENE=my_site -e CONTROLLER=nav2_waypoints \
  -e USE_SIM_TIME=0 -e ROS_DOMAIN_ID=1 \
  -e BRIDGE_CONNECT=tcp/<robot address>:7447 -e BRIDGE_PASSWORD="$BRIDGE_PASSWORD" \
  -e CONTROL_BIND=0.0.0.0 -e CONTROL_TOKEN="$CONTROL_TOKEN" \
  <registry>/robots-sim/control-cpu:latest
```

The control side retries the robot until it answers and reconnects after an interruption. Over a network you do
not trust, put the Zenoh link inside a tunnel: `ssh -N -L 7447:127.0.0.1:7447 robot` and
`BRIDGE_CONNECT=tcp/127.0.0.1:7447` (Zenoh is plain TCP; DDS itself could not go through SSH).

Useful settings of the control image:

| Variable | Meaning |
|---|---|
| `ROBOT`, `SCENE`, `CONTROLLER`, `MODEL` | the packages (mounted at `PACKAGES_DIR` with `FETCH_PACKAGES=0`, or fetched from `DATA_BUCKET` with AWS credentials) |
| `BRIDGE_CONNECT`, `BRIDGE_USER`, `BRIDGE_PASSWORD` | the robot side; without `BRIDGE_CONNECT` the stack joins the DDS graph it is on directly |
| `ROS_DOMAIN_ID` | the stack's own DDS domain (any value: the bridge joins it to the robot's) |
| `USE_SIM_TIME` | `1` (default: simulator `/clock`) or `0` (real robot) |
| `DDS_PROFILE` | `loopback` (default) or `lan` |
| `CONTROL_BIND`, `CONTROL_PORT`, `CONTROL_TOKEN` | the control API; any bind but loopback requires a token |
| `DATA_BUCKET`, `RUN_ID` | upload recordings to `s3://<bucket>/runs/<RUN_ID>/<episode>/` (else they stay in `/var/lib/robots-sim/artifacts`) |
| `AGENT_MODEL_ID` | an agent stack's Bedrock model (needs AWS credentials) |

## B. On the robot's LAN, no bridge

When the control host is on the robot's network, it can join the robot's DDS graph itself: leave
`BRIDGE_CONNECT` unset and use the robot's domain:

```bash
docker run -d --name robots-sim-control --init --network host \
  -v "$PWD/packages:/packages:ro" -e PACKAGES_DIR=/packages -e FETCH_PACKAGES=0 \
  -e ROBOT=rover -e SCENE=my_site -e CONTROLLER=nav2_waypoints -e USE_SIM_TIME=0 \
  -e DDS_PROFILE=lan -e ROS_DOMAIN_ID=<robot's domain> -e CONTROL_TOKEN="$CONTROL_TOKEN" -e CONTROL_BIND=0.0.0.0 \
  <registry>/robots-sim/control-cpu:latest-arm64
```

There is then no allow-list between them: the control stack sees the robot's whole graph. The contract audit
(`GET /audit`, run by the episode driver) still refuses to start if ground-truth or simulator-control names are
visible.

## C. Without a robot: the kinematic stand-in

`robots_sim_control.kinematic_robot` publishes what a mobile robot's driver would, on the scene's occupancy map:
unicycle kinematics from `/cmd_vel` (limits from the robot package), exact odometry, a lidar ray-cast on the map,
an IMU, joint states, a grey camera frame, the e-stop services; stamps in wall time, like a real robot. It is a
test double, not a simulator.

```bash
docker network create robots-sim
# "the robot": the stand-in driver and the bridge in one network namespace (the robot's computer)
docker run -d --name robot --network robots-sim -v "$PWD/packages:/packages:ro" -e PACKAGES_DIR=/packages \
  <registry>/robots-sim/control-cpu:latest-arm64 \
  python3 -m robots_sim_control.kinematic_robot --robot rover --scene warehouse_demo --task waypoint_nav --seed 7
docker run -d --name robot-bridge --init --network container:robot -v "$PWD/packages:/packages:ro" \
  -e PACKAGES_DIR=/packages -e ROBOT=rover -e BRIDGE_PASSWORD=dev-password <registry>/robots-sim/bridge:latest-arm64
# the control stack
docker run -d --name control --init --network robots-sim -v "$PWD/packages:/packages:ro" \
  -e PACKAGES_DIR=/packages -e FETCH_PACKAGES=0 -e ROBOT=rover -e SCENE=warehouse_demo -e CONTROLLER=nav2_waypoints \
  -e ROS_DOMAIN_ID=1 -e USE_SIM_TIME=0 -e BRIDGE_CONNECT=tcp/robot:7447 -e BRIDGE_PASSWORD=dev-password \
  -e CONTROL_TOKEN=dev-token -e CONTROL_BIND=0.0.0.0 <registry>/robots-sim/control-cpu:latest-arm64
docker exec -e CONTROL_TOKEN=dev-token control python3 -m robots_sim_control.episodes \
  --packages /packages --task waypoint_nav --scene warehouse_demo --seed 7 --count 2
```

`infrastructure/scripts/standalone_check.sh` runs exactly this on an arm64 CodeBuild host (Graviton, Docker) and
checks the stand-in robot's true path against every waypoint.

### The MuJoCo practice world

`--world mujoco` (with `/opt/venv/bin/python`, where MuJoCo is installed) moves the robot with MuJoCo instead of the
unicycle: every obstacle of the scene package (walls included) is a static box, the robot is one rigid body with its
package's footprint on x/y slide joints and a yaw hinge, `/cmd_vel` drives velocity actuators with force limits (a
30 kg base accelerating at 2 m/s² and 4 rad/s²), a wall stops the robot by contact, and the
lidar is a ray cast on the same boxes. Legged robots move as the same planar base. `--events FILE` writes the ground
truth in the fleet observer's format (pose at 10 Hz with the footprint's clearance, collision incidents), and the
episode driver's `--events FILE` scores every episode with the fleet's scorer:

```bash
docker run -d --name robot --network robots-sim -v "$PWD/packages:/packages:ro" -v "$PWD/out:/out" \
  -e PACKAGES_DIR=/packages <registry>/robots-sim/control-cpu:latest-arm64 \
  /opt/venv/bin/python -m robots_sim_control.kinematic_robot --robot rover --scene warehouse_demo \
  --task waypoint_nav --seed 7 --world mujoco --events /out/events.jsonl
# ... bridge and control stack as above, with -v "$PWD/out:/out" on the control container
docker exec -e CONTROL_TOKEN=dev-token control python3 -m robots_sim_control.episodes \
  --packages /packages --task waypoint_nav --scene warehouse_demo --seed 7 --count 2 --events /out/events.jsonl
```

`standalone_check.sh --world mujoco` runs it on the arm64 CodeBuild host. Measured: `nav2_waypoints`
unchanged, 2/2 episodes succeeded by the fleet's scorer (3/3 waypoints each, closest approach 0.11–0.33 m, no wall
contact), 70 s and 46 s of wall time. The same two episodes on the fleet (Isaac Sim, run `20261121-185113-b2b893`):
2/2 succeeded, 67 s and 45 s.

## Driving episodes

```bash
python3 -m robots_sim_control.episodes --url http://<control host>:8082 --token "$CONTROL_TOKEN" \
  --packages ./packages --task waypoint_nav --scene my_site --seed 7 --count 3 [--timeout-scale 2] [--out summary.json]
python3 -m robots_sim_control.episodes ... --print-instances       # what the episodes will ask, start poses included
python3 -m robots_sim_control.episodes ... --instance episode.json # your own: {instruction, waypoints, start, timeout_s}
```

It runs inside the control image (`docker exec`) or on a laptop (`PYTHONPATH=contracts:images/control`, Python 3.11+,
PyYAML). Per episode it waits for the stack's `/healthz`, checks `/audit` (forbidden names visible: refuse; missing
contract topics: reported, e.g. `/clock` on a real robot), then `/episode/start`, polls `/episode/status` until a
claim, the controller's exit or the timeout (the task's `timeout_s` × `--timeout-scale`, wall time), then
`/episode/stop` and `/episode/upload`. Exit code 0 if every episode was claimed `done`.

Start poses: the robot must stand at the first episode's start pose (AMCL is initialised there). Later episodes
start wherever the previous one ended and keep the current localisation (`--set-start always` re-initialises each
time; `never` never does: the robot is already localised).

## On the platform

The same images run as each run's control task (design §3.8): `cpu` on Fargate, `gpu` on its own g4dn.xlarge,
`arm64` on Fargate Graviton. A run can ask for another host family than its stack's own with the run parameter
`CONTROL_HOST` (`"params": {"CONTROL_HOST": "arm64"}`) — e.g. to see how a stack behaves on an arm64 CPU before
putting it on an edge device. The API refuses a family the stack does not fit (a VLA stack on a CPU family).
