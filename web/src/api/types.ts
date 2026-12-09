export interface Pose {
  x: number;
  y: number;
  yaw: number;
}

export interface RobotSummary {
  name: string;
  display_name: string;
  description: string;
  base_type: "wheeled" | "legged" | "arm";
  profiles: string[];
  control_stacks: string[];
  /** locomotion policies the robot's simulated firmware can run instead of its bundled one (design §5.11) */
  firmware_models?: string[];
  namespace: string;
  asset_note: string;
  base: {
    type: string; kinematics?: string; max_linear?: number; max_angular?: number; joints?: string[]; gripper_joint?: string;
    wheel_radius?: number; track_width?: number; left_joints?: string[]; right_joints?: string[];
    init_joint_positions?: number[]; rest_pose_deg?: Record<string, number>;
    drive?: { stiffness: number; damping: number; max_effort: number; max_velocity: number };
  };
  sensors: { type: string; detail: string }[];
  cameras?: { name: string; parent?: string; frame: string; width: number; height: number; rate_hz: number }[];
  footprint?: { radius: number; polygon?: number[][] } | null;
  safety?: { max_tilt_rad?: number | null; fall_height?: number | null };
  simulation: { physics_dt: number; render_dt: number; physics_device?: string; usd?: string; base_link_prim?: string; policy?: string };
  topics: string[];
  io?: Record<"provides" | "consumes" | "services", { name: string; type?: string }[]>;
  has_model?: boolean;
  model_note?: string;
  model_bytes?: number;
  /** LeRobot v3 export (robot.yaml dataset), null if the robot exports none */
  dataset?: RobotDatasetSpec | null;
}

export interface RobotDatasetSpec {
  robot_type: string;
  fps: number;
  state: string[];
  action: string[];
  cameras: string[];
  /** an arm's bag holds its cameras only in runs recorded with recordDataset */
  needs_record_dataset: boolean;
}

export interface SceneSummary {
  name: string;
  display_name: string;
  description: string;
  locations: string[];
  spawns: string[];
  bounds?: { x: number[]; y: number[] };
  obstacles: number;
  location_poses: Record<string, Pose>;
  spawn_poses: Record<string, Pose & { z?: number }>;
  preview_key?: string;
  kind?: "navigation" | "manipulation";
  objects?: { name: string; role: string; mass: number; pose?: { xyz: number[]; quat_wxyz?: number[] } }[];
  asset_note?: string;
  stage?: string;
  has_model?: boolean;
  model_note?: string;
  model_bytes?: number;
}

export interface TaskSummary {
  name: string;
  display_name: string;
  description: string;
  compatible_profiles: string[];
  timeout_s: number;
  instruction: string;
  success: Record<string, unknown>;
  interactive: boolean;
  requires_llm: boolean;
  kind?: "navigation" | "manipulation";
  /** robustness randomisation ranges at level 1 (design §5.7); a run applies them at its RANDOMISATION level */
  randomisation?: { object_yaw_rad?: number; light_intensity?: [number, number]; camera_xyz_m?: number; camera_rpy_rad?: number } | null;
}

export interface ControlStack {
  name: string;
  display_name: string;
  description: string;
  uses_llm: boolean;
  compatible_profiles: string[];
  requires: string[];
  model_id_default?: string;
  runtime?: string;
  /** where the stack's own control task runs (design §3.8): cpu = Fargate, gpu = its own GPU instance */
  host?: { family: "cpu" | "gpu"; label: string; memory_mib: number; gpu_memory_gb: number } | null;
  entrypoint?: string;
  /** robots whose profiles (and, for a policy trained for one embodiment, name) fit the stack */
  robots?: string[];
  restricted_to?: string[];
  /** model packages the stack runs (a stack that runs trained policies) */
  policy_types?: string[];
  /** the stack runs without a model too (the component stack) */
  models_optional?: boolean;
  models?: string[];
  default_model?: string | null;
}

export interface ModelSummary {
  name: string;
  display_name: string;
  description: string;
  policy_type: string;
  robots: string[];
  tasks: string[];
  control_stacks: string[];
  /** robots whose simulated firmware runs this model (a locomotion policy bundle) */
  firmware_robots?: string[];
  source: { hub?: string; branch?: string | null; revision?: string; url?: string };
  licence?: string | null;
  interface: { cameras?: Record<string, string>; state?: { dim?: number; units?: string };
    action?: { dim?: number; units?: string }; prompt?: string; image_shape?: number[] };
  inference: { action_steps?: number; step_s?: number };
  training: { base_model?: string; datasets?: string[]; episodes?: number; steps?: number; framework?: string; notes?: string;
    recipe?: string; dataset_id?: string; batch_size?: number; instance_type?: string };
  reported: { result?: string; setting?: string; source?: string; robots_sim?: string };
  size_bytes?: number | null;
  /** trained in robots-sim (design §5.10): the training job that produced it */
  trained?: boolean;
  training_id?: string;
}

export interface Catalog {
  robots: RobotSummary[];
  scenes: SceneSummary[];
  tasks: TaskSummary[];
  controllers: ControlStack[];
  models: ModelSummary[];
}

export interface Waypoint extends Pose {
  name: string;
}

export interface Verdict {
  success: boolean;
  failureReason: string | null;
  waypointsReached: number;
  waypointsTotal: number;
  waypoints: { name: string; t: number | null; error_m?: number }[];
  durationS: number;
  episodeSimS: number;
  pathLengthM: number;
  minClearanceM: number | null;
  collisions: number;
  falls: number;
  timedOut: boolean;
  mode?: "task" | "session" | "manipulation";
  itemsTotal?: number;
  itemsInContainer?: number;
  itemsPeak?: number;
  items?: { name: string; inContainerAtEnd: boolean; everInContainer: boolean }[];
  endedAtRest?: boolean;
  visited?: { name: string; t: number }[];
  endReason?: string;
  controllerClaim: string | null;
  claimConsistent: boolean | null;
}

export interface Episode {
  runId: string;
  itemId: string;
  episodeId: string;
  status: "queued" | "running" | "succeeded" | "failed" | "cancelled";
  phase?: string;
  instance: {
    start: Pose & { z?: number }; waypoints: Waypoint[]; instruction: string; timeout_s: number; index: number; seed: number;
    kind?: "navigation" | "manipulation"; objects?: { name: string; xyz: number[]; quat_wxyz: number[] }[];
  };
  verdict?: Verdict;
  failureReason?: string | null;
  infrastructureFailure?: boolean;
  artifacts?: Record<string, string>;
  startedAt?: string;
  finishedAt?: string;
  updatedAt?: string;
}

export interface RunMetrics {
  episodes: number;
  successes: number;
  successRate: number | null;
  successRateCI95: [number, number] | null;
  meanDurationS: number | null;
  medianDurationS: number | null;
  itemsPlacedMean?: number; itemsPlacedCI95?: [number, number]; itemsTotal?: number | null; itemsEverMean?: number;
  collisions: number;
  falls: number;
  claimInconsistencies: number;
  total: number;
  done: number;
  running: number;
  infrastructureFailures: number;
}

export interface Run {
  runId: string;
  name?: string;
  /** estimate: the simulation instance's on-demand price x the run's wall time (design §1.1 F20) */
  cost?: Cost | null;
  /** set while a deleted run's task is being stopped; the run disappears once it has stopped */
  deleting?: boolean;
  robot: string;
  scene: string;
  task: string;
  controller: string;
  /** the model package the control stack ran (stacks that run trained policies) */
  model?: string | null;
  /** the component (a policy from a folder) the run used, with its provenance */
  component?: { bundle: string; name?: string; params?: Record<string, unknown>; git?: ComponentRef["git"] } | null;
  episodes: number | Episode[];
  seed: number;
  status: "queued" | "running" | "succeeded" | "failed" | "cancelled";
  phase?: string;
  mode: "stub" | "live";
  note?: string | null;
  failureReason?: string | null;
  infrastructureFailure?: boolean;
  liveChannel?: string | null;
  createdAt: string;
  createdBy?: string;
  updatedAt: string;
  queuedForS?: number;
  recordVideo?: boolean;
  recordDataset?: boolean;
  metrics: RunMetrics;
  artifacts?: Record<string, string>;
  interactive?: boolean;
  chatReady?: boolean;
  /** launch timeline (the run list carries only the current step) */
  launch?: Launch;
  /** the GPU instance the run's task landed on (recorded when first seen) */
  instanceType?: string;
  instanceId?: string;
  instanceAz?: string;
}

export type LaunchStepId = "capacity" | "images" | "packages" | "simulator" | "control" | "audit" | "episodes";

export interface LaunchStep {
  id: LaunchStepId;
  label: string;
  status: "pending" | "active" | "done" | "failed" | "stopped" | "skipped";
  detail?: string | null;
  typical?: string;
  startedAt?: string | null;
  finishedAt?: string | null;
  /** seconds, for a finished step */
  durationS?: number | null;
  /** seconds so far, for the active step (at the time of the read) */
  elapsedS?: number | null;
}

export interface Launch {
  steps?: LaunchStep[];
  current: Pick<LaunchStep, "id" | "label" | "status" | "detail" | "elapsedS"> | null;
  instance?: { instanceType?: string; instanceId?: string; instanceAz?: string };
  elapsedS?: number | null;
}

export interface RunDetail extends Omit<Run, "episodes"> {
  episodes: Episode[];
}

export interface CreateRunRequest {
  name?: string;
  robot: string;
  scene: string;
  task: string;
  controller: string;
  /** model package for a stack that runs trained policies (default: the stack's default model) */
  model?: string;
  episodes: number;
  seed?: number;
  recordVideo: boolean;
  liveView: boolean;
  /** bag everything the LeRobot export reads (an arm's cameras) */
  recordDataset?: boolean;
  params?: Record<string, string | number>;
  /** first operator message of a chat session */
  message?: string;
  /** a pushed component (rs push): the run uses the control stack "component" */
  component?: ComponentRef;
}

/** a component bundle the run names, and where it came from (design §5.13) */
export interface ComponentRef {
  bundle: string;
  params?: Record<string, string | number | boolean>;
  git?: { url?: string; commit?: string; path?: string; dirty?: boolean | string };
}

/** a pushed component bundle (GET /v1/components) */
export interface ComponentBundle {
  bundle: string; name: string; kind: string; robots: string[]; runtime: string;
  params: Record<string, string | number | boolean>; git: ComponentRef["git"]; pushedAt?: string | null;
}

export interface ChatMessage {
  runId: string;
  itemId: string;
  role: "user" | "agent" | "tool_call" | "tool_result" | "system";
  text?: string;
  tool?: string;
  args?: Record<string, unknown>;
  status?: string;
  createdAt?: string;
  createdBy?: string;
}

export interface ChatState {
  runId: string;
  active: boolean;
  phase?: string;
  agentReady: boolean;
  messages: ChatMessage[];
}

export interface LiveStatus {
  runId: string;
  active: boolean;
  phase?: string;
  episodeId: string | null;
  liveChannel: string | null;
  snapshotUrl: string | null;
  snapshotAt?: string | null;
}

export interface LiveViewCredentials {
  channel: string;
  channelArn: string;
  region: string;
  wssEndpoint: string;
  iceServers: { urls: string[]; username?: string; credential?: string }[];
  role: "VIEWER";
  credentials: { accessKeyId: string; secretAccessKey: string; sessionToken: string; expiration: string };
}

export interface EpisodeArtifacts {
  runId: string;
  episodeId: string;
  keys: Record<string, string>;
  urls: Record<string, string>;
}

export interface DeleteRunResult {
  runId: string;
  deleted?: boolean;
  deleting?: boolean;
  objects?: number;
  logStreams?: number;
  items?: number;
  note?: string;
}

export interface DatasetSummary {
  episodes: number;
  frames: number;
  tasks: number;
  /** ground-truth successes; null for an imported dataset (no verdicts) */
  successes: number | null;
  skipped: { run: string; episode: string; skipped: string; success?: boolean }[];
  fps: number;
  vcodec: string | null;
  robotType: string | null;
  bytes: number;
  // imported datasets
  taskNames?: string[];
  cameras?: { key: string; shape?: number[]; dtype: string }[];
  warnings?: string[];
  commit?: string;
  licence?: string | null;
  originalFormat?: string;
  converted?: boolean;
}

/** where an imported dataset comes from: a Hugging Face Hub repository, pinned to one commit */
export interface DatasetSource {
  hub: string;
  revision: string;
  commit: string;
  url: string;
  licence?: string | null;
}

/** where an RL expert's demonstrations come from: the training job that recorded them */
export interface ExpertSource {
  training: string;
  recipe: string;
  model: string;
}

export interface Dataset {
  /** the export task's Fargate size x wall time (design §1.1 F20) */
  cost?: Cost | null;
  datasetId: string;
  name: string;
  /** "runs": exported from simulation runs (default); "huggingface": imported from the Hub; "isaaclab_expert": the
   * demonstrations an RL expert recorded at the end of its training job (design §5.11) */
  origin?: "runs" | "huggingface" | "isaaclab_expert";
  /** huggingface: the Hub source; isaaclab_expert: the training job, recipe and model that recorded it */
  source?: DatasetSource | ExpertSource;
  runs: string[];
  /** the embodiment; for an import, the one robot whose layout it matches (else null) */
  robot: string | null;
  compatibleRobots?: string[];
  /** robot -> why the dataset's layout does not match it */
  robotFit?: Record<string, string[]>;
  format?: string;
  expected?: { episodes?: number; frames?: number; bytes?: number; files?: number; robotType?: string; cameras?: string[] };
  phase?: "downloading" | "converting" | "checking" | "uploading" | null;
  bytesDone?: number;
  bytesTotal?: number;
  tasks: string[];
  scenes: string[];
  controllers: string[];
  fps: number | null;
  vcodec: string | null;
  onlySuccess: boolean;
  trimIdle: boolean;
  scoredEpisodes: number;
  status: "queued" | "running" | "succeeded" | "failed" | "cancelled";
  mode: "stub" | "live";
  createdAt: string;
  createdBy?: string;
  updatedAt?: string;
  finishedAt?: string;
  failureReason?: string | null;
  episodesDone?: number;
  episodesSkipped?: number;
  summary?: DatasetSummary;
  datasetPrefix?: string;
  archiveKey?: string;
  s3Uri?: string;
  urls?: { archive?: string; info?: string };
}

export interface CreateDatasetRequest {
  /** export: finished runs of one robot */
  runs?: string[];
  /** import: a Hugging Face dataset id (owner/name) or URL, and a branch, tag or commit (default main) */
  hub?: string;
  revision?: string;
  name?: string;
  onlySuccess?: boolean;
  fps?: number;
  vcodec?: "libsvtav1" | "h264";
}

// ---------------------------------------------------------------------------- model training (design §5.10)

export interface TrainingRecipe {
  name: string;
  display_name: string;
  description: string;
  policy_type: string;
  base_model: string;
  licence: { class: string; url: string; requires_accept: boolean; summary: string };
  requires_language: boolean;
  max_action_dim: number;
  max_cameras: number | null;
  defaults: { steps: number; batch_size: number; chunk: number; save_freq: number };
  instanceTypes: { name: string; gpu: string; gpuMemoryGb: number; stepRate?: number | null }[];
}

/** an Isaac Lab reinforcement-learning recipe (design §5.11): no dataset, trains a policy bundle */
export interface RlRecipe {
  name: string;
  kind: "rl";
  display_name: string;
  description: string;
  policy_type: string;
  task: string;
  rl_library: string;
  robot: string | null;
  licence: { class: string; url: string; requires_accept: boolean; summary: string };
  defaults: { iterations: number; num_envs: number; seed: number };
  /** the demo it belongs to (design §5.11): "D1" = Watch it learn */
  demo?: string | null;
  reference?: string | null;
  /** a limitation to show with the recipe (e.g. "Isaac Lab only") */
  note?: string | null;
  /** the arm action modes a job may pick (SO-101 lift: absolute, relative, limited) */
  armActions?: string[];
  /** the task settings a job may override (Hydra keys) */
  overrides?: string[];
  /** an expert that records demonstrations */
  records?: boolean;
  instanceTypes: { name: string; gpu: string; gpuMemoryGb: number; gpus?: number; iterationS?: number | null;
    hourlyUsd?: number | null; estimatedHours?: number | null }[];
}

/** What a job cost (design §1.1 F20): on-demand list prices x billable or wall time, with what the figure covers */
export interface Cost {
  usd: number | null;
  basis: string;
  currency: "USD";
  region: string;
  pricesChecked: string;
  partial?: boolean;
  spotSavingsUsd?: number;
  instanceType?: string;
  seconds?: number;
  hourlyUsd?: number | null;
  stages?: Record<string, { instanceType?: string; billableSeconds?: number | null; usd: number | null; hourlyUsd?: number | null }>;
}

/** Isaac Lab evaluation episodes of one policy on the job's seed (design §5.11) */
export interface RlEval {
  episodes: number;
  mean_return?: number;
  std_return?: number;
  ci95?: number;
  mean_length?: number;
  timeout_rate?: number;
  successes?: number;
  success_rate?: number;
  unfinished?: number;
  /** a Sprout walking policy (Fauna deploy bundle): the share of control steps tracking the commanded velocity, and more */
  tracking_score?: { mean: number; ci95?: number | null };
  fall_rate?: number;
  rms_lin?: number;
  rms_ang?: number;
  peak_current_a?: number;
  /** how many first episodes each termination term ended (e.g. time_out, object_dropping) */
  terminations?: Record<string, number>;
}

/** The demo media of an RL job (design §5.11): progression reel, clips, reference, evaluation */
export interface RlMedia {
  prefix?: string;
  videos: { reel?: string; final?: string; reference?: string; train?: string[] };
  reel: { iteration: number; of?: number; clip?: string; eval?: RlEval | null }[];
  errors: string[];
  reference?: { kind: string; available: boolean; note?: string; unreliable?: boolean; checkpoint?: string } | null;
  evaluation?: { seed?: number; episodes?: number; success?: string | null; ours?: RlEval | null; reference?: RlEval | null;
    /** the same episodes on another terrain (a Sprout job): `uneven` */
    terrains?: Record<string, RlEval>;
    /** a second physics engine's reading of an example policy (Newton): informational */
    newton?: RlEval | null;
    robot?: { usd?: string; matches_package?: boolean; equivalent_asset?: string; library_asset?: string; missing_camera_parents?: string[]; camera_parents?: string[] } | null };
  urls?: { reel?: string | null; final?: string | null; reference?: string | null; train?: (string | null)[]; reel_clips?: (string | null)[] } | null;
}

export interface TrainingStage {
  job: string | null;
  status: "InProgress" | "Completed" | "Failed" | "Stopped" | "Stopping" | "Waiting";
  instanceType?: string;
  attempt?: number;
  /** earlier tries on other instance types (capacity fallback, design §5.11) */
  attempts?: { instanceType: string; job: string; reason: string; at: string; stopped?: boolean }[];
  secondaryStatus?: string;
  message?: string | null;
  startedAt?: string;
  endedAt?: string;
  failureReason?: string | null;
  billableSeconds?: number;
  trainingSeconds?: number;
  consoleUrl?: string;
  logsUrl?: string;
}

export interface HeldOutResult {
  mae: number;
  hold: number | null;
  ratio: number | null;
  beatsHold?: string;
  episodes?: number[];
  checkpointStep?: number;
}

export interface RlResult { iterations: number | null; firstReward: number | null; lastReward: number | null;
  iterationS: number | null; trainSeconds: number | null }

/** The demo clip being rendered on demand for a finished training (a separate job: the training's own status does not change) */
export interface TrainingDemo {
  status: "waiting" | "running" | "succeeded" | "failed";
  instanceType?: string;
  startedAt?: string;
  endedAt?: string;
  message?: string | null;
  waitingReason?: string;
  failureReason?: string;
  /** how far the robot walked in the clip (m), and what to know about it (a robot that barely moved) */
  movedM?: number;
  note?: string;
}

export interface Training {
  trainingId: string;
  /** an RL training: what its recipe's trainer supports (robots_sim_contracts.trainers), e.g. "demo", "clip", "reel" */
  capabilities?: string[];
  demo?: TrainingDemo;
  /** a fine-tuning job on the first N episodes of its dataset (data-size sweep), with a fixed held-out set */
  datasetEpisodes?: number;
  heldoutEpisodes?: number[];
  /** the robots-sim run started when the job succeeded (request ``evaluate``) */
  evaluate?: { scene: string; task: string; episodes: number; seed: number; controller?: string; params?: Record<string, string> };
  evaluationRunId?: string;
  evaluationError?: string;
  sweepId?: string;
  recipe: string;
  policyType: string;
  /** "rl": an Isaac Lab reinforcement-learning job (no dataset, batch or chunk); "component": a recipe from a folder,
   * whose result is the metrics its train() reported */
  kind?: "rl" | "component";
  datasetId: string | null;
  datasetName?: string | null;
  robot: string | null;
  controlStacks: string[];
  modelName: string;
  displayName: string;
  steps: number;
  batchSize: number;
  chunk: number;
  iterations?: number;
  numEnvs?: number;
  seed?: number;
  task?: string;
  instanceType: string;
  spot: boolean;
  smoke: boolean;
  acceptLicence: boolean;
  licenceClass: string;
  estimatedHours?: number | null;
  status: "queued" | "waiting" | "running" | "succeeded" | "failed" | "cancelled";
  stage: "stage" | "smoke" | "train" | null;
  /** waiting: no instance type of the recipe can start now (quota, capacity or busy); retried automatically */
  waitingStage?: string | null;
  waitingReason?: string | null;
  /** set when the job moved off the recipe's first choice */
  preferredInstanceType?: string;
  cost?: Cost | null;
  media?: RlMedia | null;
  /** the parity gate of a locomotion policy (design §5.11): ours vs the bundled policy in Isaac Sim's policy runner */
  parity?: { ok: boolean; spec?: string; tolerance: number; why?: string | null; wallS?: number;
    segments: { cmd: number[]; bundled: number | null; ours: number | null }[];
    terrain?: { scene?: string; ours?: TerrainWalks | null; bundled?: TerrainWalks | null } } | null;
  stages: Partial<Record<"stage" | "smoke" | "train", TrainingStage>>;
  smokeResult?: { passed: boolean; reasons: string[]; stepRate: number | null; heldOut: HeldOutResult | null; reloadOk?: boolean;
    iterationS?: number | null; bundleCheck?: { ok: boolean; obs_dim?: number; action_dim?: number; error?: string } | null;
    media?: RlMedia | null };
  result?: (Partial<HeldOutResult> & Partial<RlResult> & Record<string, unknown>) | null;
  model?: { name: string; display_name: string };
  trainMaxRuntimeS?: number;
  mode: "stub" | "live";
  createdAt: string;
  createdBy?: string;
  finishedAt?: string;
  failureReason?: string | null;
  stopRequested?: boolean;
  /** snapshot of the active stage's progress (set when the job is monitored) */
  progress?: { stage: string; step: number; total: number; pct: number | null; rate: number | null; etaS: number | null; at: string };
}

/** GET /v1/trainings/{id}/monitor (design §5.10, observability) */
export interface MetricsPoint {
  step: number;
  t?: number;
  total?: number;
  loss?: number | null;
  grad_norm?: number | null;
  lr?: number | null;
  update_s?: number | null;
  data_s?: number | null;
  samples_per_s?: number | null;
  gpu_mem_gb?: number | null;
  rate?: number | null;
  epoch?: number | null;
  samples?: number;
  /** RL (rsl_rl): mean reward, episode length, environment steps per second, seconds per iteration */
  reward?: number | null;
  ep_len?: number | null;
  env_steps_per_s?: number | null;
  iteration_s?: number | null;
  error_vel_xy?: number | null;
  body_contact?: number | null;
}

export interface TrainingMonitor {
  stage: "stage" | "smoke" | "train";
  available: boolean;
  job?: {
    name: string; status: string; secondaryStatus: string; failureReason?: string | null; instanceType: string; spot: boolean;
    transitions: { status: string; start: number | null; end: number | null; message: string | null; durationS: number | null }[];
    createdAt: number | null; startedAt: number | null; endedAt: number | null; elapsedS: number | null;
    maxRuntimeS: number | null; remainingS: number | null; billableS: number | null; trainingS: number | null;
    spotSavingsPct: number | null; interruptions: number;
  } | null;
  progress?: { step: number; total: number; pct: number | null; rate: number | null; etaS: number | null; lastPointAgeS: number | null } | null;
  series?: MetricsPoint[];
  hardware?: Record<string, [number, number][]>;
  phases?: { label: string; t: number; durationS: number | null; line: string }[];
  datasetCheck?: { level: "OK" | "WARN" | "FAIL"; message: string }[];
  errors?: { t: number; message: string }[];
  checkpoints?: { name: string; step: number; bytes: number; files: number; modified: number; weights: boolean; optimizerState: boolean }[];
  evals?: { checkpoint: string; step: number | null; mae: number; hold: number; ratio: number | null;
    joints: { name: string; mae: number; hold: number | null; ratio: number | null }[]; episodes?: number[]; stride?: number; samples?: number }[];
  health?: { level: "error" | "warning" | "info"; code: string; message: string }[];
  generatedAt?: number;
}

export interface CreateRlTrainingRequest {
  recipe: string;
  spot?: boolean;
  /** continue a finished job of the same recipe from its newest checkpoint */
  resumeFrom?: string;
  modelName: string;
  displayName?: string;
  iterations?: number;
  numEnvs?: number;
  seed?: number;
  instanceType?: string;
  smoke?: boolean;
  acceptLicence?: boolean;
}

export interface CreateTrainingRequest {
  dataset: string;
  recipe: string;
  modelName: string;
  displayName?: string;
  robot?: string;
  steps?: number;
  batchSize?: number;
  instanceType?: string;
  spot?: boolean;
  smoke?: boolean;
  acceptLicence?: boolean;
}

/** GET /v1/compare?runs=a,b (design §5.11) */
export interface ComparisonSide { runId: string; name?: string; robot: string; controller: string; model?: string | null;
  status: string; episodes: number; successes: number; successRateCI95: [number, number]; falls: number; collisions: number }
export interface Comparison {
  a: ComparisonSide; b: ComparisonSide; same: Record<string, string | number>; differs: string[]; paired: number;
  discordant: { onlyA: number; onlyB: number }; pMcNemar: number | null; pFisher: number | null; alpha: number;
  verdict: "A better" | "B better" | "no difference"; bothSucceeded: number;
  meanDurationBothS: { a: number | null; b: number | null }; episodesNeeded: number | null;
}

/** A run suite (design §1.1 F18): one run per variant on the same episodes, compared pairwise */
export interface SuiteRun {
  label: string; runId: string; status?: string; robot?: string; controller?: string; model?: string | null;
  metrics?: { total?: number; done?: number; successes?: number; successRate?: number | null; successRateCI95?: [number, number] | null;
    falls?: number; collisions?: number; meanDurationS?: number | null; infrastructureFailures?: number };
  cost?: Cost | null;
}
export interface Suite {
  suiteId: string; name: string; createdAt: string; scene: string; task: string; episodes: number; seed: number;
  status?: "running" | "done"; costUsd?: number;
  runs: SuiteRun[];
  pairs?: { a: string; b: string; verdict?: string; paired?: number; discordant?: { onlyA: number; onlyB: number };
    pMcNemar?: number | null; pFisher?: number | null; episodesNeeded?: number | null; error?: string }[];
}
export interface CreateSuiteRequest {
  name?: string; robot: string; scene: string; task: string; controller: string; episodes: number; seed: number;
  variants: { label?: string; robot?: string; controller?: string; model?: string; params?: Record<string, string>;
    component?: ComponentRef }[];
}

/** robots-sim runs of a policy (design §5.11: the transfer report) */
export interface TransferRun {
  runId: string; name?: string; status?: string; suiteId?: string | null; suiteLabel?: string | null;
  scene?: string; task?: string; controller?: string; model?: string | null;
  episodes: number; successes?: number | null; successRate?: number | null; successRateCI95?: [number, number] | null;
  falls?: number | null; collisions?: number | null; createdAt?: string;
}
export interface TransferTotal { runs: number; episodes: number; successes: number; successRate: number | null; falls: number }
export interface TrainingTransfer {
  trainingId: string; robot: string | null;
  policies: { label: string; model: string | null; isaacLab?: { mean_return?: number; ci95?: number; success_rate?: number | null } | null;
    parity?: Record<string, unknown> | null; robotsSim: TransferRun[]; total: TransferTotal }[];
  dataset?: { datasetId: string; groups: { label: string; runs: TransferRun[]; total: TransferTotal }[] };
}

/** A policy's walks over a terrain scene in the parity gate (measured, not gated). */
export interface TerrainWalks {
  reached?: boolean; reached_walks?: number; of?: number; fell?: boolean; max_x?: number; fell_at?: number[];
  reached_t?: number; error?: string;
}
