# robots-sim/train: the SageMaker training image

The trainer in `trainer/` is vendored from
[aws-samples/sample-lerobot-policy-finetuning-on-sagemaker](https://github.com/aws-samples/sample-lerobot-policy-finetuning-on-sagemaker)
at commit `d594482a14959ec51a60e0881d06079a3742c531` (MIT-0, `LICENSE-sample`). It is the job side of that sample:
the SageMaker entrypoint, dataset checks, the policy registry (`trainer/policies/*.yaml`), `lerobot-train` flag
rendering, the fp32-master AMP driver, held-out open-loop evaluation against the hold-still baseline, smoke checks,
publishing, the offline reload check and the Hugging Face staging job. The sample's laptop pipeline (`finetune.sh`) is
not used: the robots-sim API and watcher orchestrate the jobs instead (design.md §5.10).

## robots-sim changes

| File | Change |
|---|---|
| `Dockerfile` | replaces `trainer/sagemaker/Dockerfile`: build context is the repository root, DLC region defaults to eu-west-2 |
| `trainer/policies/smolvla_base.yaml` | new recipe: fine-tune `lerobot/smolvla_base` (what the published PickOrange models did), cameras mapped onto the base's slots with `--rename_map` |
| `trainer/policies/smolvla.yaml` | `hardware.instance_types`: `ml.g7e.2xlarge` / `ml.g7e.4xlarge` first (ml.g6e is not offered for training in eu-west-2) |
| `trainer/metrics_tap.py` (new), `trainer/train_policy.sh` | the training log goes through the tap: a `[metrics] {json}` line per lerobot log line (also `metrics.jsonl` in the checkpoint directory), tqdm's per-step bar thinned to one every 30 s; `Dockerfile` copies its parser `contracts/robots_sim_contracts/training_metrics.py` next to it |
| `trainer/dataset_env.py` | exports `CAMERA_RENAME_MAP` (the dataset's cameras in `info.json` order → `observation.images.camera1..N`) |
| `trainer/eval_openloop.py` | the camera-key check counts keys the preprocessor renamed into, and lets SmolVLA skip empty camera slots (as `prepare_images` does) |
| `trainer/sagemaker/train_entrypoint.sh` | `mirror_published=1` copies the published model to `/opt/ml/checkpoints/<policy>/published/` (synced to S3 as plain files: the run's model package) |
| removed | `trainer/sagemaker/Dockerfile`, `trainer/sagemaker/build_and_push.sh`, `trainer/.dockerignore` (built by the training stack's CodeBuild project instead) |

To update from upstream, diff `trainer/` against the sample's `trainer/` and reapply the rows above.
