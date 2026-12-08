# {{name}}

An autoresearch project for a Sprout humanoid's walking policy (robots-sim, `engine: fauna`).

1. Train the baseline once, under the limits of `src/experiment.yaml`:
   `rs train fauna_sprout_walk --model-name sprout_walk_ref --set iterations=700 --set numEnvs=4096 --set seed=42 --set acceptLicence=true --wait`
2. `git init && git add . && git commit -m start`, then `cd src && bash evaluate.sh`: the first experiment trains the candidate
   (the baseline's block with another seed), so its difference to the baseline is the noise.
3. The agent edits `src/candidate.yaml` only. The read-only files are `src/experiment.yaml` and `src/evaluate.sh`.

See `integrations/demos/sprout-walk-tune` of the robots-sim repository for a worked project and the skill's `references/fauna.md`.
