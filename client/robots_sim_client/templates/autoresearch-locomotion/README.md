# {{name}}

An autoresearch project for a Sprout humanoid's walking policy (robots-sim, `engine: fauna`).

1. Train the baseline once, under the limits of `src/experiment.yaml`:
   `rs train fauna_sprout_walk --model-name sprout_walk_ref --set iterations=700 --set numEnvs=4096 --set seed=42 --set acceptLicence=true --wait`
2. `git init && git add . && git commit -m start`, then `cd src && bash evaluate.sh`: the first experiment trains the candidate
   (the baseline's block with another seed), so its difference to the baseline is the noise.
3. The agent may change everything that trains the policy: `src/candidate.yaml` (the training block: environment and runner overrides,
   a plugin, `initFrom`) and `src/components/` (plugins: a new algorithm, critic, reward terms, rollout loop or a whole pipeline). The
   read-only files are `src/experiment.yaml` (the compute limits and the constraints) and `src/evaluate.sh`.

See `integrations/demos/sprout-walk-open` of the robots-sim repository for a worked project and the skill's `references/fauna.md`.
