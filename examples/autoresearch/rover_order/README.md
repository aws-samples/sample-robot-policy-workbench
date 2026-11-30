# rover_order

**Goal.** Make the rover's waypoint tours succeed at least as often as the Nav2 baseline. The control stack is
`src/` (`greedy_waypoints.stack:main`); its parameter `order` (`given` or `nearest`) is in `src/component.yaml`.
**Fixed.** `experiment.yaml`. **One experiment:** `rs experiment run .` (writes `metrics.json`).
