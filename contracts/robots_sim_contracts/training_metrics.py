"""Training metrics from the trainer's log (design §5.10, "Observability"): one parser for the job and the API.

lerobot-train logs one line every ``log_freq`` steps, e.g.

    Training:  48%|####8 | 9600/20000 [23:16<24:38,  7.03step/s]INFO 2026-11-13 14:50:27 ot_train.py:641 step:10K
    smpl:154K ep:254 epch:4.71 loss:0.086 grdn:1.170 lr:5.5e-05 updt_s:0.140 data_s:0.003 smp/s:112 mem_gb:5.11 ...

(tqdm's progress bar and the logger share the line once carriage returns become newlines). lerobot rounds its own
``step:`` label (9600 prints as "10K"), so the exact step is tqdm's counter, on this line or the last bar seen.

In the job, ``metrics_tap.py`` (images/train) passes the log through, emits one ``[metrics] {json}`` line per such
line (what SageMaker's metric definitions and the API read) and thins tqdm's per-step bar to one line every 30 s.
For a log written without the tap, the API parses the raw lines with the same function.

Dependency-free; the training image copies this file next to the tap.
"""
from __future__ import annotations

import json
import re
from typing import Any

METRICS_PREFIX = "[metrics] "
TQDM_RE = re.compile(r"(\d+)/(\d+) \[([0-9:]+)<([0-9:?]+),\s*([0-9.]+|\?)\s*(step/s|s/step|it/s|s/it)\]")
KV_RE = re.compile(r"([A-Za-z_][\w/]*):(\S+)")
# lerobot key -> our name. Anything else numeric on the line is kept under its own name (losses_after_* etc.).
KEYS = {"loss": "loss", "grdn": "grad_norm", "lr": "lr", "updt_s": "update_s", "data_s": "data_s",
        "smp/s": "samples_per_s", "mem_gb": "gpu_mem_gb", "epch": "epoch", "ep": "episodes_seen", "smpl": "samples"}
SUFFIX = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}
# what SageMaker's metric definitions scrape from the [metrics] lines (also the CloudWatch metric names)
METRIC_DEFINITIONS = [{"Name": f"train:{k}", "Regex": rf'"{k}": (-?[0-9.]+(?:[eE][-+]?[0-9]+)?)'}
                      for k in ("loss", "grad_norm", "lr", "rate", "update_s", "data_s", "gpu_mem_gb", "step")]
RL_METRIC_DEFINITIONS = [{"Name": f"train:{k}", "Regex": rf'"{k}": (-?[0-9.]+(?:[eE][-+]?[0-9]+)?)'}
                         for k in ("loss", "rate", "step", "reward", "ep_len", "env_steps_per_s", "iteration_s")]


def _num(v: str) -> float | None:
    v = v.strip().rstrip(",")
    mult = 1.0
    if v and v[-1] in SUFFIX:
        mult, v = SUFFIX[v[-1]], v[:-1]
    try:
        return float(v) * mult                        # nan / inf kept: a non-finite loss is a health signal
    except ValueError:
        return None


def parse_tqdm(line: str) -> dict[str, Any] | None:
    """The last progress bar on a line: {step, total, rate} (rate in steps/s), or None."""
    m = None
    for m in TQDM_RE.finditer(line):
        pass
    if m is None:
        return None
    rate = None
    if m.group(5) != "?":
        r = float(m.group(5))
        rate = r if m.group(6) in ("step/s", "it/s") else (1.0 / r if r else None)
    return {"step": int(m.group(1)), "total": int(m.group(2)), "rate": rate}


def parse_step_line(line: str, last_bar: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """lerobot's periodic training line -> one metrics point, or None if the line is not one.

    ``last_bar``: the most recent progress bar seen before this line (when they are on separate lines)."""
    i = line.find(" step:")
    if i < 0 or "loss:" not in line[i:]:
        return None
    bar = parse_tqdm(line[:i]) or last_bar
    point: dict[str, Any] = {}
    for k, v in KV_RE.findall(line[i:]):
        x = _num(v)
        if x is None:
            continue
        point[KEYS.get(k, k)] = x
    if "loss" not in point:
        return None
    label = point.pop("step", None)                   # lerobot's rounded step label
    point["step"] = int(bar["step"]) if bar else (int(label) if label is not None else None)
    if bar:
        point["total"] = bar["total"]
        if bar.get("rate"):
            point["rate"] = round(bar["rate"], 4)
    for k in ("samples", "episodes_seen"):
        if k in point:
            point[k] = int(point[k])
    return point


def format_metrics_line(point: dict[str, Any]) -> str:
    return METRICS_PREFIX + json.dumps({k: v for k, v in point.items() if v is not None}, separators=(", ", ": "))


def parse_metrics_line(line: str) -> dict[str, Any] | None:
    i = line.find(METRICS_PREFIX)
    if i < 0:
        return None
    try:   # CloudWatch can fold the lines that follow (no timestamp of their own) into the same event: read one object
        d, _ = json.JSONDecoder().raw_decode(line[i + len(METRICS_PREFIX):])
    except ValueError:
        return None
    return d if isinstance(d, dict) and "step" in d else None


def points_from_log(lines: list[str]) -> list[dict[str, Any]]:
    """Every metrics point of a log, in order: the tap's [metrics] lines if there are any, else the raw lines."""
    tapped = [p for p in (parse_metrics_line(x) for x in lines) if p]
    if tapped:
        return tapped
    out, bar = [], None
    for line in lines:
        p = parse_step_line(line, bar)
        b = parse_tqdm(line)
        if b:
            bar = b
        if p:
            out.append(p)
    return out


# ----------------------------------------------------------------------------- RL (Isaac Lab, rsl_rl)

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
RSL_ITER_RE = re.compile(r"Learning iteration\s+(\d+)/(\d+)")
RSL_KV_RE = re.compile(r"^\s*([A-Za-z][\w /.]*?):\s*(-?[0-9.]+(?:[eE][-+]?[0-9]+)?|nan|inf|-inf)s?\s*$")
# rsl_rl label -> our name (a point's "loss" is the value-function loss, so the monitor's finite-loss check applies)
RSL_KEYS = {"Mean value loss": "loss", "Mean surrogate loss": "surrogate_loss", "Mean entropy loss": "entropy_loss",
            "Mean reward": "reward", "Mean episode length": "ep_len", "Mean action std": "action_std",
            "Steps per second": "env_steps_per_s", "Iteration time": "iteration_s",
            "Metrics/base_velocity/error_vel_xy": "error_vel_xy", "Metrics/base_velocity/error_vel_yaw": "error_vel_yaw",
            "Episode_Termination/body_contact": "body_contact", "Episode_Termination/time_out": "time_out"}


class RslRlParser:
    """rsl_rl's per-iteration block -> one metrics point (the same shape as lerobot's, so the monitor reads both)::

        Learning iteration 100/4000 ... Steps per second: 68882 ... Mean value loss: 0.3657 ... Mean reward: 174.09
        ... Iteration time: 1.43s

    ``feed`` takes one log line (ANSI codes allowed) and returns the finished point when the block ends with its
    ``Iteration time`` line, else None. ``rate`` is iterations per second."""

    def __init__(self) -> None:
        self._it: tuple[int, int] | None = None
        self._p: dict[str, Any] = {}

    def feed(self, line: str) -> dict[str, Any] | None:
        line = ANSI_RE.sub("", line)
        m = RSL_ITER_RE.search(line)
        if m:
            self._it, self._p = (int(m.group(1)), int(m.group(2))), {}
            return None
        if self._it is None:
            return None
        kv = RSL_KV_RE.match(line)
        if not kv:
            return None
        key, val = kv.group(1).strip(), _num(kv.group(2))
        if val is None:
            return None
        if key in RSL_KEYS:
            self._p[RSL_KEYS[key]] = val
        if key != "Iteration time":
            return None
        point = {"step": self._it[0] + 1, "total": self._it[1], **self._p}
        if val > 0:
            point["rate"] = round(1.0 / val, 4)
        self._it, self._p = None, {}
        return point
