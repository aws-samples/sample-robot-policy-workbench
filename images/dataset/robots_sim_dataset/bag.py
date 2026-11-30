"""Read an episode's rosbag2 MCAP (what the robot saw and was commanded) into per-topic message streams.

The control supervisor records the bag with ``--use-sim-time``, so log times are simulated time, the same clock as
the ground-truth trace. A message is timed by its header stamp when it has a non-zero one (sensor data: when it was
sampled or rendered), else by its log time (commands: when they reached the robot's side of the graph).
Decoding uses the message definitions stored in the bag (mcap-ros2-support), so no ROS installation is needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory


@dataclass
class Stream:
    topic: str
    times: list[float] = field(default_factory=list)      # simulated seconds, ascending
    msgs: list[Any] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.times)


def _stamp(msg: Any) -> float | None:
    h = getattr(msg, "header", None)
    st = getattr(h, "stamp", None)
    if st is None:
        return None
    t = float(st.sec) + float(st.nanosec) * 1e-9
    return t if t > 0 else None


def read_streams(path: Path | str, topics: Iterable[str]) -> dict[str, Stream]:
    """Every message on ``topics``, decoded, sorted by time. Topics absent from the bag come back empty."""
    wanted = list(dict.fromkeys(topics))
    out = {t: Stream(t) for t in wanted}
    with open(path, "rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        for _schema, channel, message, decoded in reader.iter_decoded_messages(topics=wanted, log_time_order=True):
            t = _stamp(decoded)
            s = out[channel.topic]
            s.times.append(t if t is not None else message.log_time * 1e-9)
            s.msgs.append(decoded)
    for s in out.values():                     # header stamps can be slightly out of log order
        if any(b < a for a, b in zip(s.times, s.times[1:])):
            order = sorted(range(len(s.times)), key=s.times.__getitem__)
            s.times = [s.times[i] for i in order]
            s.msgs = [s.msgs[i] for i in order]
    return out


def bag_topics(path: Path | str) -> dict[str, int]:
    """Topic -> message count, from the bag's summary (cheap: no message is read)."""
    with open(path, "rb") as f:
        summary = make_reader(f).get_summary()
    if summary is None or summary.statistics is None:
        return {}
    counts = summary.statistics.channel_message_counts
    return {ch.topic: counts.get(cid, 0) for cid, ch in summary.channels.items()}
