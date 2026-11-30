"""Check the plane-1 bridge (design §3.8) with the real zenoh-bridge-ros2dds binary, on this machine, without ROS.

Two DDS domains (robot, control) on loopback are joined only by the two bridges, configured from a robot's
contract by robots_sim_contracts.bridge exactly as in a run (per-run credentials, robot side listening). Plain
CycloneDDS endpoints, announced as ROS nodes on ros_discovery_info (the bridge routes only what ROS nodes
announce), publish on: the contract's topics in their direction (must cross), the same topics in the wrong
direction, names outside the contract, and ground truth / simulator control (must not).

    pip install cyclonedds pyyaml        # (cyclonedds 11.x has wheels for current Pythons)
    python scripts/bridge_check.py --bin ./zenoh-bridge-ros2dds --robot rover [--wrong-password]

Exit code 0 when every case behaves (with --wrong-password: when nothing crosses at all).
"""
# no `from __future__ import annotations`: cyclonedds resolves the IDL classes' (function-local) annotations itself
import argparse
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "contracts"))

from robots_sim_contracts.bridge import bridge_env, write_bridge_files  # noqa: E402

LOOPBACK_XML = """<?xml version="1.0" encoding="UTF-8"?>
<CycloneDDS xmlns="https://cdds.io/config"><Domain Id="any"><General><Interfaces>
<NetworkInterface name="{lo}" multicast="false"/></Interfaces><AllowMulticast>false</AllowMulticast></General>
<Discovery><ParticipantIndex>auto</ParticipantIndex><MaxAutoParticipantIndex>40</MaxAutoParticipantIndex>
<Peers><Peer address="127.0.0.1"/></Peers></Discovery></Domain></CycloneDDS>"""


def cases(contract: dict) -> list[tuple[str, str, bool]]:
    """(topic, writer side, should cross)."""
    io = contract["robot_io"]
    provides = [t["name"] for t in io.get("provides") or []]
    consumes = [t["name"] for t in io.get("consumes") or []]
    out = [(n, "robot", True) for n in provides[:3]] + [(n, "control", True) for n in consumes[:2]]
    # the wrong direction, on names no other case uses (a reader on the same domain would get its writer locally)
    out += [(n, "control", False) for n in provides[3:4]] + [(n, "robot", False) for n in consumes[2:3]]
    out += [(provides[0] + "_extra", "robot", False), ("/x" + provides[0], "robot", False),
            ("/ground_truth/pose", "robot", False), ("/get_entity_state", "robot", False), ("/amcl_pose", "control", False)]
    return out


def run_check(binary: str, contract: dict, work: Path, *, wrong_password: bool = False, port: int = 7499,
              domains: tuple[int, int] = (11, 12), seconds: float = 15.0) -> list[dict]:
    lo = "lo0" if sys.platform == "darwin" else "lo"
    xml = work / "lo.xml"
    xml.write_text(LOOPBACK_XML.format(lo=lo))
    os.environ["CYCLONEDDS_URI"] = f"file://{xml}"        # before cyclonedds creates a participant
    from cyclonedds.domain import DomainParticipant
    from cyclonedds.idl import IdlStruct
    from cyclonedds.idl.types import array, float64, sequence, uint8
    from cyclonedds.pub import DataWriter
    from cyclonedds.qos import Policy, Qos
    from cyclonedds.sub import DataReader
    from cyclonedds.topic import Topic

    @dataclass
    class Vector3(IdlStruct, typename="geometry_msgs::msg::dds_::Vector3_"):
        x: float64
        y: float64
        z: float64

    @dataclass
    class Twist(IdlStruct, typename="geometry_msgs::msg::dds_::Twist_"):
        linear: Vector3
        angular: Vector3

    @dataclass
    class Gid(IdlStruct, typename="rmw_dds_common::msg::dds_::Gid_"):
        data: array[uint8, 16]

    @dataclass
    class NodeEntitiesInfo(IdlStruct, typename="rmw_dds_common::msg::dds_::NodeEntitiesInfo_"):
        node_namespace: str
        node_name: str
        reader_gid_seq: sequence[Gid]
        writer_gid_seq: sequence[Gid]

    @dataclass
    class ParticipantEntitiesInfo(IdlStruct, typename="rmw_dds_common::msg::dds_::ParticipantEntitiesInfo_"):
        gid: Gid
        node_entities_info_seq: sequence[NodeEntitiesInfo]

    base = {"BRIDGE_USER": "robots-sim", "BRIDGE_PASSWORD": "s3cret-check"}
    cfg_r = write_bridge_files(contract, "robot", {**base, "ROS_DOMAIN_ID": str(domains[0]),
                                                   "BRIDGE_LISTEN": f"tcp/127.0.0.1:{port}"}, work / "robot")
    cfg_c = write_bridge_files(contract, "control", {**base, "ROS_DOMAIN_ID": str(domains[1]),
                                                     "BRIDGE_CONNECT": f"tcp/127.0.0.1:{port}",
                                                     **({"BRIDGE_PASSWORD": "wrong"} if wrong_password else {})},
                               work / "control")
    env = bridge_env(dict(os.environ))
    procs = [subprocess.Popen([binary, "-c", str(c)], env=env, stdout=open(work / f"{n}.log", "w"), stderr=subprocess.STDOUT)
             for n, c in (("robot", cfg_r), ("control", cfg_c))]
    try:
        dps = {"robot": DomainParticipant(domains[0]), "control": DomainParticipant(domains[1])}
        tests = cases(contract)
        pairs = []
        for name, wside, _ in tests:
            rside = "control" if wside == "robot" else "robot"
            pairs.append((DataWriter(dps[wside], Topic(dps[wside], f"rt{name}", Twist)),
                          DataReader(dps[rside], Topic(dps[rside], f"rt{name}", Twist))))
        qos = Qos(Policy.Reliability.Reliable(max_blocking_time=1), Policy.Durability.TransientLocal, Policy.History.KeepLast(1))
        keep = []
        for side, dp in dps.items():          # each side's endpoints as one ROS node, as rmw announces them
            readers = [Gid(list(r.guid.bytes)) for (w, r), (_, ws, _) in zip(pairs, tests) if ws != side]
            writers = [Gid(list(w.guid.bytes)) for (w, r), (_, ws, _) in zip(pairs, tests) if ws == side]
            w = DataWriter(dp, Topic(dp, "ros_discovery_info", ParticipantEntitiesInfo), qos=qos)
            w.write(ParticipantEntitiesInfo(Gid(list(dp.guid.bytes)), [NodeEntitiesInfo("/", f"check_{side}", readers, writers)]))
            keep.append(w)
        t_end = time.time() + seconds
        while time.time() < t_end:
            for w, _ in pairs:
                w.write(Twist(Vector3(1.0, 2.0, 3.0), Vector3(0.0, 0.0, 0.5)))
            time.sleep(0.1)
        time.sleep(1.5)
        results = []
        for (_, r), (name, wside, expect) in zip(pairs, tests):
            got = len(r.take(N=100))
            should = expect and not wrong_password
            results.append({"topic": name, "from": wside, "expected": "routed" if should else "blocked",
                            "samples": got, "ok": (got > 0) == should})
        return results
    finally:
        for p in procs:
            p.terminate()
            p.wait(timeout=10)


def main() -> int:
    import yaml

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bin", required=True, help="the zenoh-bridge-ros2dds binary")
    ap.add_argument("--robot", default="rover")
    ap.add_argument("--wrong-password", action="store_true", help="the control side uses a wrong password")
    a = ap.parse_args()
    contract = yaml.safe_load((ROOT / "packages" / "robots" / a.robot / "contract.yaml").read_text())
    with tempfile.TemporaryDirectory() as d:
        results = run_check(a.bin, contract, Path(d), wrong_password=a.wrong_password)
    for r in results:
        print(f"{'PASS' if r['ok'] else 'FAIL'}  {r['topic']:42} from {r['from']:8} expected {r['expected']:8} "
              f"got {r['samples']} samples")
    ok = all(r["ok"] for r in results)
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
