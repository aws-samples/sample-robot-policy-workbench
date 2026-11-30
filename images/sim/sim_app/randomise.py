"""Per-episode lights and camera mounting of a task's randomisation (design §5.7).

The runner writes the episode's values into the ground-truth episode marker; the observer reads them
(``Observer.randomisation``). On every change this module scales the intensity of every light of the stage by
``light_scale`` and moves each robot camera by its offset (``randomisation.camera_offsets``). Without values (between
episodes, or level 0) the lights and cameras are back at their authored values.
"""
from __future__ import annotations

import json

from robots_sim_contracts.randomisation import camera_offsets


class SceneRandomiser:
    def __init__(self, cams, log) -> None:
        self.cams = cams
        self.log = log
        self._key: str | None = None
        self._lights: list[tuple[object, float]] | None = None

    def _authored_lights(self):  # pragma: no cover - needs Isaac Sim
        import omni.usd
        from pxr import Usd, UsdLux

        out = []
        kinds = tuple(getattr(UsdLux, n) for n in ("BoundableLightBase", "NonboundableLightBase") if hasattr(UsdLux, n))
        for prim in Usd.PrimRange(omni.usd.get_context().get_stage().GetPseudoRoot()):
            if prim.HasAPI(UsdLux.LightAPI) or any(prim.IsA(k) for k in kinds):
                attr = UsdLux.LightAPI(prim).GetIntensityAttr()
                v = attr.Get()
                if v is not None:
                    out.append((attr, float(v)))
        return out

    def apply(self, r: dict | None) -> None:  # pragma: no cover - needs Isaac Sim
        key = json.dumps(r, sort_keys=True) if r else ""
        if key == self._key:
            return
        self._key = key
        if self._lights is None:
            self._lights = self._authored_lights()
        scale = float((r or {}).get("light_scale", 1.0))
        for attr, v in self._lights:
            attr.Set(v * scale)
        offs = camera_offsets(r, [c.name for c in self.cams])
        for c in self.cams:
            c.set_offset(offs.get(c.name))
        if r:
            self.log(f"randomisation level {r.get('level')}: light x{scale:.2f} on {len(self._lights)} lights, "
                     f"{len(offs)} cameras offset")
