"""Let PyYAML dump tensors and arrays (loaded at start-up through robots_sim_code.pth, images/rl/Dockerfile).

Isaac Lab 3.0's train.py writes the env config with yaml.dump; the Humanoid task's config holds a CUDA tensor
(``joint_gears``) and the dump fails with "RepresenterError: cannot represent an object" (the Humanoid recipe).
Anything with ``tolist()`` is dumped as the list it converts to; every other object keeps the stock behaviour.
"""
try:
    import yaml.representer as _r

    def _wrap(cls) -> None:
        orig = cls.yaml_representers[None]

        def represent(self, data):
            tolist = getattr(data, "tolist", None)
            if callable(tolist):
                return self.represent_data(tolist())
            return orig(self, data)
        cls.add_representer(None, represent)

    for _cls in (_r.Representer, _r.SafeRepresenter):
        _wrap(_cls)
except Exception:  # noqa: BLE001 - never break an interpreter's start-up
    pass
