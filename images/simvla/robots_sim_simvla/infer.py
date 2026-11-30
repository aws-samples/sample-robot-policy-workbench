"""A published SimVLA checkpoint as a policy (design §5.9): images + joint state + instruction in, an action chunk out.
Used by the held-out evaluation after training and by the policy server.

The published model directory holds ``pretrained_model/`` (SimVLA's ``save_pretrained``), ``norm_stats.json``
(state and action statistics of the training episodes) and ``robots_sim.json`` (cameras in model order, joints,
chunk length, dataset rate, image size, action space).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from . import simvla_ext


def load_simvla(ckpt: str | Path):
    """A saved SimVLA model. ``SmolVLMVLA.from_pretrained`` builds the model on transformers 5's meta device, where
    SimVLA's constructor (which loads its backbone with ``from_pretrained``) is refused; so build it normally from
    the saved config (the backbone from SMOLVLM_PATH, baked into the image) and load the saved weights over it."""
    from safetensors.torch import load_file

    from models.configuration_smolvlm_vla import SmolVLMVLAConfig
    from models.modeling_smolvlm_vla import SmolVLMVLA

    cfg = SmolVLMVLAConfig.from_pretrained(str(ckpt))
    if os.environ.get("SMOLVLM_PATH"):
        cfg.smolvlm_model_path = os.environ["SMOLVLM_PATH"]
    model = SmolVLMVLA(cfg)
    state = load_file(str(Path(ckpt) / "model.safetensors"))
    missing, unexpected = model.load_state_dict(state, strict=False)
    # tied embeddings may be saved once; anything else missing means the checkpoint is not this model
    missing = [k for k in missing if "lm_head" not in k]
    if missing or unexpected:
        raise RuntimeError(f"{ckpt}: {len(missing)} missing tensors {missing[:3]}, {len(unexpected)} unexpected {unexpected[:3]}")
    return model


class SimVLAPolicy:
    def __init__(self, model_dir: str | Path, device: str | None = None, denoise_steps: int = 10) -> None:
        import torch
        from torchvision import transforms
        from torchvision.transforms import InterpolationMode

        from models.processing_smolvlm_vla import SmolVLMVLAProcessor

        self.torch = torch
        d = Path(model_dir)
        self.meta = json.loads((d / "robots_sim.json").read_text())
        simvla_ext.joint_space(int(self.meta["dim"]))          # register the action space before loading
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_simvla(d / "pretrained_model").to(self.device).eval()
        self.model.action_space.load_norm_stats(str(d / "norm_stats.json"))
        self.processor = SmolVLMVLAProcessor.from_pretrained(os.environ.get("SMOLVLM_PATH", self.meta.get("backbone")))
        self.cameras: list[str] = list(self.meta["cameras"])
        self.num_views = int(self.meta.get("num_views", 3))
        self.denoise_steps = denoise_steps
        size = int(self.meta.get("image_size", 384))
        # SimVLA's evaluation transform (its training one without the colour jitter)
        self.transform = transforms.Compose([
            transforms.Resize((size, size), interpolation=InterpolationMode.BICUBIC, antialias=True),
            transforms.ToTensor(), transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    def predict(self, images: dict[str, np.ndarray], state: np.ndarray, prompt: str) -> np.ndarray:
        """(H, D) actions in the dataset's units, for HxWx3 uint8 RGB frames keyed by camera (dataset key or name)."""
        from PIL import Image

        torch = self.torch
        views = []
        for key in self.cameras:
            img = images.get(key)
            if img is None:
                img = images[key.rsplit(".", 1)[-1]]
            views.append(self.transform(Image.fromarray(np.asarray(img, dtype=np.uint8))))
        mask = [True] * len(views) + [False] * (self.num_views - len(views))
        while len(views) < self.num_views:
            views.append(torch.zeros_like(views[0]))
        lang = {k: v.to(self.device) for k, v in self.processor.encode_language([prompt]).items()}
        with torch.no_grad():
            out = self.model.generate_actions(
                input_ids=lang["input_ids"], image_input=torch.stack(views)[None].to(self.device),
                image_mask=torch.tensor([mask], device=self.device),
                proprio=torch.as_tensor(np.asarray(state, dtype=np.float32))[None].to(self.device),
                steps=self.denoise_steps)
        return out[0].float().cpu().numpy()
