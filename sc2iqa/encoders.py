"""Pinned model adapters. The calibration math lives in core.py."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .core import text_direction, iqa_pairs
from .images import ordered_views, pooled_features

# (OpenCLIP architecture, weight tag, SHA-256). Load the local file explicitly
# so that a pretrained tag cannot silently change the activation function.
CLIP = {
    "RN50": ("RN50", "openai",
             "afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762"),
    "ViT-L-14": ("ViT-L-14", "openai",
                 "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836"),
    "OpenCLIP-B32-laion400m": ("ViT-B-32-quickgelu", "laion400m_e31",
                               "d867053b2301634007ed9af230bfb1a217ec634f6c0329f04092133ae5c4b89e"),
}
HUB = {
    "SigLIP-B16-224": ("google/siglip-base-patch16-224", "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"),
    "ViT-B-16-SigLIP2": ("timm/ViT-B-16-SigLIP2", "eee10eff6dd8cabae2d7f379d4e8cfcd352030aa"),
    "PE-Core-B-16": ("timm/PE-Core-B-16", "0038414f37721c5eafc1a5e0da802d291c909de3"),
    "EVA02-B-16": ("timm/eva02_base_patch16_clip_224.merged2b_s8b_b131k",
                   "1db484c6a022ce66497420e0f60800aeffae5fe3"),
    "MobileCLIP2-S2": ("timm/MobileCLIP2-S2-OpenCLIP", "ac6b37c8fc40b62b623d09ed228a6f0c9bc29fe6"),
}
MODELS = (*CLIP, *HUB)
FP16_MODELS = ("RN50", "ViT-L-14")


def inference_settings(model, device, fp16):
    """Resolve defaults before opening model weights or looking up a feature cache."""
    if device is None:
        try:
            import torch
        except ImportError:
            device = "cpu"
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"
    device = str(device)
    supported = device.split(":")[0] == "cuda" and model in FP16_MODELS
    if fp16 and not supported:
        raise ValueError("FP16 is supported on CUDA for RN50 and ViT-L-14")
    return device, supported if fp16 is None else fp16


def _checkpoint(model, weights):
    if model in HUB:
        if weights is not None:
            return Path(weights)
        from huggingface_hub import hf_hub_download

        repo, revision = HUB[model]
        files = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]
        if model == "SigLIP-B16-224":
            files.extend(["config.json", "spiece.model", "model.safetensors"])
        else:
            files.extend(["open_clip_config.json", "open_clip_model.safetensors"])
        for filename in files:
            path = hf_hub_download(repo, filename, revision=revision)
        return Path(path).parent
    from open_clip.pretrained import download_pretrained_from_url, get_pretrained_url

    arch, tag, digest = CLIP[model]
    if weights is None:
        weights = download_pretrained_from_url(get_pretrained_url(arch, tag))
    path = Path(weights)
    with path.open("rb") as f:
        check = hashlib.file_digest(f, "sha256").hexdigest()
    if check != digest:
        raise ValueError(f"Unexpected SHA-256 for {model}: {check}. Check the checkpoint.")
    return path


class Encoder:
    """One frozen encoder per worker. Image grids are updated between batches."""

    def __init__(self, model="RN50", *, device=None, weights=None, fp16=None):
        import torch

        if model not in MODELS:
            raise ValueError(f"Unknown model: {model}")
        self.name = model
        device, self.fp16 = inference_settings(model, device, fp16)
        self.device = torch.device(device)
        self.dtype = torch.float16 if self.fp16 else torch.float32
        self.google = model == "SigLIP-B16-224"
        self.grid_holder = self.rope = None
        folder = _checkpoint(model, weights)
        if self.google:
            from transformers import AutoModel, AutoTokenizer

            self.net = AutoModel.from_pretrained(folder, local_files_only=True)
            self.tokenize = AutoTokenizer.from_pretrained(folder, local_files_only=True)
            mean = std = [.5] * 3
        elif model in CLIP:
            import open_clip

            arch = CLIP[model][0]
            # OpenAI JIT files require the legacy loader. Only hash-verified
            # releases reach this call.
            self.net = open_clip.create_model(
                arch, pretrained=str(folder), weights_only=False,
                precision="pure_fp16" if self.fp16 else "fp32")
            self.tokenize = open_clip.get_tokenizer(arch)
            self.stride = 14 if model == "ViT-L-14" else 32
            visual = self.net.visual
            self.grid_holder = visual.attnpool if model == "RN50" else visual
            mean = [.48145466, .4578275, .40821073]
            std = [.26862954, .26130258, .27577711]
        else:
            import open_clip
            from timm.layers.format import Format

            cfg = json.loads((folder / "open_clip_config.json").read_text(encoding="utf-8"))
            mean, std = (cfg["preprocess_cfg"][k] for k in ("mean", "std"))
            self.net = open_clip.create_model(
                model, pretrained=str(folder / "open_clip_model.safetensors"), pretrained_image=False)
            if model == "ViT-B-16-SigLIP2":
                from open_clip.tokenizer import HFTokenizer

                self.tokenize = HFTokenizer(str(folder), context_length=64, clean="canonicalize",
                                            local_files_only=True)
            else:
                self.tokenize = open_clip.get_tokenizer(model)
            trunk = self.net.visual.trunk
            if model != "MobileCLIP2-S2":
                trunk.dynamic_img_size = True
                trunk.patch_embed.img_size = None
                trunk.patch_embed.flatten = False
                trunk.patch_embed.output_fmt = Format.NHWC
            self.rope = getattr(trunk, "rope", None)

        self.net.eval().requires_grad_(False)
        # The fixed direction needs no text tower on the GPU at inference.
        if self.fp16:
            self.net.visual.to(self.device)
        else:
            self.net.to(self.device)
        self.mean, self.std = (torch.tensor(a, device=self.device, dtype=self.dtype).view(1, 3, 1, 1)
                               for a in (mean, std))
        if self.grid_holder is not None:
            self.native = self.grid_holder.positional_embedding.detach()
            self.last_hw = None

    def _position(self, height, width):
        import torch
        from torch.nn.functional import interpolate

        if self.grid_holder is not None:
            hw = tuple((n + int(self.name == "RN50")) // self.stride for n in (height, width))
            if hw != self.last_hw:
                side = 224 // self.stride
                grid = self.native[1:].T.reshape(1, -1, side, side)
                pos = interpolate(grid, hw, mode="bicubic", align_corners=False)
                table = torch.cat([self.native[:1], pos.flatten(2)[0].T])
                self.grid_holder.positional_embedding = torch.nn.Parameter(table, requires_grad=False)
                self.last_hw = hw
        elif hasattr(self.rope, "update_feat_shape"):
            self.rope.update_feat_shape((height // 16, width // 16))

    def _image_batch(self, pixels):
        import torch

        if min(pixels.shape[1:3]) < 32:
            raise ValueError("Use images with a short side of at least 64 pixels")
        with torch.inference_mode():
            self._position(*pixels.shape[1:3])
            x = torch.from_numpy(pixels).to(self.device, self.dtype).permute(0, 3, 1, 2) / 255
            x = ((x - self.mean) / self.std).contiguous()
            if self.google:
                z = self.net.get_image_features(pixel_values=x, interpolate_pos_encoding=True)
                z = getattr(z, "pooler_output", z)
            else:
                z = self.net.encode_image(x)
            return z if self.fp16 else z.float().cpu().numpy()

    def half_views(self, images, batch_size=8):
        """Return unit FP16 embeddings in full-frame, then quadrant order."""
        import torch

        if not self.fp16:
            raise ValueError("Expected an FP16 encoder")
        with torch.inference_mode():
            z = torch.stack(ordered_views(images, self._image_batch, batch_size))
            if z.dtype != torch.float16:
                raise TypeError(f"Expected FP16 image features, got {z.dtype}")
            # The usual 1e-12 normalization epsilon rounds to zero in FP16.
            norms = torch.linalg.vector_norm(z, dim=-1, keepdim=True)
            unit = z / norms.masked_fill(norms == 0, 1)
            return unit.reshape(-1, 5, unit.shape[-1])

    def half_features(self, images, batch_size=8):
        """Keep the five-view mean on the device without normalizing it again."""
        return self.half_views(images, batch_size).mean(dim=1)

    def images(self, images, batch_size=8):
        """A small sequence of PIL images -> [images, dimensions]."""
        if self.fp16:
            x = self.half_features(images, batch_size).cpu().numpy()
            if not np.isfinite(x).all():
                raise ValueError("Invalid FP16 image features")
            return x
        return pooled_features(images, self._image_batch, batch_size=batch_size)

    def text(self, pairs=None):
        """Encode the fixed IQA pairs or a sequence of custom positive/negative pairs."""
        import torch

        pairs = iqa_pairs() if pairs is None else list(pairs)
        if not pairs or any(len(pair) != 2 for pair in pairs):
            raise ValueError("Specify positive/negative text pairs")
        lines = [line for pair in pairs for line in pair]
        if self.google:
            ids = self.tokenize(lines, padding="max_length", max_length=64, truncation=True,
                                return_tensors="pt").input_ids
        else:
            ids = self.tokenize(lines)
        parts = []
        with torch.inference_mode():
            if self.fp16:
                self.net.to(self.device)
            for batch in ids.split(32):
                batch = batch.to(self.device)
                if self.google:
                    z = self.net.get_text_features(input_ids=batch)
                    z = getattr(z, "pooler_output", z)
                else:
                    z = self.net.encode_text(batch)
                parts.append(z.to(self.dtype).cpu().numpy())
        embeddings = np.concatenate(parts)
        return text_direction(embeddings[::2], embeddings[1::2])
