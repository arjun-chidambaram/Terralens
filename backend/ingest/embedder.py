"""Three-tier offline embedder for TerraLens (RemoteCLIP -> OpenCLIP -> Handcrafted)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image
from scipy.ndimage import sobel


logger = logging.getLogger(__name__)

TIER_A = "tier_a_remoteclip"
TIER_B = "tier_b_openclip"
TIER_C = "tier_c_handcrafted"

WEIGHT_EXTENSIONS = {".pt", ".pth", ".bin", ".safetensors"}
HANDCRAFTED_DIM = 64


class EmbedderProtocol(Protocol):
    tier_id: str
    model_name: str
    dim: int
    checkpoint_path: Path | None

    def embed_tile(self, tile_arr: np.ndarray) -> np.ndarray: ...

    def embed_text(self, query: str) -> np.ndarray: ...

    def info(self) -> dict[str, Any]: ...


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        out = np.zeros_like(arr, dtype=np.float32)
        if out.size > 0:
            out[0] = 1.0
        return out
    return (arr / norm).astype(np.float32)


def _tile_to_pil_rgb(tile_arr: np.ndarray) -> Image.Image:
    rgb = tile_arr[:3].astype(np.float32)
    if rgb.shape[0] < 3:
        rgb = np.repeat(rgb[:1], 3, axis=0)
    _, h, w = rgb.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(3):
        lo, hi = np.percentile(rgb[c], (2.0, 98.0))
        if hi <= lo:
            hi = lo + 1.0
        out[:, :, c] = (np.clip((rgb[c] - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(
            np.uint8
        )
    return Image.fromarray(out, mode="RGB")


def _infer_openclip_arch(ckpt_path: Path) -> str:
    name = ckpt_path.name.lower()
    if "rn50" in name:
        return "RN50"
    if "vit-l-14" in name or "vit_l_14" in name:
        return "ViT-L-14"
    if "vit-b-16" in name or "vit_b_16" in name:
        return "ViT-B-16"
    return "ViT-B-32"


@dataclass
class OpenCLIPFileEmbedder:
    """Offline OpenCLIP / RemoteCLIP / GeoRSCLIP embedder loaded solely from ./models."""

    tier_id: str
    model_name: str
    checkpoint_path: Path
    model: Any
    preprocess: Any
    tokenizer: Any
    torch_mod: Any
    dim: int

    def embed_tile(self, tile_arr: np.ndarray) -> np.ndarray:
        pil_img = _tile_to_pil_rgb(tile_arr)
        tensor = self.preprocess(pil_img).unsqueeze(0)
        with self.torch_mod.no_grad():
            feats = self.model.encode_image(tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats[0].cpu().numpy().astype(np.float32)

    def embed_text(self, query: str) -> np.ndarray:
        tokens = self.tokenizer([query])
        with self.torch_mod.no_grad():
            feats = self.model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats[0].cpu().numpy().astype(np.float32)

    def info(self) -> dict[str, Any]:
        return {
            "tier": self.tier_id,
            "model_name": self.model_name,
            "dim": self.dim,
            "checkpoint": str(self.checkpoint_path),
            "fallback_active": False,
        }


class HandcraftedEmbedder:
    """Deterministic 64-d spectral, texture, edge, and concept-mapped embedder (Tier C)."""

    tier_id: str = TIER_C
    model_name: str = "handcrafted-spectral-texture-v1"
    dim: int = HANDCRAFTED_DIM
    checkpoint_path: Path | None = None

    # Concept prototypes live in dims 48..63 alongside physical spectral/edge priors
    CONCEPT_INDEX: dict[str, int] = {
        "water": 48,
        "forest": 49,
        "farmland": 50,
        "road": 51,
        "buildings": 52,
        "vehicles": 53,
        "bare": 54,
        "riverside_construction": 55,
    }

    def embed_tile(self, tile_arr: np.ndarray) -> np.ndarray:
        arr = tile_arr.astype(np.float32, copy=False)
        scale = 10000.0 if float(np.max(arr)) > 2.0 else 1.0
        r = np.clip(arr[0] / scale, 0.0, 1.0)
        g = np.clip((arr[1] if arr.shape[0] > 1 else arr[0]) / scale, 0.0, 1.0)
        b = np.clip((arr[2] if arr.shape[0] > 2 else arr[0]) / scale, 0.0, 1.0)
        nir = np.clip((arr[3] if arr.shape[0] >= 4 else arr[1]) / scale, 0.0, 1.0)

        vec = np.zeros(self.dim, dtype=np.float32)

        # 0..15: 4-bin histograms per band (R, G, B, NIR)
        bins = np.array([0.0, 0.15, 0.30, 0.55, 1.01], dtype=np.float32)
        for idx_b, band in enumerate((r, g, b, nir)):
            hist, _ = np.histogram(band, bins=bins)
            hist_f = hist.astype(np.float32) / max(1.0, float(band.size))
            vec[idx_b * 4 : (idx_b + 1) * 4] = hist_f

        # 16..27: NDVI, NDWI, and reflectance class fractions
        ndvi = (nir - r) / (nir + r + 1e-6)
        ndwi = (g - nir) / (g + nir + 1e-6)
        lum = (r + g + b) / 3.0

        dense_veg_frac = float(np.mean(ndvi > 0.52))
        mod_veg_frac = float(np.mean((ndvi > 0.25) & (ndvi <= 0.52)))
        water_frac = float(np.mean((ndwi > 0.12) & (nir < 0.12)))
        vehicle_px_frac = float(np.mean((lum > 0.50) & (nir < 0.55) & (ndvi < 0.05)))
        dark_pad_frac = float(np.mean((lum > 0.11) & (lum < 0.18) & (np.abs(ndvi) < 0.12)))
        built_frac = float(np.mean((lum > 0.24) & (lum < 0.44) & (ndvi < 0.08)))
        bare_frac = float(np.mean((r > 0.20) & (ndvi >= 0.02) & (ndvi <= 0.18)))

        vec[16] = float(np.clip((np.mean(ndvi) + 1.0) * 0.5, 0.0, 1.0))
        vec[17] = float(np.std(ndvi))
        vec[18] = float(np.clip((np.percentile(ndvi, 10) + 1.0) * 0.5, 0.0, 1.0))
        vec[19] = float(np.clip((np.percentile(ndvi, 90) + 1.0) * 0.5, 0.0, 1.0))
        vec[20] = dense_veg_frac
        vec[21] = mod_veg_frac
        vec[22] = float(np.clip((np.mean(ndwi) + 1.0) * 0.5, 0.0, 1.0))
        vec[23] = water_frac
        vec[24] = vehicle_px_frac
        vec[25] = built_frac
        vec[26] = dark_pad_frac
        vec[27] = bare_frac

        # 28..39: Edge & texture statistics
        gx = sobel(lum, axis=1, mode="reflect")
        gy = sobel(lum, axis=0, mode="reflect")
        grad = np.hypot(gx, gy)
        edge_density = float(np.mean(grad > 0.12))
        hv_balance = float(
            np.mean(np.abs(gx)) / (np.mean(np.abs(gx)) + np.mean(np.abs(gy)) + 1e-6)
        )
        # Road signature: narrow asphalt strips with adjacent edges
        road_px = (lum > 0.12) & (lum < 0.20) & (np.abs(ndvi) < 0.12) & (grad > 0.04)
        road_frac = float(np.mean(road_px))

        vec[28] = float(np.mean(grad))
        vec[29] = float(np.std(grad))
        vec[30] = float(np.percentile(grad, 90))
        vec[31] = edge_density
        vec[32] = hv_balance
        vec[33] = road_frac
        vec[34] = float(np.mean(r))
        vec[35] = float(np.mean(g))
        vec[36] = float(np.mean(b))
        vec[37] = float(np.mean(nir))
        vec[38] = float(np.std(nir))
        vec[39] = float(np.std(lum))

        # 40..47: Quadrant NDVI & brightness spread
        h_mid, w_mid = lum.shape[0] // 2, lum.shape[1] // 2
        quads = [
            (slice(0, h_mid), slice(0, w_mid)),
            (slice(0, h_mid), slice(w_mid, None)),
            (slice(h_mid, None), slice(0, w_mid)),
            (slice(h_mid, None), slice(w_mid, None)),
        ]
        for qi, (ys, xs) in enumerate(quads):
            vec[40 + qi] = float(np.clip((np.mean(ndvi[ys, xs]) + 1.0) * 0.5, 0.0, 1.0))
            vec[44 + qi] = float(np.mean(lum[ys, xs]))

        # 48..63: Interpretable semantic concept signature channels
        # Smooth physical responses so semantic text queries rank accurately
        forest_score = float(np.clip(dense_veg_frac * 2.2, 0.0, 1.5))
        farmland_score = float(
            np.clip((mod_veg_frac + 0.5 * dense_veg_frac) * (1.0 - min(1.0, water_frac * 3.0)), 0.0, 1.5)
            * (1.0 + 0.5 * edge_density)
        )
        # Note: forest has very high NIR & lower red edge grid than parcelled farmland
        if dense_veg_frac > 0.35 and float(np.mean(ndvi)) > 0.55:
            farmland_score *= 0.45
        water_score = float(np.clip(water_frac * 3.5, 0.0, 1.8))
        road_score = float(np.clip((road_frac * 22.0) + dark_pad_frac * 0.6, 0.0, 1.5))
        bldg_score = float(np.clip(built_frac * 4.0, 0.0, 1.5))
        veh_score = float(np.clip(vehicle_px_frac * 35.0 + (dark_pad_frac * 2.5 if vehicle_px_frac > 0.005 else 0.0), 0.0, 2.0))
        bare_score = float(np.clip(bare_frac * 1.4, 0.0, 1.5))
        riverside_bldg_score = float(
            np.clip(min(water_frac * 8.0, 1.0) * min(built_frac * 8.0, 1.0) * 1.8, 0.0, 2.0)
        )

        vec[48] = water_score
        vec[49] = forest_score
        vec[50] = farmland_score
        vec[51] = road_score
        vec[52] = bldg_score
        vec[53] = veh_score
        vec[54] = bare_score
        vec[55] = riverside_bldg_score

        return _l2_normalize(vec)

    def embed_text(self, query: str) -> np.ndarray:
        """Map natural-language retrieval queries onto the 64-d concept space."""
        q = query.lower().strip()
        tokens = set(re.findall(r"[a-z0-9]+", q))
        vec = np.zeros(self.dim, dtype=np.float32)

        has_water = bool(tokens & {"water", "river", "lake", "pond", "canal", "flood", "bodies"})
        has_forest = bool(tokens & {"forest", "trees", "woodland", "canopy", "dense", "woods"})
        has_farm = bool(tokens & {"farmland", "farm", "crop", "crops", "agriculture", "fields", "parcel"})
        has_road = bool(tokens & {"road", "roads", "highway", "street", "network", "asphalt", "bridge"})
        has_bldg = bool(tokens & {"building", "buildings", "built", "structure", "structures", "construction", "house", "warehouse"})
        has_veh = bool(tokens & {"vehicle", "vehicles", "car", "cars", "truck", "trucks", "parking", "depot", "concentrations"})
        has_bare = bool(tokens & {"bare", "soil", "sand", "cleared", "open", "ground"})

        if has_bldg and has_water:
            # e.g., "newly built structures near a river":
            # Weight built_frac (25), bright concrete/roof bands (2, 6, 10), edges (31),
            # and riverside_bldg_score (55), while keeping water_score (48) modest so
            # giant lakes without dense roofs do not dominate riverside structures.
            vec[55] = 2.0
            vec[52] = 1.8
            vec[25] = 3.2
            vec[10] = 2.4
            vec[6] = 1.6
            vec[2] = 1.6
            vec[31] = 1.4
            vec[48] = 0.35
            vec[23] = 0.30
        else:
            if has_water:
                vec[48] = 2.8
                vec[23] = 1.2
                vec[22] = 0.7
            if has_forest:
                vec[49] = 2.8
                vec[20] = 1.2
                vec[16] = 0.8
            if has_farm:
                vec[50] = 2.8
                vec[21] = 1.1
                vec[31] = 0.6
            if has_road:
                vec[51] = 3.2
                vec[33] = 2.4
                vec[31] = 0.8
                vec[26] = 0.6
            if has_bldg:
                vec[52] = 2.6
                vec[25] = 1.5
                vec[10] = 1.4
                vec[31] = 0.6
            if has_veh:
                vec[53] = 3.2
                vec[24] = 1.2
                vec[26] = 0.7
            if has_bare and not has_veh:
                vec[54] = 2.0
                vec[27] = 1.0

        # If query had no recognized keywords, produce a deterministic hash fallback
        if float(np.linalg.norm(vec)) <= 1e-6:
            seed = sum(ord(ch) * (i + 1) for i, ch in enumerate(q)) % (2**31 - 1)
            rng = np.random.default_rng(seed)
            vec = rng.standard_normal(self.dim).astype(np.float32)

        return _l2_normalize(vec)

    def info(self) -> dict[str, Any]:
        return {
            "tier": self.tier_id,
            "model_name": self.model_name,
            "dim": self.dim,
            "checkpoint": None,
            "fallback_active": True,
        }


def _find_checkpoints(models_dir: Path) -> tuple[list[Path], list[Path]]:
    """Discover Tier A (RemoteCLIP/GeoRSCLIP) and Tier B (generic OpenCLIP) local weights."""
    if not models_dir.is_dir():
        return [], []
    all_weights = sorted(
        p
        for p in models_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in WEIGHT_EXTENSIONS
    )
    tier_a: list[Path] = []
    tier_b: list[Path] = []
    for p in all_weights:
        lower = p.as_posix().lower()
        if "remoteclip" in lower or "georsclip" in lower:
            tier_a.append(p)
        else:
            tier_b.append(p)
    return tier_a, tier_b


def _try_load_openclip(ckpt_path: Path, tier_id: str) -> OpenCLIPFileEmbedder | None:
    try:
        import open_clip  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        logger.info("open_clip/torch not installed (%s); skipping %s", exc, ckpt_path.name)
        return None

    arch = _infer_openclip_arch(ckpt_path)
    try:
        model, _, preprocess = open_clip.create_model_and_transforms(
            arch, pretrained=str(ckpt_path)
        )
        tokenizer = open_clip.get_tokenizer(arch)
        model.eval()
        dummy = torch.zeros(1, 3, 224, 224)
        with torch.no_grad():
            dim = int(model.encode_image(dummy).shape[-1])
        return OpenCLIPFileEmbedder(
            tier_id=tier_id,
            model_name=f"{arch}:{ckpt_path.name}",
            checkpoint_path=ckpt_path,
            model=model,
            preprocess=preprocess,
            tokenizer=tokenizer,
            torch_mod=torch,
            dim=dim,
        )
    except Exception as exc:  # pragma: no cover - defensive fallback
        logger.warning("Failed to load local checkpoint %s (%s); falling back.", ckpt_path, exc)
        return None


def select_embedder(models_dir: Path) -> EmbedderProtocol:
    """Automatically select Tier (a), Tier (b), or Tier (c) offline from ./models."""
    tier_a_paths, tier_b_paths = _find_checkpoints(models_dir)

    for ckpt in tier_a_paths:
        loaded = _try_load_openclip(ckpt, TIER_A)
        if loaded is not None:
            logger.info("Selected embedder %s from %s", TIER_A, ckpt)
            return loaded

    for ckpt in tier_b_paths:
        loaded = _try_load_openclip(ckpt, TIER_B)
        if loaded is not None:
            logger.info("Selected embedder %s from %s", TIER_B, ckpt)
            return loaded

    fallback = HandcraftedEmbedder()
    logger.info(
        "No local CLIP weights loaded from %s; selected embedder %s (%s, dim=%d)",
        models_dir,
        fallback.tier_id,
        fallback.model_name,
        fallback.dim,
    )
    return fallback
