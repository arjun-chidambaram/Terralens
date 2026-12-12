# TerraLens Local Models Registry

TerraLens operates strictly offline at runtime and never downloads weights automatically.
Embedder tiers are selected automatically at startup in priority order:

| Tier | Identifier | Model / Method | Local Path | Origin | License | SHA-256 | Status |
|---|---|---|---|---|---|---|---|
| (a) | `tier_a_remoteclip` | RemoteCLIP / GeoRSCLIP (`ViT-B-32` / `RN50`) via `open_clip` | `./models/*remoteclip*.pt` or `./models/*georsclip*.pt` | Wuhan University / Earth-Observation CLIP checkpoints | MIT / Apache-2.0 (check upstream model card) | `not downloaded` | Optional |
| (b) | `tier_b_openclip` | Generic OpenCLIP (`ViT-B-32`) via `open_clip` | `./models/*openclip*.pt` or `./models/*.pt` / `.safetensors` | LAION / OpenCLIP | MIT | `not downloaded` | Optional |
| (c) | `tier_c_handcrafted` | Deterministic 64-d Spectral, Texture, Edge & Concept Embedder | Built-in (`backend/ingest/embedder.py`) | TerraLens (NumPy + SciPy + scikit-image) | Project license | `built-in (deterministic)` | Active fallback |

## Notes

- If `./models/` contains no compatible checkpoint files (or `open_clip_torch` / `torch` are not installed), Tier (c) activates automatically with zero crashes and full text-to-tile concept query support.
- Vector indexes record which embedder tier generated them and refuse to mix embeddings from different tiers inside the same index.
