"""Step 2: photo QC, target-animal segmentation, silhouette traits and masked DINOv2 embeddings.

Only visit-1 and visit-2 photos are processed: June (visit-3) photos never enter any model.

Pipeline per photo
  1. Instance segmentation with torchvision Mask R-CNN (ResNet-50-FPN v2, COCO weights, frozen).
     The target animal is the 'cow' detection (fallback: any quadruped class) maximising
     score x mask area x centrality. Automated QC flags: no detection, low score, mask touching
     >= 2 image borders, second large animal in frame, tiny mask.
  2. Silhouette traits from the binary mask (pixel units), converted to cm for the side view
     with the per-visit pixel scale  cm/px = tape body length / silhouette body length.
  3. Frozen DINOv2 ViT-S/14: crop the mask bounding box, resize to 224 x 224, and average the
     patch tokens weighted by the fraction of each 14 x 14 patch covered by the mask.

Outputs
  outputs/features/image_features.npz   embeddings + silhouettes, [animal, visit(1,2), dim]
  outputs/features/image_qc.csv         per-photo QC table
  outputs/features/masks/M{v}/<id>_<view>.png   binary masks (for the manual QC pass)
"""
from __future__ import annotations

import os

from config import OUT_DATA, OUT_FEAT, PROJECT_DIR, VIEWS

os.environ.setdefault("TORCH_HOME", str(PROJECT_DIR / ".cache" / "torch"))   # keep downloads in the folder

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
from torchvision.transforms.functional import to_tensor

COW, ANIMALS = 21, {16, 17, 18, 19, 20, 21, 22, 23, 24, 25}   # COCO ids: bird..giraffe
MASK_DIR = OUT_FEAT / "masks"
CACHE_DIR = OUT_FEAT / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
SIL_NAMES = {
    "Side": ["area_frac", "fill", "aspect_hw", "depth_len_ratio", "depth_cm", "area_cm2"],
    "Upper": ["area_frac", "fill", "aspect_hw", "width_len_ratio"],
    "Front": ["area_frac", "fill", "aspect_hw", "width_height_ratio"],
    "Back": ["area_frac", "fill", "aspect_hw", "width_height_ratio"],
}
torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))


def load_models():
    # Photos are <= 600 x 450 px; run at native resolution instead of upsampling to 800 px.
    seg = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
                                   min_size=450, max_size=600).eval()
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).eval()
    for m in (seg, dino):
        for p in m.parameters():
            p.requires_grad_(False)
    return seg, dino


@torch.no_grad()
def segment(seg, img: Image.Image):
    x = to_tensor(img)
    out = seg([x])[0]
    h, w = x.shape[1:]
    best, best_val, n_large = None, -1.0, 0
    cands = []
    for i in range(len(out["scores"])):
        lab, sc = int(out["labels"][i]), float(out["scores"][i])
        if lab not in ANIMALS or sc < 0.3:
            continue
        m = (out["masks"][i, 0] > 0.5).numpy()
        area = m.mean()
        if area < 0.01:
            continue
        ys, xs = np.nonzero(m)
        cy, cx = ys.mean() / h, xs.mean() / w
        central = 1.0 - min(1.0, np.hypot(cx - 0.5, cy - 0.5) / 0.7071)
        val = sc * area * (0.5 + central) * (1.5 if lab == COW else 1.0)
        cands.append((val, sc, area, lab, m))
    cands.sort(key=lambda c: -c[0])
    if cands:
        best_val, sc, area, lab, best = cands[0]
        n_large = sum(1 for c in cands[1:] if c[2] > 0.3 * area and c[1] > 0.5)
        qc = {"det_score": sc, "det_label": lab, "n_other_large": n_large}
    else:
        qc = {"det_score": 0.0, "det_label": -1, "n_other_large": 0}
    return best, qc


def silhouette(mask: np.ndarray, view: str, tape_body_cm: float) -> dict:
    ys, xs = np.nonzero(mask)
    h_img, w_img = mask.shape
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    bw, bh = x1 - x0, y1 - y0
    area = mask.sum()
    f = {"area_frac": area / mask.size, "fill": area / (bw * bh), "aspect_hw": bh / bw}
    col_h = mask[:, x0:x1].sum(0).astype(float)        # mask height of every column
    row_w = mask[y0:y1, :].sum(1).astype(float)        # mask width of every row
    if view == "Side":
        length_px = bw
        # Torso depth: median column height over the central 30-70 % of the body length,
        # where columns run through the barrel between fore- and hind-legs.
        c = col_h[int(0.3 * bw): int(0.7 * bw) + 1]
        depth_px = float(np.median(c[c > 0])) if np.any(c > 0) else np.nan
        scale = tape_body_cm / length_px                  # cm per pixel for this photo
        f.update({"depth_len_ratio": depth_px / length_px, "depth_cm": depth_px * scale,
                  "area_cm2": area * scale ** 2})
    elif view == "Upper":
        length_px = max(bw, bh)
        widths = (row_w if bh > bw else col_h)          # body axis vertical -> width per row
        widths = widths[widths > 0]
        mid = widths[int(0.3 * len(widths)): int(0.7 * len(widths)) + 1]
        f["width_len_ratio"] = float(np.median(mid)) / length_px
    else:   # Front / Back: max body width in the upper 60 % of the silhouette vs its height
        top = row_w[: int(0.6 * bh) + 1]
        f["width_height_ratio"] = float(top.max()) / bh
    f["touch_borders"] = int(y0 == 0) + int(x0 == 0) + int(y1 == h_img) + int(x1 == w_img)
    return f


@torch.no_grad()
def dino_embed(dino, img: Image.Image, mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    pad_y, pad_x = int(0.05 * h), int(0.05 * w)
    y0, y1 = max(0, ys.min() - pad_y), min(h, ys.max() + 1 + pad_y)
    x0, x1 = max(0, xs.min() - pad_x), min(w, xs.max() + 1 + pad_x)
    crop = to_tensor(img)[:, y0:y1, x0:x1]
    m = torch.from_numpy(mask[y0:y1, x0:x1].astype(np.float32))[None, None]
    x = F.interpolate(crop[None], size=(224, 224), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    x = (x - mean) / std
    tok = dino.forward_features(x)["x_norm_patchtokens"][0]        # 256 x 384
    wgt = F.adaptive_avg_pool2d(F.interpolate(m, size=(224, 224), mode="nearest"), (16, 16)).flatten()
    wgt = wgt / wgt.sum().clamp_min(1e-6)
    return (tok * wgt[:, None]).sum(0).numpy()


def main():
    w = pd.read_csv(OUT_DATA / "wide.csv", dtype={"animal_id": str}).sort_values("animal_id").reset_index(drop=True)
    ids = w.animal_id.tolist()
    seg, dino = load_models()
    visits = [1, 2]
    emb = {v: np.zeros((len(ids), 2, 384), np.float32) for v in VIEWS}
    sil = {v: np.full((len(ids), 2, len(SIL_NAMES[v])), np.nan) for v in VIEWS}
    qc_rows = []
    for vi, visit in enumerate(visits):
        (MASK_DIR / f"M{visit}").mkdir(parents=True, exist_ok=True)
        for ai, aid in enumerate(ids):
            tape = float(w.loc[ai, f"body_length_m{visit}"])
            for view in VIEWS:
                cache = CACHE_DIR / f"M{visit}_{aid}_{view}.npz"
                if cache.exists():           # resumable: photo already processed in an earlier run
                    c = np.load(cache, allow_pickle=True)
                    sil[view][ai, vi] = c["sil"]
                    emb[view][ai, vi] = c["emb"]
                    qc_rows.append(c["qc"].item())
                    continue
                img = Image.open(OUT_DATA / "images" / f"M{visit}" / f"{aid}_{view}.jpg").convert("RGB")
                mask, qc = segment(seg, img)
                fallback = mask is None
                if fallback:   # keep the photo but use a central box; flagged for manual QC
                    mask = np.zeros((img.height, img.width), bool)
                    mask[int(0.1 * img.height): int(0.9 * img.height), int(0.1 * img.width): int(0.9 * img.width)] = True
                Image.fromarray((mask * 255).astype(np.uint8)).save(MASK_DIR / f"M{visit}" / f"{aid}_{view}.png")
                s = silhouette(mask, view, tape)
                sil[view][ai, vi] = [s[k] for k in SIL_NAMES[view]]
                emb[view][ai, vi] = dino_embed(dino, img, mask)
                flags = []
                if fallback:
                    flags.append("no_animal_detected")
                elif qc["det_score"] < 0.7:
                    flags.append("low_score")
                if s["touch_borders"] >= 2:
                    flags.append("truncated")
                if qc["n_other_large"] > 0:
                    flags.append("other_animal_in_frame")
                if s["area_frac"] < 0.05:
                    flags.append("tiny_mask")
                row = {"animal_id": aid, "visit": visit, "view": view, **qc,
                       "area_frac": s["area_frac"], "touch_borders": s["touch_borders"],
                       "fallback_box": fallback, "flags": ";".join(flags), "qc_pass": len(flags) == 0}
                qc_rows.append(row)
                np.savez(cache, sil=sil[view][ai, vi], emb=emb[view][ai, vi], qc=np.array(row, dtype=object))
            if (ai + 1) % 10 == 0:
                print(f"visit {visit}: {ai + 1}/{len(ids)} animals", flush=True)
    qc = pd.DataFrame(qc_rows)
    qc.to_csv(OUT_FEAT / "image_qc.csv", index=False)
    np.savez_compressed(
        OUT_FEAT / "image_features.npz", animal_id=np.array(ids), visits=np.array(visits),
        **{f"emb_{v}": emb[v] for v in VIEWS}, **{f"sil_{v}": sil[v] for v in VIEWS},
        **{f"silnames_{v}": np.array(SIL_NAMES[v]) for v in VIEWS})
    print(qc.groupby(["visit", "view"]).qc_pass.mean().unstack().round(3))
    print("flag counts:", qc.flags.str.split(";").explode().value_counts().to_dict())


if __name__ == "__main__":
    main()
