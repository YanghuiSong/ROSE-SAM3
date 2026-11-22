#!/usr/bin/env python
"""Strict GT-free prompt calibration from a shared prompt pool.

The selector never reads labels and never calls mIoU/AP during calibration.
It uses a small unlabeled image subset, Gaussian perturbation, and the model's
own clean/noisy pseudo maps to select a frozen exp-style prompt file.
"""

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, REPO_ROOT)


DATASETS = {
    "isaid": dict(root=os.environ.get("ISAID_ROOT", "/data/public/iSAID"), img_dir="img_dir/val", cls_file="./configs/cls_iSAID.txt", exp_file="./configs/cls_iSAID_exp.txt", calib_patch_size=None),
    "loveda": dict(root="/data/public/LoveDA", img_dir="img_dir/val", cls_file="./configs/cls_loveda.txt", exp_file="./configs/cls_loveda_exp.txt", calib_patch_size=None),
    "openearthmap": dict(root="/data/public/OpenEarthMap", img_dir="img_dir/val", cls_file="./configs/cls_openearthmap.txt", exp_file="./configs/cls_openearthmap_exp.txt", calib_patch_size=None),
    "potsdam": dict(root="/data/public/Potsdam", img_dir="img_dir/val", cls_file="./configs/cls_potsdam.txt", exp_file="./configs/cls_potsdam_exp.txt", calib_patch_size=None),
    "uavid": dict(root="/data/public/UAVid", img_dir="img_dir/test", cls_file="./configs/cls_uavid.txt", exp_file="./configs/cls_uavid_exp.txt", calib_patch_size=512),
    "udd5": dict(root="/data/public/UDD/UDD5", img_dir="val/src", cls_file="./configs/cls_udd5.txt", exp_file="./configs/cls_udd5_exp.txt", calib_patch_size=512),
    "vaihingen": dict(root="/data/public/Vaihingen", img_dir="img_dir/val", cls_file="./configs/cls_vaihingen.txt", exp_file="./configs/cls_vaihingen_exp.txt", calib_patch_size=None),
    "vdd": dict(root="/data/public/VDD", img_dir="test/src", cls_file="./configs/cls_vdd.txt", exp_file="./configs/cls_vdd_exp.txt", calib_patch_size=512),
}


SEMANTIC_GROUPS = {
    "road": ["road", "street", "asphalt road", "paved road", "traffic lane", "road network"],
    "pavement": ["pavement", "paved surface", "paved area", "paved ground", "sidewalk"],
    "impervious_surface": ["impervious", "sealed surface", "hard ground", "concrete surface"],
    "building": ["building", "roof", "rooftop", "house", "structure"],
    "grass": ["grass", "lawn", "yard", "low vegetation", "ground vegetation", "green ground cover"],
    "vegetation": ["vegetation", "plant cover", "green vegetation", "natural vegetation", "urban greenery"],
    "tree": ["tree", "forest", "woodland", "canopy", "crown", "woody"],
    "car": ["car", "vehicle", "automobile"],
    "clutter": ["clutter", "background", "other", "miscellaneous", "mixed", "scattered", "ambiguous"],
    "bareland": ["bare", "barren", "soil", "wasteland"],
    "agriculture": ["crop", "cropland", "farmland", "agricultural", "cultivated"],
    "ship": ["ship", "vessel", "boat", "harbor ship", "moored ship"],
    "storage_tank": ["storage tank", "store tank", "oil tank", "tank", "cylindrical", "container"],
    "sports_field": [
        "sports field", "baseball diamond", "baseball field", "tennis court",
        "basketball court", "soccer ball field", "sports court", "diamond",
        "stadium",
    ],
    "track_field": ["track", "running track", "athletic track", "track field", "ground track field"],
    "bridge": ["bridge"],
    "large_vehicle": ["large vehicle", "truck", "bus", "heavy vehicle"],
    "small_vehicle": ["small vehicle", "small car", "parked car", "compact vehicle"],
    "helicopter": ["helicopter"],
    "aircraft": ["aircraft", "plane", "airplane"],
    "roundabout": ["roundabout", "traffic circle"],
    "harbor": ["harbor", "port", "dock"],
    "facade": ["facade", "wall", "exterior wall"],
    "roof": ["roof", "rooftop"],
    "water": ["water", "river", "lake", "pond", "swimming pool"],
}


ANCHOR_PROMPTS = {
    "road": ["road", "paved", "connected", "paved surface", "pavement"],
    "impervious_surface": ["road", "paved", "connected", "paved surface", "pavement"],
    "impervious surface": ["road", "paved", "connected", "paved surface", "pavement"],
    "pavement": ["pavement", "paved surface", "paved"],
    "building": ["building", "yellow roof", "roof", "urban roof"],
    "grass": ["grass", "red lawn", "yard", "lawn"],
    "vegetation": ["vegetation", "green vegetation", "plant cover"],
    "low_vegetation": ["grass", "red lawn", "yard", "lawn"],
    "low vegetation": ["grass", "red lawn", "yard", "lawn"],
    "tree": ["tree", "forests", "red tree", "tree canopy"],
    "forest": ["tree", "forests", "red tree", "tree canopy"],
    "car": ["car", "small vehicle", "vehicle object", "vehicle"],
    "vehicle": ["car", "small vehicle", "vehicle object", "vehicle"],
    "clutter": ["clutter", "background"],
    "background": ["clutter", "background"],
    "ship": ["ship", "vessel", "boat", "harbor ship"],
    "storage_tank": ["storage tank", "store tank", "oil tank", "cylindrical tank"],
    "sports_field": ["sports field", "baseball diamond", "tennis court", "basketball court", "soccer ball field", "sports court"],
    "track_field": ["track", "running track", "athletic track", "ground track field"],
    "bridge": ["bridge"],
    "large_vehicle": ["large vehicle", "truck", "bus"],
    "small_vehicle": ["small vehicle", "car", "vehicle"],
    "helicopter": ["helicopter"],
    "aircraft": ["aircraft", "plane"],
    "roundabout": ["roundabout", "traffic circle"],
    "harbor": ["harbor", "port", "dock"],
    "facade": ["facade", "wall"],
    "roof": ["roof", "rooftop"],
    "water": ["water", "swimming pool", "pool"],
    "bareland": ["bareland", "barren", "bare soil"],
    "barren": ["barren", "bareland", "bare soil"],
    "agricultural": ["agricultural", "cropland", "farmland"],
    "agriculture": ["agricultural", "cropland", "farmland"],
    "cropland": ["cropland", "agricultural", "farmland"],
}


ATOMIC_PRIOR = {
    "road": 0.45,
    "paved": 0.40,
    "connected": 0.34,
    "building": 0.45,
    "yellow roof": 0.34,
    "roof": 0.32,
    "grass": 0.45,
    "red lawn": 0.32,
    "yard": 0.32,
    "lawn": 0.25,
    "tree": 0.45,
    "forests": 0.34,
    "red tree": 0.32,
    "car": 0.45,
    "small vehicle": 0.40,
    "vehicle object": 0.26,
    "vehicle": 0.24,
    "clutter": 0.35,
    "background": 0.30,
    "ship": 0.40,
    "vessel": 0.34,
    "boat": 0.30,
    "harbor ship": 0.34,
    "storage tank": 0.38,
    "store tank": 0.34,
    "oil tank": 0.34,
    "bridge": 0.38,
    "roundabout": 0.34,
    "harbor": 0.30,
    "aircraft": 0.38,
    "plane": 0.34,
    "helicopter": 0.38,
    "track": 0.34,
    "court": 0.30,
    "field": 0.24,
    "baseball diamond": 0.34,
    "tennis court": 0.34,
    "basketball court": 0.34,
    "soccer ball field": 0.32,
    "ground track field": 0.34,
    "swimming pool": 0.34,
    "water": 0.42,
    "bareland": 0.36,
    "barren": 0.34,
    "bare soil": 0.30,
    "agricultural": 0.34,
    "cropland": 0.34,
    "farmland": 0.30,
}


PRIORITY_EXPANSIONS = {
    "road": ["paved road", "traffic lane", "asphalt road", "street", "pavement", "paved surface"],
    "pavement": ["pavement", "paved area", "paved surface", "concrete surface", "asphalt surface"],
    "impervious_surface": ["paved road", "traffic lane", "asphalt road", "pavement", "paved surface"],
    "impervious surface": ["paved road", "traffic lane", "asphalt road", "pavement", "paved surface"],
    "building": ["house", "roof structure", "urban roof", "gray roof", "roof surface", "roofed structure", "roof"],
    "roof": ["roof", "roof structure", "urban roof", "gray roof", "roof surface", "roofed structure"],
    "grass": ["grassland", "green field", "short grass", "lawn", "ground vegetation"],
    "low_vegetation": ["grassland", "green field", "short grass", "lawn", "ground vegetation"],
    "low vegetation": ["grassland", "green field", "short grass", "lawn", "ground vegetation"],
    "tree": ["tree canopy", "forest tree", "tree crown", "dense tree canopy", "tree cluster"],
    "forest": ["forest tree", "tree canopy", "woodland", "dense forest", "forest canopy"],
    "car": ["vehicle object", "parked vehicle", "parked car", "small car", "automobile"],
    "vehicle": ["vehicle object", "parked vehicle", "parked car", "small car", "automobile"],
    "clutter": ["background clutter", "miscellaneous object", "scattered small objects", "cluttered ground"],
    "background": ["background clutter", "miscellaneous object", "scattered small objects", "cluttered ground"],
    "water": ["water body", "river", "lake", "swimming pool", "continuous water surface"],
    "bareland": ["bare soil", "exposed earth", "dry bare ground", "wasteland"],
    "agricultural": ["cropland", "farmland", "cultivated field", "agricultural land"],
    "cropland": ["cropland", "farmland", "cultivated field", "agricultural land"],
}


DATASET_PROMPT_PROFILES = {
    # Vaihingen and Potsdam share six ISPRS class names, but their visual
    # distributions differ.  Profiles bias only the candidate shortlist before
    # GT-free scoring; they do not read labels or metrics.
    "vaihingen": {
        "road": ["road", "paved", "connected", "paved road", "traffic lane", "asphalt road", "street"],
        "building": ["building", "yellow roof", "roof", "urban roof"],
        "grass": ["grass", "red lawn", "yard", "lawn"],
        "tree": ["tree", "forests", "red tree", "tree canopy"],
        "car": ["car", "small vehicle", "vehicle object", "compact vehicle"],
        "clutter": ["clutter", "background"],
    },
    "potsdam": {
        "road": ["road", "path", "sidewalk", "asphalt road", "traffic lane", "paved road"],
        "building": ["building", "house", "roof", "building rooftop"],
        "grass": ["grass", "grey grassland", "lawn", "grassland", "green field"],
        "tree": ["tree", "forest tree", "tree canopy", "woodland"],
        "car": ["car", "vehicle", "automobile", "small vehicle"],
        "clutter": ["clutter", "mixed", "scattered", "background clutter"],
    },
}


DATASET_CANONICAL_SCAFFOLDS = {
    "potsdam": [
        ["road", "path", "sidewalk"],
        ["building"],
        ["grass", "grey grassland", "lawn"],
        ["tree"],
        ["car"],
        ["clutter", "mixed", "scattered"],
    ],
}


RISK_PATTERNS = {
    "road surface": 0.35,
    "concrete surface": 0.38,
    "asphalt surface": 0.28,
    "path": 0.25,
    "residential building": 0.28,
    "flat rooftop": 0.30,
    "rectangular building": 0.24,
    "tree canopy": 0.25,
    "tree cluster": 0.22,
    "tall tree": 0.28,
    "natural woodland": 0.34,
    "dense woodland": 0.34,
    "parked car": 0.22,
    "small car": 0.22,
    "scattered": 0.25,
    "shadowed": 0.25,
    "bright": 0.18,
    "dark": 0.18,
    "ambiguous": 0.20,
}


def norm(text):
    return " ".join(str(text).replace("_", " ").strip().split())


def dedupe(items):
    seen, out = set(), []
    for item in items:
        item = norm(item)
        key = item.lower()
        if item and key not in seen:
            out.append(item)
            seen.add(key)
    return out


def parse_rows(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = [norm(x) for x in line.split(",") if norm(x)]
            if parts:
                rows.append(dedupe(parts))
    return rows


def resolve_scaffold_file(info, args):
    if args.scaffold_file:
        return args.scaffold_file, "user_scaffold"
    exp_file = info.get("exp_file")
    if args.scaffold_source == "exp_if_available" and exp_file and os.path.exists(exp_file):
        return exp_file, "domain_lexicon_scaffold"
    return args.seed_file or info["cls_file"], "class_name_scaffold"


def scaffold_looks_generic(dataset, rows):
    if dataset == "potsdam":
        primaries = [norm(row[0]).lower() for row in rows if row]
        generic = {"impervious surface", "impervious_surface", "low vegetation", "low_vegetation"}
        return any(item in generic for item in primaries)
    return False


def resolve_scaffold_rows(dataset, seed_file, scaffold_source):
    rows = parse_rows(seed_file)
    canonical = DATASET_CANONICAL_SCAFFOLDS.get(dataset)
    if canonical and scaffold_looks_generic(dataset, rows):
        print(
            f"Scaffold warning: {seed_file} looks like generic class names for {dataset}; "
            "using dataset canonical domain lexicon instead."
        )
        return [dedupe(row) for row in canonical], "dataset_canonical_scaffold"
    return rows, scaffold_source


def groups_for(text):
    text = norm(text).lower()
    groups = set()
    for group, keys in SEMANTIC_GROUPS.items():
        if any(key in text for key in keys):
            groups.add(group)
    return groups or {text}


def load_prompt_pool(path):
    flat, grouped = [], {}
    if not path or not os.path.exists(path):
        return flat, grouped
    if path.lower().endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            for key, value in data.items():
                if str(key).startswith("_"):
                    continue
                prompts = value.get("prompts", []) if isinstance(value, dict) else value
                prompts = dedupe(prompts if isinstance(prompts, list) else [prompts])
                grouped[norm(key).lower()] = prompts
                flat.extend(prompts)
        return dedupe(flat), grouped

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" in line:
                key, rest = line.split(":", 1)
                prompts = dedupe(x for x in rest.split(",") if x.strip())
                grouped[norm(key).lower()] = prompts
                flat.extend(prompts)
            else:
                flat.extend(x.strip() for x in line.split(",") if x.strip())
    return dedupe(flat), grouped


def lexical_risk(prompt):
    text = norm(prompt).lower()
    return sum(value for pattern, value in RISK_PATTERNS.items() if pattern in text)


def dataset_profile_sequence(dataset, primary):
    profile = DATASET_PROMPT_PROFILES.get(dataset or "", {})
    return dedupe(profile.get(norm(primary).lower(), []))


def pool_rank(prompt, primary, class_groups, dataset=None):
    text = norm(prompt).lower()
    tokens = text.split()
    groups = groups_for(text)
    score = ATOMIC_PRIOR.get(text, 0.0)
    score += 0.12 * len(groups & set(class_groups))
    if text == norm(primary).lower():
        score += 0.35
    if text in {p.lower() for p in anchor_sequence(primary, class_groups)}:
        score += 0.30
    if text in {p.lower() for p in dataset_profile_sequence(dataset, primary)}:
        score += 0.42
    if len(tokens) == 1:
        score += 0.25
    elif len(tokens) == 2:
        score += 0.10
    else:
        score -= 0.12 * (len(tokens) - 2)
    score -= lexical_risk(text)
    return float(score)


def priority_sequence(primary, class_groups):
    seq = []
    key = norm(primary).lower()
    seq.extend(PRIORITY_EXPANSIONS.get(key, []))
    for group in class_groups:
        seq.extend(PRIORITY_EXPANSIONS.get(group, []))
    return dedupe(seq)


def anchor_sequence(primary, class_groups):
    key = norm(primary).lower()
    seq = [primary]
    seq.extend(ANCHOR_PROMPTS.get(key, []))
    for group in class_groups:
        seq.extend(ANCHOR_PROMPTS.get(group, []))
    return dedupe(seq or [primary])


def limit_candidate_pool(pool, original, primary, class_groups, max_candidates, dataset=None):
    if max_candidates <= 0 or len(pool) <= max_candidates:
        return pool
    front = []
    front.extend(original)
    front.extend(dataset_profile_sequence(dataset, primary))
    front.extend(anchor_sequence(primary, class_groups))
    front.extend(priority_sequence(primary, class_groups))
    front = [p for p in dedupe(front) if p in pool]
    remaining = [p for p in pool if p not in set(front)]
    budget = max(max_candidates, len(original))
    return dedupe(front + remaining)[:budget]


def prompt_allowed(prompt, primary):
    text = norm(prompt).lower()
    key = norm(primary).lower()
    if key in {"car", "vehicle", "small vehicle"} and any(x in text for x in ("large vehicle", "truck", "bus")):
        return False
    return True


def build_candidates(seed_rows, pool_file, max_candidates, dataset=None):
    flat_pool, grouped_pool = load_prompt_pool(pool_file)
    candidates = []
    dataset_primaries = {norm(row[0]).lower() for row in seed_rows if row}
    for row in seed_rows:
        original = dedupe(row)
        primary = norm(original[0])
        class_groups = set()
        for item in original:
            class_groups.update(groups_for(item))
        # ISPRS-style six-class setups use "road" as the impervious-surface
        # proxy. Multi-class datasets such as OpenEarthMap keep road and
        # pavement separate, so this alias must be dataset-context aware.
        if primary.lower() == "road" and "pavement" not in dataset_primaries:
            class_groups.add("pavement")
            class_groups.add("impervious_surface")
        if primary.lower() in {"impervious_surface", "impervious surface"}:
            class_groups.add("road")
            class_groups.add("pavement")
        pool = list(original)
        pool.extend(dataset_profile_sequence(dataset, primary))
        pool.extend(anchor_sequence(primary, class_groups))
        for key, prompts in grouped_pool.items():
            if key == primary.lower() or groups_for(key) & class_groups:
                pool.extend(prompts)
        for prompt in flat_pool:
            if groups_for(prompt) & class_groups:
                pool.append(prompt)
        pool = [p for p in dedupe(pool) if prompt_allowed(p, primary)]
        pool = sorted(
            pool,
            key=lambda p: (pool_rank(p, primary, class_groups, dataset), -len(norm(p).split()), norm(p).lower()),
            reverse=True,
        )
        pool = limit_candidate_pool(pool, original, primary, class_groups, max_candidates, dataset)
        candidates.append(dict(primary=primary, original=original, groups=sorted(class_groups), prompts=pool))
    return candidates


def write_dataset_pool(path, dataset, seed_file, source_pool_file, candidates):
    if not path:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "_metadata": {
            "dataset": dataset,
            "seed_file": seed_file,
            "source_pool_file": source_pool_file,
            "source_pool_sha256": file_sha256(source_pool_file),
            "construction": (
                "Dataset-conditioned MLLM prompt pool: class names define "
                "semantic routes; only routed candidates enter GT-free scoring."
            ),
        }
    }
    for cand in candidates:
        payload[cand["primary"]] = {
            "semantic_groups": cand["groups"],
            "prompts": cand["prompts"],
        }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def sample_images(info, percent, max_images, seed):
    img_root = os.path.join(info["root"], info["img_dir"])
    if not os.path.isdir(img_root):
        root = info["root"]
        common = [
            "img_dir/val",
            "img_dir/test",
            "val/src",
            "test/src",
            "val/images",
            "test/images",
        ]
        existing = [path for path in common if os.path.isdir(os.path.join(root, path))]
        hint = f" Existing candidates under {root}: {existing}" if existing else ""
        raise FileNotFoundError(f"Image directory not found: {img_root}.{hint}")
    names = sorted(
        name for name in os.listdir(img_root)
        if name.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff"))
    )
    if not names:
        raise RuntimeError(f"No images found in {img_root}")
    rng = random.Random(seed)
    count = min(max_images, len(names), max(1, int(np.ceil(len(names) * percent / 100.0))))
    return [os.path.join(img_root, name) for name in rng.sample(names, count)]


def split_calibration_indices(count, seed, val_ratio):
    indices = list(range(count))
    rng = random.Random(seed)
    rng.shuffle(indices)
    if count <= 1 or val_ratio <= 0:
        return indices, []
    val_count = max(1, int(round(count * val_ratio)))
    val_count = min(val_count, count - 1)
    return indices[val_count:], indices[:val_count]


def add_gaussian_noise(image, std, seed):
    rng = np.random.default_rng(seed)
    arr = np.asarray(image).astype(np.float32)
    noisy = np.clip(arr + rng.normal(0.0, std, size=arr.shape), 0, 255)
    return Image.fromarray(noisy.astype(np.uint8))


def _patch_score(image):
    arr = np.asarray(image).astype(np.float32)
    if arr.size == 0:
        return 0.0
    gray = arr.mean(axis=2)
    texture = float(gray.std() / 64.0)
    color = float(arr.reshape(-1, arr.shape[-1]).std(axis=0).mean() / 64.0)
    return texture + 0.5 * color


def calibration_patches(image, patch_size, patches_per_image, seed):
    """Build unlabeled calibration crops for large aerial frames.

    Full-image scoring on UAVid/UDD5/VDD can exceed memory.  A single random
    crop is cheap but unstable, so patch datasets use several deterministic,
    texture-ranked crops with spatial diversity.  This remains GT-free: only
    raw RGB statistics choose the crops.
    """
    if not patch_size:
        return [(image, "full")]
    width, height = image.size
    if width <= patch_size and height <= patch_size:
        return [(image, "full")]
    crop_w = min(width, patch_size)
    crop_h = min(height, patch_size)
    patches_per_image = max(1, int(patches_per_image))
    rng = random.Random(seed)
    max_left = max(0, width - crop_w)
    max_top = max(0, height - crop_h)
    anchors = [
        (0, 0),
        (max_left, 0),
        (0, max_top),
        (max_left, max_top),
        (max_left // 2, max_top // 2),
    ]
    for _ in range(max(8, patches_per_image * 4)):
        anchors.append((
            0 if max_left == 0 else rng.randint(0, max_left),
            0 if max_top == 0 else rng.randint(0, max_top),
        ))

    candidates = []
    seen = set()
    for left, top in anchors:
        key = (left, top)
        if key in seen:
            continue
        seen.add(key)
        crop = image.crop((left, top, left + crop_w, top + crop_h))
        candidates.append((_patch_score(crop), left, top, crop))
    candidates.sort(reverse=True, key=lambda item: item[0])

    selected = []
    min_dist = 0.35 * max(crop_w, crop_h)
    for _, left, top, crop in candidates:
        if all(((left - x) ** 2 + (top - y) ** 2) ** 0.5 >= min_dist for x, y, _ in selected):
            selected.append((left, top, crop))
        if len(selected) >= patches_per_image:
            break
    for _, left, top, crop in candidates:
        if len(selected) >= patches_per_image:
            break
        if all((left, top) != (x, y) for x, y, _ in selected):
            selected.append((left, top, crop))
    return [(crop, f"patch@{left},{top}") for left, top, crop in selected]


def make_prompt_bank(processor, prompts_by_class, device, dtype):
    from core.prompt_bank import PromptBank

    tmp = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8")
    try:
        for row in prompts_by_class:
            tmp.write(",".join(p.replace(",", " ") for p in row) + "\n")
        tmp.close()
        return PromptBank(
            processor=processor,
            classname_path=tmp.name,
            device=device,
            cache_text_embeddings=True,
            enable_expanded_prompt=False,
            inference_dtype=dtype,
        )
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


def build_engine(processor, prompt_bank, args, device):
    from core.grounding_execution_engine import GroundingExecutionEngine

    return GroundingExecutionEngine(
        processor=processor,
        prompt_bank=prompt_bank,
        device=device,
        prompt_batch_size=args.prompt_batch_size,
        image_batch_size=1,
        slot_batch_size=0,
        auto_tune_slot_batch=False,
        execution_mode="per_image",
        group_images_by_size=True,
        shared_image_encoder_batch=True,
        confidence_threshold=args.confidence_threshold,
        use_sem_seg=True,
        use_presence_score=True,
        use_transformer_decoder=True,
        inference_dtype=args.inference_dtype,
        image_encoder_dtype=args.image_encoder_dtype,
        mask_query_chunk_size=32,
        slot_chunk_size=4,
        max_cross_image_slots=15,
        max_mask_tensor_mb=1024,
        mask_decoder_queries=200,
        mask_decoder_resolution=288,
    )


def pgrf_fuse(outputs, eps=1e-4):
    semantic = outputs["semantic_logits"]
    fused = outputs["fused_logits"]
    presence = outputs["presence_scores"]
    instance_max = outputs["max_instance_scores"]
    agreement = 1.0 - (semantic - fused).abs()
    gate = (presence.view(-1, 1, 1) * instance_max.view(-1, 1, 1) * agreement.clamp(0, 1)).clamp(0, 1)
    return (semantic + gate * (fused - semantic).clamp_min(0)).clamp(eps, 1 - eps)


def infer_maps(engine, image, count, device):
    query_indices = torch.arange(count, device=device, dtype=torch.long)
    with torch.no_grad():
        outputs = engine._infer_single_image(image, query_indices=query_indices, return_components=True)
    return pgrf_fuse(outputs).float()


def mask_iou(a, b):
    union = (a | b).sum().float()
    if union.item() <= 0:
        return 0.0
    return float(((a & b).sum().float() / union).item())


def score_prompts(clean_maps, noisy_maps, prompt_to_class, prompts, candidates, args):
    prompt_count = len(prompts)
    records = [[] for _ in range(prompt_count)]
    for clean, noisy in zip(clean_maps, noisy_maps):
        masks = clean >= args.threshold
        noisy_masks = noisy >= args.threshold
        for idx in range(prompt_count):
            cls = prompt_to_class[idx]
            same = [i for i, c in enumerate(prompt_to_class) if c == cls and i != idx]
            other = [i for i, c in enumerate(prompt_to_class) if c != cls]
            mask = masks[idx]
            area = float(mask.float().mean().item())
            conf = float(clean[idx][mask].mean().item()) if mask.any() else float(clean[idx].mean().item())
            stability = mask_iou(mask, noisy_masks[idx])
            if other:
                other_idx = torch.tensor(other, dtype=torch.long, device=clean.device)
                other_prob = clean.index_select(0, other_idx).max(dim=0).values
                other_mask = masks.index_select(0, other_idx).any(dim=0)
                conflict = float((mask & other_mask).sum().float().item() / mask.sum().float().clamp_min(1).item())
                unique = float((clean[idx] - other_prob).clamp_min(0)[mask].mean().item()) if mask.any() else 0.0
            else:
                conflict, unique = 0.0, conf
            if same:
                same_idx = torch.tensor(same, dtype=torch.long, device=clean.device)
                same_prob = clean.index_select(0, same_idx).max(dim=0).values
                complement = float((clean[idx] - same_prob).clamp_min(0)[mask].mean().item()) if mask.any() else conf
            else:
                complement = conf
            records[idx].append(dict(area=area, confidence=conf, stability=stability, conflict=conflict, uniqueness=unique, complement=complement))

    summaries = []
    for idx, items in enumerate(records):
        mean = {key: float(np.mean([x[key] for x in items])) for key in items[0]}
        area_std = float(np.std([x["area"] for x in items]))
        cls = prompt_to_class[idx]
        prompt = prompts[idx]
        image_score = (
            0.35 * mean["stability"]
            + 0.20 * mean["confidence"]
            + 0.25 * mean["uniqueness"]
            + 0.10 * mean["complement"]
            - 0.30 * mean["conflict"]
            - 0.12 * area_std
        )
        rank = image_score + pool_rank(prompt, candidates[cls]["primary"], candidates[cls]["groups"])
        summaries.append({**mean, "area_std": area_std, "image_score": image_score, "rank": float(rank), "risk": lexical_risk(prompt)})
    return summaries


def aggregate(maps, selected, num_classes):
    h, w = maps.shape[-2:]
    class_maps = maps.new_zeros((num_classes, h, w))
    for cls in range(num_classes):
        indices = selected.get(cls, [])
        if indices:
            idx = torch.tensor(indices, dtype=torch.long, device=maps.device)
            class_maps[cls] = maps.index_select(0, idx).max(dim=0).values
    return class_maps


def pseudo_metrics(clean_maps, noisy_maps, selected, num_classes, args):
    ious, margins, balances = [[] for _ in range(num_classes)], [], []
    for clean, noisy in zip(clean_maps, noisy_maps):
        clean_cls = aggregate(clean, selected, num_classes)
        noisy_cls = aggregate(noisy, selected, num_classes)
        clean_prob, clean_pred = clean_cls.max(dim=0)
        noisy_prob, noisy_pred = noisy_cls.max(dim=0)
        confident = clean_prob >= args.prob_thd
        top2 = torch.topk(clean_cls, k=min(2, num_classes), dim=0).values
        if top2.shape[0] > 1 and confident.any():
            margins.append(float((top2[0] - top2[1]).clamp_min(0)[confident].mean().item()))
        areas = []
        for cls in range(num_classes):
            clean_mask = (clean_pred == cls) & confident
            noisy_mask = (noisy_pred == cls) & (noisy_prob >= args.prob_thd)
            union = (clean_mask | noisy_mask).sum().float()
            if union.item() > 0:
                ious[cls].append(float(((clean_mask & noisy_mask).sum().float() / union).item()))
            areas.append(float(clean_mask.float().mean().item()))
        active = sum(a > args.min_class_area for a in areas)
        balances.append(active / max(1, num_classes))

    cls_iou = [float(np.mean(v)) if v else 0.0 for v in ious]
    lower = float(np.mean(sorted(cls_iou)[: max(1, len(cls_iou) // 3)]))
    return dict(
        objective=0.55 * float(np.mean(cls_iou)) + 0.25 * lower + 0.10 * float(np.mean(margins) if margins else 0) + 0.10 * float(np.mean(balances)),
        pseudo_iou=cls_iou,
        lower_tail=lower,
        margin=float(np.mean(margins) if margins else 0),
    )


def build_teacher_cache(clean_maps, teacher, num_classes, args):
    cache = []
    for clean in clean_maps:
        maps = aggregate(clean, teacher, num_classes)
        prob, pred = maps.max(dim=0)
        areas = [
            float(((pred == cls) & (prob >= args.prob_thd)).float().mean().item())
            for cls in range(num_classes)
        ]
        cache.append(dict(maps=maps, prob=prob, pred=pred, areas=areas))
    return cache


def guard_ok(clean_maps, teacher_cache, trial, num_classes, args):
    keeps, area_deltas = [], []
    for clean, base_item in zip(clean_maps, teacher_cache):
        new = aggregate(clean, trial, num_classes)
        base_prob, base_pred = base_item["prob"], base_item["pred"]
        new_prob, new_pred = new.max(dim=0)
        confident = base_prob >= args.guard_confidence
        if confident.any():
            keeps.append(float((base_pred[confident] == new_pred[confident]).float().mean().item()))
        for cls in range(num_classes):
            base_area = base_item["areas"][cls]
            new_area = float(((new_pred == cls) & (new_prob >= args.prob_thd)).float().mean().item())
            area_deltas.append(new_area - base_area)
    keep = float(np.mean(keeps)) if keeps else 1.0
    min_delta = float(np.min(area_deltas)) if area_deltas else 0.0
    max_delta = float(np.max(area_deltas)) if area_deltas else 0.0
    return keep >= args.guard_min_keep and min_delta >= -args.guard_max_drop and max_delta <= args.guard_max_growth


def select_anchor_scaffold(candidates, prompts, prompt_to_class, summaries, args):
    selected, protected = {}, set()
    for cls, cand in enumerate(candidates):
        selected[cls] = []
        class_indices = [i for i, c in enumerate(prompt_to_class) if c == cls]
        by_name = {norm(prompts[i]).lower(): i for i in class_indices}

        seed_row = [norm(p).lower() for p in cand.get("original", [])]
        if args.max_scaffold_prompts_per_class > 0:
            seed_row = seed_row[: args.max_scaffold_prompts_per_class]
        if seed_row:
            for name in seed_row:
                if name in by_name and by_name[name] not in protected:
                    selected[cls].append(by_name[name])
                    protected.add(by_name[name])
        if not selected[cls]:
            wanted = [p.lower() for p in anchor_sequence(cand["primary"], cand["groups"])]
            for name in wanted:
                if name in by_name and by_name[name] not in protected:
                    selected[cls].append(by_name[name])
                    protected.add(by_name[name])
                if len(selected[cls]) >= max(1, args.anchor_prompts_per_class):
                    break
        if not selected[cls]:
            ranked = sorted(class_indices, key=lambda i: summaries[i]["rank"], reverse=True)
            selected[cls] = ranked[:1]
            protected.update(selected[cls])
    return selected, protected


def dilate_mask(mask, radius):
    if radius <= 0:
        return mask
    kernel = 2 * radius + 1
    pooled = F.max_pool2d(mask.float().view(1, 1, *mask.shape), kernel_size=kernel, stride=1, padding=radius)
    return pooled[0, 0] > 0


def candidate_bundle_ok(clean_maps, noisy_maps, teacher_cache, selected, cls, bundle, summaries, candidates, args):
    items = [summaries[idx] for idx in bundle]
    if any(item["stability"] < args.add_min_stability for item in items):
        return False, "unstable"
    if any(item["risk"] > args.max_add_risk for item in items):
        return False, "lexical_risk"

    support_terms, steal_terms, novelty_terms = [], [], []
    confidence_terms, weak_terms, diversity_terms = [], [], []
    boundary_terms, boundary_precision_terms, stability_terms = [], [], []
    per_image_action = []
    num_classes = len(selected)
    for clean, noisy, base_item in zip(clean_maps, noisy_maps, teacher_cache):
        cand_mask = torch.zeros_like(clean[0], dtype=torch.bool)
        noisy_mask_union = torch.zeros_like(clean[0], dtype=torch.bool)
        for idx in bundle:
            cand_mask |= clean[idx] >= args.threshold
            noisy_mask_union |= noisy[idx] >= args.threshold
        if not cand_mask.any():
            support_terms.append(0.0)
            steal_terms.append(0.0)
            novelty_terms.append(0.0)
            confidence_terms.append(0.0)
            weak_terms.append(0.0)
            diversity_terms.append(0.0)
            boundary_terms.append(0.0)
            boundary_precision_terms.append(0.0)
            stability_terms.append(0.0)
            per_image_action.append(0.0)
            continue

        stability_terms.append(mask_iou(cand_mask, noisy_mask_union))
        teacher_maps = base_item["maps"]
        teacher_prob, teacher_pred = base_item["prob"], base_item["pred"]
        teacher_conf = teacher_prob >= args.guard_confidence
        teacher_cls = teacher_maps[cls]
        same_mask = teacher_cls >= args.threshold
        strong_same = teacher_cls >= args.boundary_anchor_threshold
        near_same = dilate_mask(strong_same, args.boundary_radius)
        boundary_gap = near_same & (teacher_cls >= args.boundary_min_prob) & (teacher_cls < args.threshold)

        supported = cand_mask & (same_mask | ((teacher_pred == cls) & teacher_conf))
        stolen = cand_mask & (teacher_pred != cls) & teacher_conf
        novel = cand_mask & ~same_mask
        weak_same = cand_mask & (teacher_pred == cls) & (teacher_cls >= args.prob_thd) & (teacher_cls < args.guard_confidence)
        boundary_hit = cand_mask & boundary_gap

        denom = cand_mask.sum().float().clamp_min(1)
        support_terms.append(float((supported.sum().float() / denom).item()))
        steal_terms.append(float((stolen.sum().float() / denom).item()))
        novelty_terms.append(float(novel.float().mean().item()))
        gain = torch.zeros_like(teacher_cls)
        for idx in bundle:
            gain = torch.maximum(gain, (clean[idx] - teacher_cls).clamp_min(0))
        confidence_terms.append(float(gain[cand_mask].mean().item()))
        weak_terms.append(float((weak_same.sum().float() / denom).item()))
        diversity_terms.append(float((cand_mask & ~(teacher_cls >= args.threshold)).float().mean().item()))
        boundary_terms.append(float(boundary_hit.float().mean().item()))
        boundary_precision_terms.append(float((boundary_hit.sum().float() / denom).item()))
        image_boundary_score = min(1.0, float(boundary_hit.float().mean().item()) / max(args.boundary_target_area, 1e-6))
        image_action = (
            0.35 * image_boundary_score
            + 0.25 * float((weak_same.sum().float() / denom).item())
            + 0.25 * float(gain[cand_mask].mean().item())
            + 0.15 * float((cand_mask & ~(teacher_cls >= args.threshold)).float().mean().item())
        )
        per_image_action.append(image_action)

    support = float(np.mean(support_terms)) if support_terms else 0.0
    steal = float(np.mean(steal_terms)) if steal_terms else 1.0
    novelty = float(np.mean(novelty_terms)) if novelty_terms else 0.0
    confidence_gain = float(np.mean(confidence_terms)) if confidence_terms else 0.0
    weak_gain = float(np.mean(weak_terms)) if weak_terms else 0.0
    diversity = float(np.mean(diversity_terms)) if diversity_terms else 0.0
    boundary_gain = float(np.mean(boundary_terms)) if boundary_terms else 0.0
    boundary_precision = float(np.mean(boundary_precision_terms)) if boundary_precision_terms else 0.0
    stability = float(np.mean(stability_terms)) if stability_terms else 0.0
    boundary_score = min(1.0, boundary_gain / max(args.boundary_target_area, 1e-6))
    class_name = norm(candidates[cls]["primary"]).lower()
    if class_name in {"road", "impervious_surface", "impervious surface", "building", "tree", "car", "vehicle"}:
        conflict_weight = args.semantic_conflict_weight
    else:
        conflict_weight = args.generic_conflict_weight
    conflict_penalty = conflict_weight * max(item["conflict"] for item in items)
    action_gain = (
        0.35 * boundary_score
        + 0.25 * weak_gain
        + 0.25 * confidence_gain
        + 0.15 * diversity
    )
    action_consensus = float(np.mean([v >= args.min_image_action_gain for v in per_image_action])) if per_image_action else 0.0
    action_std = float(np.std(per_image_action)) if per_image_action else 0.0
    utility = (
        0.24 * stability
        + 0.16 * support
        + 0.16 * confidence_gain
        + 0.12 * weak_gain
        + 0.10 * diversity
        + 0.16 * boundary_score
        + 0.08 * boundary_precision
        + 0.04 * novelty
        - 0.28 * steal
        - conflict_penalty
        - 0.12 * max(item["risk"] for item in items)
    )
    if stability < args.add_min_stability:
        return False, "teacher_unstable"
    if support < args.add_min_teacher_support:
        return False, "weak_teacher_support"
    if steal > args.add_max_teacher_steal:
        return False, "teacher_steal"
    if novelty > args.add_max_novel_area:
        return False, "novel_area_too_large"
    if action_gain < args.add_min_action_gain:
        return False, "low_action_gain"
    if action_consensus < args.min_action_consensus:
        return False, "low_action_consensus"
    if action_std > args.max_action_std:
        return False, "high_action_variance"
    if utility < args.add_min_utility:
        return False, "low_prompt_utility"
    return True, dict(
        support=support,
        steal=steal,
        novel_area=novelty,
        stability=stability,
        confidence_gain=confidence_gain,
        weak_gain=weak_gain,
        diversity=diversity,
        boundary_gain=boundary_gain,
        boundary_precision=boundary_precision,
        action_gain=action_gain,
        action_consensus=action_consensus,
        action_std=action_std,
        conflict_penalty=conflict_penalty,
        utility=float(utility),
        bundle=list(bundle),
    )


def combo_search(clean_maps, noisy_maps, val_clean_maps, val_noisy_maps, selected, protected, prompts, prompt_to_class, summaries, candidates, args):
    num_classes = len(candidates)
    teacher = {k: list(v) for k, v in selected.items()}
    teacher_cache = build_teacher_cache(clean_maps, teacher, num_classes, args)
    best = pseudo_metrics(clean_maps, noisy_maps, selected, num_classes, args)["objective"]
    best_selected = {k: list(v) for k, v in selected.items()}
    best_objective = best
    val_teacher_objective = None
    if val_clean_maps:
        val_teacher_objective = pseudo_metrics(val_clean_maps, val_noisy_maps, selected, num_classes, args)["objective"]
    history = [dict(action="initial_anchor_scaffold", objective=best)]
    added_total = 0
    added_per_class = {cls: 0 for cls in range(num_classes)}

    for round_idx in range(args.search_rounds):
        if args.max_added_prompts > 0 and added_total >= args.max_added_prompts:
            print(f"  search stopped; reached max_added_prompts={args.max_added_prompts}")
            break
        best_trial = None
        best_rejected = None
        for cls in range(num_classes):
            current = list(selected.get(cls, []))
            current_set = set(current)
            if args.max_added_prompts_per_class > 0 and added_per_class[cls] >= args.max_added_prompts_per_class:
                continue
            class_indices = [i for i, c in enumerate(prompt_to_class) if c == cls]
            ranked_add = sorted(
                [i for i in class_indices if i not in current_set],
                key=lambda i: summaries[i]["rank"],
                reverse=True,
            )[: args.beam_size]

            moves = []
            if len(current) < args.max_prompts_per_class:
                class_budget = args.max_added_prompts_per_class - added_per_class[cls] if args.max_added_prompts_per_class > 0 else args.bundle_size
                total_budget = args.max_added_prompts - added_total if args.max_added_prompts > 0 else args.bundle_size
                max_bundle = min(args.bundle_size, args.max_prompts_per_class - len(current), len(ranked_add), class_budget, total_budget)
                for size in range(1, max_bundle + 1):
                    for bundle in combinations(ranked_add[: args.bundle_beam_size], size):
                        moves.append(("add", None, bundle))
            if args.allow_prompt_mutation and len(current) > args.min_prompts_per_class:
                removable = [
                    i for i in current
                    if i not in protected or args.allow_anchor_mutation
                ]
                moves.extend(("remove", i, None) for i in removable)
                for remove_idx in current:
                    if remove_idx in protected and not args.allow_anchor_mutation:
                        continue
                    for add_idx in ranked_add[: args.swap_beam_size]:
                        moves.append(("swap", remove_idx, (add_idx,)))

            for action, remove_idx, add_idx in moves:
                trial = {k: list(v) for k, v in selected.items()}
                if action in {"remove", "swap"}:
                    trial[cls] = [i for i in trial[cls] if i != remove_idx]
                add_stats = {}
                add_rejected_by_utility = False
                if action in {"add", "swap"}:
                    bundle = tuple(add_idx)
                    ok, reason = candidate_bundle_ok(clean_maps, noisy_maps, teacher_cache, selected, cls, bundle, summaries, candidates, args)
                    if not ok:
                        if not args.allow_objective_rescue:
                            if best_rejected is None:
                                best_rejected = dict(cls=cls, prompt=" + ".join(prompts[i] for i in bundle), reason=reason)
                            continue
                        add_rejected_by_utility = True
                        add_stats = dict(utility=0.0, rescue_from=reason, bundle=list(bundle))
                    else:
                        add_stats = reason
                    trial[cls].extend(i for i in bundle if i not in trial[cls])
                if len(trial[cls]) < args.min_prompts_per_class:
                    continue
                if not guard_ok(clean_maps, teacher_cache, trial, num_classes, args):
                    if best_rejected is None and action in {"add", "swap"}:
                        best_rejected = dict(cls=cls, prompt=" + ".join(prompts[i] for i in add_idx), reason="teacher_guard")
                    continue
                metric = pseudo_metrics(clean_maps, noisy_maps, trial, num_classes, args)
                val_metric = None
                if val_clean_maps:
                    val_metric = pseudo_metrics(val_clean_maps, val_noisy_maps, trial, num_classes, args)
                    val_delta = val_metric["objective"] - val_teacher_objective
                    if val_delta < -args.val_max_drop:
                        if best_rejected is None and action in {"add", "swap"}:
                            best_rejected = dict(
                                cls=cls,
                                prompt=" + ".join(prompts[i] for i in add_idx),
                                reason=f"val_drop={val_delta:.4f}",
                            )
                        continue
                delta = metric["objective"] - best
                utility = add_stats.get("utility", 0.0)
                accepts_additive_gain = action == "add" and utility >= args.add_accept_utility and delta >= -args.max_negative_pseudo_delta
                accepts_mutation_gain = action in {"remove", "swap"} and delta >= args.mutation_min_delta
                accepts_objective_rescue = (
                    args.allow_objective_rescue
                    and action in {"add", "swap"}
                    and add_rejected_by_utility
                    and delta >= args.objective_rescue_min_delta
                    and (val_metric is None or val_metric["objective"] - val_teacher_objective >= -args.objective_rescue_val_max_drop)
                )
                if delta < args.min_delta and not accepts_additive_gain and not accepts_mutation_gain and not accepts_objective_rescue:
                    if best_rejected is None and action in {"add", "swap"}:
                        best_rejected = dict(
                            cls=cls,
                            prompt=" + ".join(prompts[i] for i in add_idx),
                            reason=f"delta={delta:.4f}, utility={utility:.4f}",
                        )
                    elif best_rejected is None and action == "remove":
                        best_rejected = dict(
                            cls=cls,
                            prompt=prompts[remove_idx],
                            reason=f"remove_delta={delta:.4f}",
                        )
                    continue
                if val_metric is not None:
                    accept_score = (
                        (1.0 - args.val_weight) * metric["objective"]
                        + args.val_weight * val_metric["objective"]
                        + args.add_utility_weight * utility
                    )
                else:
                    accept_score = metric["objective"] + args.add_utility_weight * utility
                if best_trial is None or accept_score > best_trial["accept_score"]:
                    best_trial = dict(
                        action=action,
                        cls=cls,
                        remove_idx=remove_idx,
                        add_idx=add_idx,
                        selected=trial,
                        objective=metric["objective"],
                        accept_score=accept_score,
                        delta=delta,
                        metric=metric,
                        val_metric=val_metric,
                        add_stats=add_stats,
                    )

        if best_trial is None:
            if best_rejected:
                print(
                    "  search stopped; best rejected "
                    f"[{candidates[best_rejected['cls']]['primary']}] "
                    f"'{best_rejected['prompt']}': {best_rejected['reason']}"
                )
            break
        selected = best_trial["selected"]
        cls = best_trial["cls"]
        if best_trial["action"] in {"add", "swap"}:
            added_count = len(best_trial["add_idx"])
            added_total += added_count
            added_per_class[cls] += added_count
        if best_trial["objective"] > best_objective + 1e-8:
            best_objective = best_trial["objective"]
            best_selected = {k: list(v) for k, v in best_trial["selected"].items()}
        best = max(best, best_trial["objective"])
        if best_trial["action"] == "add":
            desc = f"add [{candidates[cls]['primary']}] '" + " + ".join(prompts[i] for i in best_trial["add_idx"]) + "'"
        elif best_trial["action"] == "remove":
            desc = f"remove [{candidates[cls]['primary']}] '{prompts[best_trial['remove_idx']]}'"
        else:
            desc = f"swap [{candidates[cls]['primary']}] '{prompts[best_trial['remove_idx']]}' -> '" + " + ".join(prompts[i] for i in best_trial["add_idx"]) + "'"
        utility = best_trial.get("add_stats", {}).get("utility", 0.0)
        print(
            f"  search round {round_idx + 1}: {desc}; "
            f"objective={best_trial['objective']:.4f}, delta={best_trial['delta']:.4f}, utility={utility:.4f}"
        )
        history.append({**best_trial, "action": desc})
    if best_selected != selected:
        print(
            "  restore best objective prompt set: "
            f"final objective={pseudo_metrics(clean_maps, noisy_maps, selected, num_classes, args)['objective']:.4f}, "
            f"best objective={best_objective:.4f}"
        )
        history.append(dict(action="restore_best_objective_prompt_set", objective=best_objective))
    return best_selected, history


def best_history_utility(history):
    values = []
    for item in history:
        stats = item.get("add_stats")
        if isinstance(stats, dict) and "utility" in stats:
            values.append(float(stats["utility"]))
    return max(values) if values else 0.0


def promotion_gate(clean_maps, noisy_maps, anchor_selected, selected, patch_mode, history, args):
    if selected == anchor_selected:
        return True, dict(reason="unchanged")
    enough_patch_evidence = len(clean_maps) >= args.min_patch_promotion_samples
    if patch_mode and not args.allow_patch_promotion and not (args.auto_patch_promotion and enough_patch_evidence):
        return False, dict(reason="patch_calibration_not_promoted")

    num_classes = len(anchor_selected)
    base = pseudo_metrics(clean_maps, noisy_maps, anchor_selected, num_classes, args)
    trial = pseudo_metrics(clean_maps, noisy_maps, selected, num_classes, args)
    objective_delta = trial["objective"] - base["objective"]
    lower_delta = trial["lower_tail"] - base["lower_tail"]
    margin_delta = trial["margin"] - base["margin"]
    eps = args.promote_compare_eps
    strong_ok = (
        objective_delta >= args.promote_min_objective_delta - eps
        and lower_delta >= -args.promote_max_lower_drop - eps
        and margin_delta >= -args.promote_max_margin_drop - eps
    )
    objective_override_ok = (
        objective_delta >= args.promote_objective_override_delta - eps
        and lower_delta >= args.promote_objective_override_lower_delta - eps
        and margin_delta >= -args.promote_objective_override_max_margin_drop - eps
    )
    utility = best_history_utility(history)
    utility_ok = (
        objective_delta >= -args.promote_max_objective_drop - eps
        and lower_delta >= -args.promote_max_lower_drop - eps
        and margin_delta >= -args.promote_max_margin_drop - eps
        and utility >= args.promote_min_search_utility
    )
    if patch_mode and not args.allow_patch_promotion:
        # Patch evidence is a proxy for large-frame behaviour.  Promote only
        # when the unlabeled objective itself improves on the multi-patch set;
        # utility-only promotion is reserved for full-image calibration.
        ok = strong_ok or objective_override_ok
        reason = (
            "accepted_patch_strong"
            if strong_ok
            else ("accepted_patch_objective_override" if objective_override_ok else "patch_promotion_gate_reject")
        )
    else:
        ok = strong_ok or objective_override_ok or utility_ok
        reason = (
            "accepted_strong"
            if strong_ok
            else (
                "accepted_objective_override"
                if objective_override_ok
                else ("accepted_utility" if utility_ok else "promotion_gate_reject")
            )
        )
    return ok, dict(
        reason=reason,
        objective_delta=objective_delta,
        lower_delta=lower_delta,
        margin_delta=margin_delta,
        best_search_utility=utility,
        base=base,
        trial=trial,
    )


def write_exp(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(",".join(row) + "\n")


def file_sha256(path):
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run(args):
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    info = DATASETS[args.dataset]
    seed_file, scaffold_source = resolve_scaffold_file(info, args)
    seed_rows, scaffold_source = resolve_scaffold_rows(args.dataset, seed_file, scaffold_source)
    candidates = build_candidates(seed_rows, args.prompt_pool_file, args.max_candidates_per_class, args.dataset)
    dataset_pool_file = args.dataset_pool_file or os.path.join(args.output_dir, f"{args.dataset}_gpt55_candidate_pool.json")
    write_dataset_pool(dataset_pool_file, args.dataset, seed_file, args.prompt_pool_file, candidates)
    prompts_by_class = [c["prompts"] for c in candidates]

    prompts, prompt_to_class = [], []
    for cls, row in enumerate(prompts_by_class):
        for prompt in row:
            prompts.append(prompt)
            prompt_to_class.append(cls)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Seed lexicon: {seed_file} ({scaffold_source})")
    print(f"Prompt pool: {args.prompt_pool_file}")
    print(f"Dataset-conditioned candidate pool: {dataset_pool_file}")
    print(f"Candidate pool: " + ", ".join(f"{c['primary']}={len(c['prompts'])}" for c in candidates))

    model = build_sam3_image_model(
        bpe_path=args.bpe_path,
        checkpoint_path=args.checkpoint_path,
        compile=False,
    ).to(device)
    processor = Sam3Processor(model, resolution=args.processor_resolution, confidence_threshold=args.confidence_threshold, device=device)
    prompt_bank = make_prompt_bank(processor, prompts_by_class, device, args.inference_dtype)
    engine = build_engine(processor, prompt_bank, args, device)

    image_paths = sample_images(info, args.percent, args.max_images, args.seed)
    print(f"{args.dataset}: {len(image_paths)} unlabeled images, {len(prompts)} candidate prompts")

    clean_maps, noisy_maps = [], []
    patch_size = args.calib_patch_size
    if patch_size is None:
        patch_size = info.get("calib_patch_size")
    if patch_size:
        print(f"Calibration patch mode: {args.calib_patches_per_image} x {patch_size}x{patch_size} patches per image")
    for image_idx, path in enumerate(image_paths):
        image = Image.open(path).convert("RGB")
        patches = calibration_patches(image, patch_size, args.calib_patches_per_image, args.seed + image_idx * 7919)
        for patch_idx, (patch, patch_name) in enumerate(patches):
            noisy = add_gaussian_noise(patch, args.noise_std, args.seed + image_idx * 9973 + patch_idx * 104729)
            clean_maps.append(infer_maps(engine, patch, len(prompts), device).cpu())
            noisy_maps.append(infer_maps(engine, noisy, len(prompts), device).cpu())
        patch_suffix = f" ({len(patches)} patches)" if patch_size else ""
        print(f"  processed {image_idx + 1}/{len(image_paths)}: {os.path.basename(path)}{patch_suffix}")

    search_idx, val_idx = split_calibration_indices(len(clean_maps), args.seed + 17, args.val_split_ratio)
    search_clean_maps = [clean_maps[i] for i in search_idx]
    search_noisy_maps = [noisy_maps[i] for i in search_idx]
    val_clean_maps = [clean_maps[i] for i in val_idx]
    val_noisy_maps = [noisy_maps[i] for i in val_idx]
    if val_idx:
        print(f"Calibration split: search={len(search_idx)}, validation={len(val_idx)}")
    else:
        print(f"Calibration split: search={len(search_idx)}, validation=0")

    summaries = score_prompts(search_clean_maps, search_noisy_maps, prompt_to_class, prompts, candidates, args)
    selected, protected = select_anchor_scaffold(candidates, prompts, prompt_to_class, summaries, args)
    anchor_selected = {k: list(v) for k, v in selected.items()}
    print("Anchor scaffold: " + ", ".join(f"{candidates[c]['primary']}={len(v)}" for c, v in selected.items()))
    selected, history = combo_search(
        search_clean_maps,
        search_noisy_maps,
        val_clean_maps,
        val_noisy_maps,
        selected,
        protected,
        prompts,
        prompt_to_class,
        summaries,
        candidates,
        args,
    )
    promote_ok, promote_report = promotion_gate(clean_maps, noisy_maps, anchor_selected, selected, bool(patch_size), history, args)
    if not promote_ok:
        print(
            "Promotion gate rejected expansion; keep anchor scaffold "
            f"({promote_report['reason']}, "
            f"objective_delta={promote_report.get('objective_delta', 0.0):.4f}, "
            f"lower_delta={promote_report.get('lower_delta', 0.0):.4f}, "
            f"margin_delta={promote_report.get('margin_delta', 0.0):.4f}, "
            f"utility={promote_report.get('best_search_utility', 0.0):.4f})"
        )
        selected = anchor_selected
    else:
        print(
            "Promotion gate accepted expansion "
            f"(objective_delta={promote_report.get('objective_delta', 0.0):.4f}, "
            f"lower_delta={promote_report.get('lower_delta', 0.0):.4f}, "
            f"margin_delta={promote_report.get('margin_delta', 0.0):.4f}, "
            f"utility={promote_report.get('best_search_utility', 0.0):.4f})"
        )
    history.append(dict(action="promotion_gate", accepted=promote_ok, report=promote_report))

    rows, report = [], {}
    for cls, cand in enumerate(candidates):
        row = dedupe(prompts[i] for i in selected.get(cls, []))
        rows.append(row)
        ranked = sorted(
            [
                dict(prompt=prompts[i], global_idx=i, pool_rank=pool_rank(prompts[i], cand["primary"], cand["groups"], args.dataset), **summaries[i])
                for i, c in enumerate(prompt_to_class) if c == cls
            ],
            key=lambda x: x["rank"],
            reverse=True,
        )
        report[cand["primary"]] = dict(selected=row, ranked=ranked[:20])
        print(f"  {cand['primary']}: keep {len(row)} -> {row}")

    output_exp = args.output_exp or os.path.join(args.output_dir, f"cls_{args.dataset}_gtfree_exp.txt")
    write_exp(output_exp, rows)
    os.makedirs(args.output_dir, exist_ok=True)
    report_path = os.path.join(args.output_dir, f"{args.dataset}_gtfree_prompt_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            dict(
                dataset=args.dataset,
                gt_free=True,
                seed_file=seed_file,
                scaffold_source=scaffold_source,
                prompt_pool_file=args.prompt_pool_file,
                prompt_pool_sha256=file_sha256(args.prompt_pool_file),
                dataset_prompt_profile=DATASET_PROMPT_PROFILES.get(args.dataset, {}),
                dataset_candidate_pool_file=dataset_pool_file,
                selection_signals=[
                    "shared_gpt55_prompt_pool",
                    "dataset_conditioned_candidate_pool",
                    "semantic_pool_prefilter",
                    "atomic_anchor_scaffold",
                    "clean_noisy_gaussian_stability",
                    "cross_class_conflict",
                    "teacher_pseudo_map_guard",
                    "teacher_preserved_additive_prompt_search",
                    "safe_remove_and_replace_search",
                    "optional_anchor_mutation",
                    "prompt_utility_confidence_gain",
                    "prompt_utility_weak_teacher_gain",
                    "prompt_utility_diversity",
                    "support_validation_split",
                    "selective_promotion_gate",
                    "gtfree_combo_search",
                ],
                history=history,
                classes=report,
            ),
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Saved GT-free exp: {output_exp}")
    print(f"Saved report: {report_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="GT-free prompt calibration")
    parser.add_argument("--dataset", default="vaihingen", choices=sorted(DATASETS))
    parser.add_argument("--percent", type=float, default=5.0)
    parser.add_argument("--max_images", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed_file")
    parser.add_argument("--scaffold_file")
    parser.add_argument("--scaffold_source", choices=["class_name", "exp_if_available"], default="exp_if_available")
    parser.add_argument("--prompt_pool_file", default="./configs/prompt_pool_gpt55.json")
    parser.add_argument("--dataset_pool_file")
    parser.add_argument("--calib_patch_size", type=int)
    parser.add_argument("--calib_patches_per_image", type=int, default=3)
    parser.add_argument("--auto_patch_promotion", action="store_true")
    parser.add_argument("--min_patch_promotion_samples", type=int, default=12)
    parser.add_argument("--val_split_ratio", type=float, default=0.25)
    parser.add_argument("--max_candidates_per_class", type=int, default=18)
    parser.add_argument("--anchor_prompts_per_class", type=int, default=3)
    parser.add_argument("--max_scaffold_prompts_per_class", type=int, default=0)
    parser.add_argument("--max_prompts_per_class", type=int, default=6)
    parser.add_argument("--min_prompts_per_class", type=int, default=1)
    parser.add_argument("--search_rounds", type=int, default=2)
    parser.add_argument("--beam_size", type=int, default=12)
    parser.add_argument("--bundle_size", type=int, default=2)
    parser.add_argument("--bundle_beam_size", type=int, default=6)
    parser.add_argument("--max_added_prompts", type=int, default=4)
    parser.add_argument("--max_added_prompts_per_class", type=int, default=2)
    parser.add_argument("--swap_beam_size", type=int, default=4)
    parser.add_argument("--allow_prompt_mutation", action="store_true")
    parser.add_argument("--allow_anchor_mutation", action="store_true")
    parser.add_argument("--mutation_min_delta", type=float, default=0.0010)
    parser.add_argument("--min_delta", type=float, default=0.0008)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--prob_thd", type=float, default=0.10)
    parser.add_argument("--min_class_area", type=float, default=0.0003)
    parser.add_argument("--guard_confidence", type=float, default=0.35)
    parser.add_argument("--guard_min_keep", type=float, default=0.980)
    parser.add_argument("--guard_max_drop", type=float, default=0.025)
    parser.add_argument("--guard_max_growth", type=float, default=0.050)
    parser.add_argument("--max_add_risk", type=float, default=0.30)
    parser.add_argument("--semantic_conflict_weight", type=float, default=0.04)
    parser.add_argument("--generic_conflict_weight", type=float, default=0.10)
    parser.add_argument("--add_min_stability", type=float, default=0.50)
    parser.add_argument("--add_min_area", type=float, default=0.0002)
    parser.add_argument("--add_max_area", type=float, default=0.55)
    parser.add_argument("--add_min_teacher_support", type=float, default=0.18)
    parser.add_argument("--add_max_teacher_steal", type=float, default=0.18)
    parser.add_argument("--add_max_novel_area", type=float, default=0.10)
    parser.add_argument("--add_target_novel_area", type=float, default=0.015)
    parser.add_argument("--add_min_utility", type=float, default=0.10)
    parser.add_argument("--add_min_action_gain", type=float, default=0.035)
    parser.add_argument("--min_image_action_gain", type=float, default=0.015)
    parser.add_argument("--min_action_consensus", type=float, default=0.45)
    parser.add_argument("--max_action_std", type=float, default=0.22)
    parser.add_argument("--add_accept_utility", type=float, default=0.14)
    parser.add_argument("--add_utility_weight", type=float, default=0.02)
    parser.add_argument("--allow_objective_rescue", action="store_true")
    parser.add_argument("--objective_rescue_min_delta", type=float, default=0.0040)
    parser.add_argument("--objective_rescue_val_max_drop", type=float, default=0.0020)
    parser.add_argument("--max_negative_pseudo_delta", type=float, default=0.006)
    parser.add_argument("--val_weight", type=float, default=0.35)
    parser.add_argument("--val_max_drop", type=float, default=0.004)
    parser.add_argument("--promote_min_objective_delta", type=float, default=0.0010)
    parser.add_argument("--promote_max_objective_drop", type=float, default=0.0020)
    parser.add_argument("--promote_max_lower_drop", type=float, default=0.0010)
    parser.add_argument("--promote_max_margin_drop", type=float, default=0.0020)
    parser.add_argument("--promote_objective_override_delta", type=float, default=0.0080)
    parser.add_argument("--promote_objective_override_lower_delta", type=float, default=0.0020)
    parser.add_argument("--promote_objective_override_max_margin_drop", type=float, default=0.0120)
    parser.add_argument("--promote_min_search_utility", type=float, default=0.25)
    parser.add_argument("--promote_compare_eps", type=float, default=0.0005)
    parser.add_argument("--allow_patch_promotion", action="store_true")
    parser.add_argument("--boundary_radius", type=int, default=7)
    parser.add_argument("--boundary_anchor_threshold", type=float, default=0.45)
    parser.add_argument("--boundary_min_prob", type=float, default=0.08)
    parser.add_argument("--boundary_target_area", type=float, default=0.004)
    parser.add_argument("--boundary_min_gain", type=float, default=0.0005)
    parser.add_argument("--require_boundary_gain", action="store_true")
    parser.add_argument("--noise_std", type=float, default=8.0)
    parser.add_argument("--output_dir", default="./calibrated_prompts/gtfree")
    parser.add_argument("--output_exp")
    parser.add_argument("--checkpoint_path", default="/data/public/sam3/sam3.pt")
    parser.add_argument("--bpe_path", default="/data/public/sam3/assets/bpe_simple_vocab_16e6.txt.gz")
    parser.add_argument("--processor_resolution", type=int, default=1008)
    parser.add_argument("--prompt_batch_size", type=int, default=18)
    parser.add_argument("--confidence_threshold", type=float, default=0.4)
    parser.add_argument("--inference_dtype", default="fp32")
    parser.add_argument("--image_encoder_dtype", default="bf16")
    args, unknown = parser.parse_known_args()
    if unknown:
        print("Ignored unsupported arguments: " + " ".join(unknown))
    return args


if __name__ == "__main__":
    run(parse_args())
