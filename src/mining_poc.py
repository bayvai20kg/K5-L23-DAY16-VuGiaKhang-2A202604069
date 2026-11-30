"""PoC: Mining Unlabeled Images for Missed Small-Person Errors using YOLOv12l + RT-DETR-L.

Implements Topic A ("Tìm thêm dữ liệu cho lỗi bỏ sót người nhỏ") on the WiderPerson dataset
with a comprehensive multi-method, multi-K benchmark:
  1. Random Baseline (seeded + 10-seed average)
  2. Primary Crowd Count (YOLOv12l total detections)
  3. Low-Confidence Small Detections (YOLOv12l uncertainty: 0.10 <= conf < 0.25)
  4. Global Count Disagreement (|RT-DETR-L - YOLOv12l| / max_count)
  5. Proposed: Targeted Small-Person Disagreement (YOLOv12l vs RT-DETR-L on small boxes)
"""

from __future__ import annotations

import csv
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import ultralytics
from ultralytics import RTDETR, YOLO


# -----------------------------
# Reproducible Experiment Config
# -----------------------------
DEFAULT_SEED = 42
DEFAULT_DEV_SIZE = 150
DEFAULT_POOL_SIZE = 300
DEFAULT_K_LIST = (10, 20, 30, 50)
DEFAULT_TOP_K = 20
DEFAULT_CONF_LOW = 0.10
DEFAULT_CONF_PRIMARY = 0.25
DEFAULT_CONF_AUX = 0.15
DEFAULT_IOU_MATCH = 0.50
DEFAULT_SMALL_AREA_PX = 32 * 32      # 1024 px^2 (COCO small-object threshold)
DEFAULT_AUX_SMALL_AREA_PX = 40 * 40  # 1600 px^2 (slight margin for predicted box)
VALID_PERSON_CLASSES = {1, 2, 3}     # WiderPerson: 1=pedestrian, 2=rider, 3=partially-visible


@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float = 1.0
    cls_id: int = 0

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclass
class ImageEvalRecord:
    image_id: str
    width: int
    height: int
    gt_total: int
    gt_small: int
    yolo_count: int
    rtdetr_count: int
    low_conf_small_score: float
    global_diff_ratio: float
    disagreement_score: float
    unmatched_rtdetr_small: int
    missed_small_gt: int
    has_target_error: bool


def set_global_seed(seed: int = DEFAULT_SEED) -> None:
    """Fix all RNG seeds for reproducible splits and sampling."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_iou(a: Box, b: Box) -> float:
    """Compute Intersection-over-Union between two axis-aligned boxes."""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = a.area + b.area - inter
    return inter / union if union > 0.0 else 0.0


def max_iou_against(box: Box, candidates: Sequence[Box]) -> float:
    """Return the maximum IoU of `box` against a list of candidate boxes."""
    if not candidates:
        return 0.0
    return max(compute_iou(box, cand) for cand in candidates)


def parse_widerperson_gt(anno_path: Path) -> List[Box]:
    """Parse WiderPerson annotation file keeping valid person classes {1, 2, 3}."""
    lines = anno_path.read_text(encoding="utf-8").strip().splitlines()
    if not lines:
        return []
    boxes: List[Box] = []
    for line in lines[1:]:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(parts[0])
        if cls_id not in VALID_PERSON_CLASSES:
            continue
        x1, y1, x2, y2 = map(float, parts[1:5])
        if x2 > x1 and y2 > y1:
            boxes.append(Box(x1=x1, y1=y1, x2=x2, y2=y2, conf=1.0, cls_id=cls_id))
    return boxes


def extract_ultralytics_boxes(result) -> List[Box]:
    """Convert Ultralytics Results.boxes into a list of Box objects."""
    if result.boxes is None or len(result.boxes) == 0:
        return []
    xyxy = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    return [
        Box(x1=float(c[0]), y1=float(c[1]), x2=float(c[2]), y2=float(c[3]), conf=float(cf))
        for c, cf in zip(xyxy, confs)
    ]


def split_dev_and_pool(
    val_txt_path: Path,
    dev_size: int = DEFAULT_DEV_SIZE,
    pool_size: int = DEFAULT_POOL_SIZE,
    seed: int = DEFAULT_SEED,
) -> Tuple[List[str], List[str]]:
    """Deterministically split WiderPerson val.txt into Dev set and Candidate Pool."""
    all_ids = [line.strip() for line in val_txt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if dev_size + pool_size > len(all_ids):
        raise ValueError(f"Requested {dev_size + pool_size} images, but val.txt only has {len(all_ids)}.")
    rng = random.Random(seed)
    shuffled = all_ids.copy()
    rng.shuffle(shuffled)
    return shuffled[:dev_size], shuffled[dev_size : dev_size + pool_size]


def run_detector_over_ids(
    model,
    image_ids: Sequence[str],
    dataset_dir: Path,
    conf: float,
) -> Tuple[Dict[str, Tuple[List[Box], int, int]], float]:
    """Run one Ultralytics detector sequentially and measure per-image latency (ms)."""
    preds: Dict[str, Tuple[List[Box], int, int]] = {}
    t0 = time.time()
    for img_id in image_ids:
        img_path = dataset_dir / "Images" / f"{img_id}.jpg"
        res = model(str(img_path), classes=[0], conf=conf, verbose=False)[0]
        h, w = res.orig_shape[:2]
        preds[img_id] = (extract_ultralytics_boxes(res), w, h)
    ms_per_img = 1000.0 * (time.time() - t0) / max(1, len(image_ids))
    return preds, round(ms_per_img, 2)


def score_and_evaluate(
    image_id: str,
    dataset_dir: Path,
    yolo_all_boxes: List[Box],
    rtdetr_boxes: List[Box],
    width: int,
    height: int,
    conf_primary: float = DEFAULT_CONF_PRIMARY,
    iou_match: float = DEFAULT_IOU_MATCH,
    small_area_px: float = DEFAULT_SMALL_AREA_PX,
    aux_small_area_px: float = DEFAULT_AUX_SMALL_AREA_PX,
) -> Tuple[ImageEvalRecord, List[Box], List[Box]]:
    """Compute all mining scores (unlabeled) and evaluate against WiderPerson GT."""
    anno_path = dataset_dir / "Annotations" / f"{image_id}.jpg.txt"

    yolo_boxes = [b for b in yolo_all_boxes if b.conf >= conf_primary]
    yolo_low_small = [b for b in yolo_all_boxes if b.conf < conf_primary and b.area < aux_small_area_px]

    # Method 3: Low-confidence small detections uncertainty score
    low_conf_small_score = sum(1.0 - b.conf for b in yolo_low_small)

    # Method 4: Global count disagreement ratio
    max_cnt = max(len(yolo_boxes), len(rtdetr_boxes))
    global_diff_ratio = abs(len(yolo_boxes) - len(rtdetr_boxes)) / max_cnt if max_cnt > 0 else 0.0

    # Method 5 (Proposed): Small-person cross-architecture disagreement
    unmatched_small = [
        b for b in rtdetr_boxes
        if b.area < aux_small_area_px and max_iou_against(b, yolo_boxes) < iou_match
    ]
    yolo_small_count = sum(1 for b in yolo_boxes if b.area < aux_small_area_px)
    rtdetr_small_count = sum(1 for b in rtdetr_boxes if b.area < aux_small_area_px)
    small_count_gap = max(0, rtdetr_small_count - yolo_small_count)
    disagreement_score = sum(b.conf for b in unmatched_small) + 0.05 * small_count_gap

    # Ground-truth evaluation (hidden during selection, used only for PoC measurement)
    gt_boxes = parse_widerperson_gt(anno_path)
    gt_small_boxes = [g for g in gt_boxes if g.area < small_area_px]
    missed_small = [g for g in gt_small_boxes if max_iou_against(g, yolo_boxes) < iou_match]

    record = ImageEvalRecord(
        image_id=image_id,
        width=width,
        height=height,
        gt_total=len(gt_boxes),
        gt_small=len(gt_small_boxes),
        yolo_count=len(yolo_boxes),
        rtdetr_count=len(rtdetr_boxes),
        low_conf_small_score=round(low_conf_small_score, 4),
        global_diff_ratio=round(global_diff_ratio, 4),
        disagreement_score=round(disagreement_score, 4),
        unmatched_rtdetr_small=len(unmatched_small),
        missed_small_gt=len(missed_small),
        has_target_error=len(missed_small) > 0,
    )
    return record, gt_boxes, yolo_boxes


def compute_method_metrics(selected: Sequence[ImageEvalRecord]) -> Dict:
    """Compute Precision@K, total missed small GT yield, and mean missed small per image."""
    k = len(selected)
    hits = sum(1 for r in selected if r.has_target_error)
    missed_yield = sum(r.missed_small_gt for r in selected)
    return {
        "k": k,
        "hits": hits,
        "precision_pct": round(100.0 * hits / k, 2),
        "missed_small_yield": missed_yield,
        "avg_missed_small_per_img": round(missed_yield / k, 2),
    }


def build_full_benchmark(
    pool_records: Sequence[ImageEvalRecord],
    k_list: Sequence[int] = DEFAULT_K_LIST,
    seed: int = DEFAULT_SEED,
) -> Dict:
    """Benchmark 5 selection strategies across multiple Top-K cutoffs."""
    methods_by_k: Dict[str, Dict[str, Dict]] = {}

    # Deterministic rankings for heuristic & proposed methods
    ranked_yolo_cnt = sorted(pool_records, key=lambda r: r.yolo_count, reverse=True)
    ranked_low_conf = sorted(pool_records, key=lambda r: r.low_conf_small_score, reverse=True)
    ranked_global_diff = sorted(pool_records, key=lambda r: r.global_diff_ratio, reverse=True)
    ranked_proposed = sorted(pool_records, key=lambda r: r.disagreement_score, reverse=True)

    for k in k_list:
        k_key = f"K={k}"
        rng = random.Random(seed)
        rand_sample = rng.sample(list(pool_records), k)

        # 10-seed average for Random Baseline to measure variance
        multi_hits = []
        multi_yields = []
        for s in range(seed, seed + 10):
            s_sample = random.Random(s).sample(list(pool_records), k)
            multi_hits.append(100.0 * sum(1 for r in s_sample if r.has_target_error) / k)
            multi_yields.append(sum(r.missed_small_gt for r in s_sample))

        rand_metrics = compute_method_metrics(rand_sample)
        rand_metrics["multi_seed_precision_mean_pct"] = round(float(np.mean(multi_hits)), 2)
        rand_metrics["multi_seed_precision_std_pct"] = round(float(np.std(multi_hits)), 2)
        rand_metrics["multi_seed_yield_mean"] = round(float(np.mean(multi_yields)), 1)

        methods_by_k[k_key] = {
            "Random (seed=42)": rand_metrics,
            "YOLOv12l Crowd Count": compute_method_metrics(ranked_yolo_cnt[:k]),
            "YOLOv12l Low-Conf Small": compute_method_metrics(ranked_low_conf[:k]),
            "Global Count Disagreement": compute_method_metrics(ranked_global_diff[:k]),
            "Proposed (YOLOv12l + RT-DETR-L Small)": compute_method_metrics(ranked_proposed[:k]),
        }

    return methods_by_k


def render_comparison_image(
    image_id: str,
    dataset_dir: Path,
    gt_boxes: Sequence[Box],
    yolo_boxes: Sequence[Box],
    rtdetr_boxes: Sequence[Box],
    record: ImageEvalRecord,
    out_path: Path,
    small_area_px: float = DEFAULT_SMALL_AREA_PX,
    iou_match: float = DEFAULT_IOU_MATCH,
) -> None:
    """Save a 3-panel visual comparison: GT Missed Small | YOLOv12l | RT-DETR-L."""
    img_path = dataset_dir / "Images" / f"{image_id}.jpg"
    base = cv2.imread(str(img_path))

    panel_gt = base.copy()
    for g in gt_boxes:
        is_small = g.area < small_area_px
        is_missed = is_small and max_iou_against(g, yolo_boxes) < iou_match
        if is_missed:
            color, thickness = (0, 0, 255), 2
        elif is_small:
            color, thickness = (0, 200, 0), 1
        else:
            color, thickness = (180, 180, 180), 1
        cv2.rectangle(panel_gt, (int(g.x1), int(g.y1)), (int(g.x2), int(g.y2)), color, thickness)

    panel_yolo = base.copy()
    for b in yolo_boxes:
        cv2.rectangle(panel_yolo, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), (255, 140, 0), 2)

    panel_rtdetr = base.copy()
    for b in rtdetr_boxes:
        is_new_small = b.area < DEFAULT_AUX_SMALL_AREA_PX and max_iou_against(b, yolo_boxes) < iou_match
        color = (0, 220, 0) if is_new_small else (200, 200, 0)
        cv2.rectangle(panel_rtdetr, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), color, 2)

    def add_banner(panel: np.ndarray, text: str) -> np.ndarray:
        banner = np.zeros((36, panel.shape[1], 3), dtype=np.uint8)
        cv2.putText(banner, text, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return np.vstack((banner, panel))

    p1 = add_banner(panel_gt, f"GT Missed Small: {record.missed_small_gt}/{record.gt_small}")
    p2 = add_banner(panel_yolo, f"YOLOv12l: {record.yolo_count} dets")
    p3 = add_banner(panel_rtdetr, f"RT-DETR-L: {record.rtdetr_count} (+{record.unmatched_rtdetr_small} small)")

    combined = np.hstack((p1, p2, p3))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), combined)


def plot_poc_comparison_chart(
    random_hits: int,
    proposed_hits: int,
    top_k: int,
    out_path: Path,
) -> None:
    """Create a clean horizontal comparison chart matching the PoC slide style."""
    rand_pct = 100.0 * random_hits / top_k
    prop_pct = 100.0 * proposed_hits / top_k

    fig, ax = plt.subplots(figsize=(8.5, 3.4), dpi=150)
    labels = ["Tìm theo lỗi đã biết\n(YOLOv12l + RT-DETR-L)", "Chọn ngẫu nhiên\n(Random Baseline)"]
    values = [prop_pct, rand_pct]
    colors = ["#1b7a58", "#8d99ae"]

    bars = ax.barh(labels, values, color=colors, height=0.45)
    ax.set_xlim(0, 112)
    ax.set_xlabel("Tỷ lệ ảnh thực sự chứa lỗi bỏ sót người nhỏ (%)", fontsize=10)
    ax.set_title(f"So sánh hiệu quả tìm dữ liệu lỗi (Top-{top_k} ảnh từ kho ứng viên)", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, pct, cnt in zip(bars, values, [proposed_hits, random_hits]):
        ax.text(
            bar.get_width() + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{pct:.1f}% ({cnt}/{top_k})",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="#1f2937",
        )

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path))
    plt.close(fig)


def plot_full_benchmark_charts(
    benchmark_by_k: Dict[str, Dict[str, Dict]],
    k_list: Sequence[int],
    out_path: Path,
) -> None:
    """Plot Precision@K and Missed Small-Person Yield@K across all 5 benchmarked methods."""
    method_names = list(next(iter(benchmark_by_k.values())).keys())
    palette = {
        "Random (seed=42)": ("#8d99ae", "--", "o"),
        "YOLOv12l Crowd Count": ("#e07a5f", "-.", "s"),
        "YOLOv12l Low-Conf Small": ("#f2cc8f", ":", "^"),
        "Global Count Disagreement": ("#3d405b", "--", "D"),
        "Proposed (YOLOv12l + RT-DETR-L Small)": ("#1b7a58", "-", "o"),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), dpi=150)

    for m in method_names:
        color, ls, marker = palette.get(m, ("#333333", "-", "o"))
        lw = 2.6 if "Proposed" in m else 1.7
        precs = [benchmark_by_k[f"K={k}"][m]["precision_pct"] for k in k_list]
        yields = [benchmark_by_k[f"K={k}"][m]["missed_small_yield"] for k in k_list]
        ax1.plot(k_list, precs, label=m, color=color, linestyle=ls, marker=marker, linewidth=lw)
        ax2.plot(k_list, yields, label=m, color=color, linestyle=ls, marker=marker, linewidth=lw)

    ax1.set_title("Precision@K (% ảnh chứa lỗi bỏ sót người nhỏ)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Số ảnh chọn (K)")
    ax1.set_ylabel("Precision@K (%)")
    ax1.set_xticks(list(k_list))
    ax1.set_ylim(50, 105)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.set_title("Missed Small-Person Yield@K (Tổng số người nhỏ GT bị bỏ sót)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Số ảnh chọn (K)")
    ax2.set_ylabel("Số box người nhỏ bị bỏ sót thu được")
    ax2.set_xticks(list(k_list))
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.04))
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)


def run_poc_experiment(
    workspace_dir: Path,
    dev_size: int = DEFAULT_DEV_SIZE,
    pool_size: int = DEFAULT_POOL_SIZE,
    top_k: int = DEFAULT_TOP_K,
    k_list: Sequence[int] = DEFAULT_K_LIST,
    seed: int = DEFAULT_SEED,
) -> Dict:
    """Execute the full reproducible PoC experiment + multi-method benchmark."""
    set_global_seed(seed)
    dataset_dir = workspace_dir / "dataset"
    output_dir = workspace_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    dev_ids, pool_ids = split_dev_and_pool(dataset_dir / "val.txt", dev_size=dev_size, pool_size=pool_size, seed=seed)
    all_eval_ids = dev_ids + pool_ids
    t0 = time.time()

    print(f"Running YOLOv12l sequentially on {len(all_eval_ids)} images (CUDA={torch.cuda.is_available()})...")
    model_primary = YOLO(str(workspace_dir / "yolo12l.pt"))
    yolo_preds, yolo_ms = run_detector_over_ids(model_primary, all_eval_ids, dataset_dir, conf=DEFAULT_CONF_LOW)
    del model_primary
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Running RT-DETR-L sequentially on {len(all_eval_ids)} images...")
    model_aux = RTDETR(str(workspace_dir / "rtdetr-l.pt"))
    rtdetr_preds, rtdetr_ms = run_detector_over_ids(model_aux, all_eval_ids, dataset_dir, conf=DEFAULT_CONF_AUX)
    del model_aux
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 1. Dev Set verification
    dev_records: List[ImageEvalRecord] = []
    for img_id in dev_ids:
        y_all, w, h = yolo_preds[img_id]
        r_b, _, _ = rtdetr_preds[img_id]
        rec, _, _ = score_and_evaluate(img_id, dataset_dir, y_all, r_b, w, h)
        dev_records.append(rec)
    dev_with_error = sum(1 for r in dev_records if r.has_target_error)
    dev_missed_total = sum(r.missed_small_gt for r in dev_records)
    dev_small_total = sum(r.gt_small for r in dev_records)
    print(
        f"[Dev Set: {len(dev_ids)} imgs] {dev_with_error}/{len(dev_ids)} "
        f"({100*dev_with_error/len(dev_ids):.1f}%) contain missed small persons "
        f"({dev_missed_total}/{dev_small_total} small GT boxes missed)."
    )

    # 2. Candidate Pool scoring & evaluation
    pool_records: List[ImageEvalRecord] = []
    cache_boxes: Dict[str, Tuple[List[Box], List[Box], List[Box]]] = {}
    for img_id in pool_ids:
        y_all, w, h = yolo_preds[img_id]
        r_b, _, _ = rtdetr_preds[img_id]
        rec, gt_b, y_b = score_and_evaluate(img_id, dataset_dir, y_all, r_b, w, h)
        pool_records.append(rec)
        cache_boxes[img_id] = (gt_b, y_b, r_b)

    elapsed = time.time() - t0
    pool_with_error = sum(1 for r in pool_records if r.has_target_error)

    # 3. Full Benchmark across K in k_list
    benchmark_by_k = build_full_benchmark(pool_records, k_list=k_list, seed=seed)

    rng = random.Random(seed)
    random_selected = rng.sample(pool_records, top_k)
    proposed_selected = sorted(pool_records, key=lambda r: r.disagreement_score, reverse=True)[:top_k]
    random_hits = sum(1 for r in random_selected if r.has_target_error)
    proposed_hits = sum(1 for r in proposed_selected if r.has_target_error)
    rand_rate = random_hits / top_k
    prop_rate = proposed_hits / top_k

    # 4. Save CSV & Charts
    csv_path = output_dir / "pool_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(pool_records[0]).keys()))
        writer.writeheader()
        for r in pool_records:
            writer.writerow(asdict(r))

    plot_poc_comparison_chart(random_hits, proposed_hits, top_k, output_dir / "comparison_chart.png")
    plot_full_benchmark_charts(benchmark_by_k, k_list, output_dir / "benchmark_curves.png")

    # 5. Case Studies
    case_dir = output_dir / "case_studies"
    true_hits = [r for r in proposed_selected if r.has_target_error][:3]
    missed_by_both = sorted(
        [r for r in pool_records if r.has_target_error and r.disagreement_score == 0.0],
        key=lambda r: r.missed_small_gt,
        reverse=True,
    )[:2]

    rendered_cases = []
    for idx, r in enumerate(true_hits, 1):
        gt_b, y_b, r_b = cache_boxes[r.image_id]
        out_p = case_dir / f"hit_{idx}_{r.image_id}.jpg"
        render_comparison_image(r.image_id, dataset_dir, gt_b, y_b, r_b, r, out_p)
        rendered_cases.append({"type": "true_hit", "image_id": r.image_id, "file": str(out_p.relative_to(workspace_dir)), **asdict(r)})

    for idx, r in enumerate(missed_by_both, 1):
        gt_b, y_b, r_b = cache_boxes[r.image_id]
        out_p = case_dir / f"failure_missed_both_{idx}_{r.image_id}.jpg"
        render_comparison_image(r.image_id, dataset_dir, gt_b, y_b, r_b, r, out_p)
        rendered_cases.append({"type": "failure_missed_by_both", "image_id": r.image_id, "file": str(out_p.relative_to(workspace_dir)), **asdict(r)})

    # 6. Save JSON summary & split IDs
    summary = {
        "config": {
            "seed": seed,
            "dev_size": dev_size,
            "pool_size": pool_size,
            "top_k": top_k,
            "k_list": list(k_list),
            "conf_low": DEFAULT_CONF_LOW,
            "conf_primary": DEFAULT_CONF_PRIMARY,
            "conf_aux": DEFAULT_CONF_AUX,
            "iou_match": DEFAULT_IOU_MATCH,
            "small_area_px": DEFAULT_SMALL_AREA_PX,
            "aux_small_area_px": DEFAULT_AUX_SMALL_AREA_PX,
        },
        "environment": {
            "python": f"{os.sys.version_info.major}.{os.sys.version_info.minor}.{os.sys.version_info.micro}",
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        },
        "latency_ms_per_image": {
            "yolo12l": yolo_ms,
            "rtdetr_l": rtdetr_ms,
            "combined_mining": round(yolo_ms + rtdetr_ms, 2),
        },
        "dev_stats": {
            "images_with_missed_small": dev_with_error,
            "total_images": len(dev_ids),
            "error_rate_pct": round(100.0 * dev_with_error / len(dev_ids), 2),
            "missed_small_gt_boxes": dev_missed_total,
            "total_small_gt_boxes": dev_small_total,
        },
        "pool_stats": {
            "total_images": len(pool_ids),
            "images_with_missed_small": pool_with_error,
            "base_error_rate_pct": round(100.0 * pool_with_error / len(pool_ids), 2),
            "total_missed_small_gt_boxes": sum(r.missed_small_gt for r in pool_records),
        },
        "comparison": {
            "random_hits": random_hits,
            "random_rate_pct": round(rand_rate * 100.0, 2),
            "proposed_hits": proposed_hits,
            "proposed_rate_pct": round(prop_rate * 100.0, 2),
            "diff_percentage_points": round((prop_rate - rand_rate) * 100.0, 2),
            "improvement_factor": round(prop_rate / rand_rate, 2) if rand_rate > 0 else None,
        },
        "benchmark_by_k": benchmark_by_k,
        "elapsed_seconds": round(elapsed, 2),
        "case_studies": rendered_cases,
    }

    (output_dir / "results_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "split_ids.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "dev_ids": dev_ids,
                "pool_ids": pool_ids,
                "random_selected_ids": [r.image_id for r in random_selected],
                "proposed_selected_ids": [r.image_id for r in proposed_selected],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    ws = Path(__file__).resolve().parent.parent
    res = run_poc_experiment(ws)
    print("\n=== BENCHMARK K=20 ===")
    print(json.dumps(res["benchmark_by_k"]["K=20"], indent=2, ensure_ascii=False))
