"""ICDAR 2015 text-region extraction with U-Net.

This script trains a compact U-Net for text-region segmentation on ICDAR 2015,
compares it against a traditional baseline, and saves convergence history plus
explicit error visualizations for difficult validation examples.
"""

import argparse
import json
import os
import random
import zipfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset


# -----------------------------
# Utility: reproducibility
# -----------------------------
def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -----------------------------
# Annotation and geometry
# -----------------------------
def bbox_from_polygon(coords: Sequence[int]) -> Tuple[int, int, int, int]:
    xs = coords[0::2]
    ys = coords[1::2]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


def polygon_to_mask(
    image_h: int,
    image_w: int,
    polygons: List[List[int]],
) -> np.ndarray:
    mask = np.zeros((image_h, image_w), dtype=np.uint8)
    for poly in polygons:
        pts = np.array(poly, dtype=np.int32).reshape(-1, 2)
        cv2.fillPoly(mask, [pts], 1)
    return mask


def iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    inter = inter_w * inter_h
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_boxes(
    pred_boxes: List[Tuple[int, int, int, int]],
    gt_boxes: List[Tuple[int, int, int, int]],
    iou_thresh: float = 0.5,
) -> Tuple[int, int, int]:
    matched_gt = set()
    tp = 0
    for pb in pred_boxes:
        best_iou = 0.0
        best_j = -1
        for j, gb in enumerate(gt_boxes):
            if j in matched_gt:
                continue
            cur = iou(pb, gb)
            if cur > best_iou:
                best_iou = cur
                best_j = j
        if best_iou >= iou_thresh and best_j >= 0:
            tp += 1
            matched_gt.add(best_j)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - tp
    return tp, fp, fn


def precision_recall_f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return precision, recall, f1


def match_boxes_detailed(
    pred_boxes: List[Tuple[int, int, int, int]],
    gt_boxes: List[Tuple[int, int, int, int]],
    iou_thresh: float = 0.5,
) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
    matched_gt = set()
    matched_pairs: List[Tuple[int, int, float]] = []
    unmatched_pred: List[int] = []

    for pred_idx, pred_box in enumerate(pred_boxes):
        best_iou = 0.0
        best_gt_idx = -1
        for gt_idx, gt_box in enumerate(gt_boxes):
            if gt_idx in matched_gt:
                continue
            cur_iou = iou(pred_box, gt_box)
            if cur_iou > best_iou:
                best_iou = cur_iou
                best_gt_idx = gt_idx

        if best_iou >= iou_thresh and best_gt_idx >= 0:
            matched_gt.add(best_gt_idx)
            matched_pairs.append((pred_idx, best_gt_idx, best_iou))
        else:
            unmatched_pred.append(pred_idx)

    unmatched_gt = [gt_idx for gt_idx in range(len(gt_boxes)) if gt_idx not in matched_gt]
    return matched_pairs, unmatched_pred, unmatched_gt


# -----------------------------
# ICDAR 2015 parsing
# -----------------------------
def parse_icdar_gt_file(path: str) -> Tuple[List[List[int]], List[Tuple[int, int, int, int]]]:
    polygons = []
    boxes = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Typical format:
            # x1,y1,x2,y2,x3,y3,x4,y4,text
            parts = line.split(",")
            if len(parts) < 8:
                continue
            try:
                coords = list(map(int, parts[:8]))
            except ValueError:
                continue
            polygons.append(coords)
            boxes.append(bbox_from_polygon(coords))
    return polygons, boxes


def discover_icdar_pairs(image_dir: str, gt_dir: str) -> List[Tuple[str, str]]:
    valid_ext = (".jpg", ".jpeg", ".png", ".bmp")
    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(valid_ext)]
    pairs = []
    for img_name in image_files:
        stem = os.path.splitext(img_name)[0]
        gt_name_candidates = [
            f"gt_{stem}.txt",
            f"{stem}.txt",
        ]
        gt_path = None
        for cand in gt_name_candidates:
            p = os.path.join(gt_dir, cand)
            if os.path.exists(p):
                gt_path = p
                break
        if gt_path is not None:
            pairs.append((os.path.join(image_dir, img_name), gt_path))
    pairs.sort()
    return pairs


# -----------------------------
# Dataset
# -----------------------------
def load_image_rgb(path: str, image_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image_size is not None:
        image = cv2.resize(image, image_size, interpolation=cv2.INTER_AREA)
    return image


def resize_boxes(
    boxes: List[Tuple[int, int, int, int]],
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> List[Tuple[int, int, int, int]]:
    sx = dst_w / max(src_w, 1)
    sy = dst_h / max(src_h, 1)
    out = []
    for x1, y1, x2, y2 in boxes:
        out.append(
            (
                int(x1 * sx),
                int(y1 * sy),
                int(x2 * sx),
                int(y2 * sy),
            )
        )
    return out


def make_mask_from_boxes(h: int, w: int, boxes: List[Tuple[int, int, int, int]]) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    for x1, y1, x2, y2 in boxes:
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))
        if x2 > x1 and y2 > y1:
            m[y1:y2, x1:x2] = 1
    return m


def synthetic_degrade(image: np.ndarray) -> np.ndarray:
    # image: uint8 RGB [H,W,3]
    out = image.copy()
    # noise
    noise = np.random.normal(0, 12, size=out.shape).astype(np.float32)
    out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    # blur
    if random.random() < 0.8:
        k = random.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), 0)
    # contrast jitter
    alpha = random.uniform(0.7, 1.3)
    beta = random.uniform(-20, 20)
    out = np.clip(alpha * out + beta, 0, 255).astype(np.uint8)
    return out


class ICDARTextDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str, str]], image_size: Tuple[int, int], train: bool = True):
        self.pairs = pairs
        self.image_size = image_size
        self.train = train

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        image_path, gt_path = self.pairs[idx]
        original = load_image_rgb(image_path)
        src_h, src_w = original.shape[:2]
        tgt_w, tgt_h = self.image_size
        image = cv2.resize(original, (tgt_w, tgt_h), interpolation=cv2.INTER_AREA)

        polygons, boxes = parse_icdar_gt_file(gt_path)
        # Keep polygon supervision aligned with the resized training image.
        resized_polygons = []
        for poly in polygons:
            pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
            pts[:, 0] *= tgt_w / max(src_w, 1)
            pts[:, 1] *= tgt_h / max(src_h, 1)
            resized_polygons.append(pts.astype(np.int32).reshape(-1).tolist())

        resized_boxes = resize_boxes(boxes, src_w, src_h, tgt_w, tgt_h)
        mask = polygon_to_mask(tgt_h, tgt_w, resized_polygons) if resized_polygons else make_mask_from_boxes(
            tgt_h, tgt_w, resized_boxes
        )

        image_aug = synthetic_degrade(image).astype(np.float32) / 255.0 if self.train else image.astype(np.float32) / 255.0

        x = torch.from_numpy(image_aug.transpose(2, 0, 1)).float()
        y_mask = torch.from_numpy(mask[None, ...].astype(np.float32))

        sample = {
            "image": x,
            "target_mask": y_mask,
            "gt_boxes": resized_boxes,
            "image_path": image_path,
        }
        return sample


def collate_fn(batch: List[Dict]):
    images = torch.stack([b["image"] for b in batch], dim=0)
    target_mask = torch.stack([b["target_mask"] for b in batch], dim=0)
    gt_boxes = [b["gt_boxes"] for b in batch]
    image_paths = [b["image_path"] for b in batch]
    return {
        "image": images,
        "target_mask": target_mask,
        "gt_boxes": gt_boxes,
        "image_path": image_paths,
    }


# -----------------------------
# Model blocks
# -----------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            drop,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNetSmall(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, base: int = 32, dropout: float = 0.2):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(base * 4, base * 8, dropout=dropout)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(base * 8, base * 4, dropout=dropout)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2, dropout=dropout)
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base * 2, base, dropout=dropout)
        self.head = nn.Conv2d(base, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = self.up3(b)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        return self.head(d1)


class TextDetectionNet(nn.Module):
    def __init__(self, dropout: float = 0.2):
        super().__init__()
        self.unet = UNetSmall(in_ch=3, out_ch=1, base=32, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.unet(x)  # logits


# -----------------------------
# Losses and metrics
# -----------------------------
def dice_loss_with_logits(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    num = 2 * (probs * target).sum(dim=(1, 2, 3)) + eps
    den = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps
    dice = num / den
    return 1 - dice.mean()


def logits_to_boxes(logits: torch.Tensor, conf_thresh: float = 0.5, min_area: int = 40) -> List[List[Tuple[int, int, int, int]]]:
    probs = torch.sigmoid(logits).detach().cpu().numpy()
    batch_boxes = []
    for p in probs:
        mask = (p[0] >= conf_thresh).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        boxes = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < min_area:
                continue
            boxes.append((int(x), int(y), int(x + w), int(y + h)))
        batch_boxes.append(boxes)
    return batch_boxes


# -----------------------------
# Baseline model (traditional)
# -----------------------------
def baseline_text_regions(image_rgb: np.ndarray) -> List[Tuple[int, int, int, int]]:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    th = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=21,
        C=10,
    )
    edges = cv2.Canny(th, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    morph = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        if area < 80:
            continue
        if h < 6 or w < 8:
            continue
        boxes.append((x, y, x + w, y + h))
    return boxes


def evaluate_baseline_icdar(
    pairs: List[Tuple[str, str]],
    image_size: Tuple[int, int],
    iou_thresh: float,
) -> Dict[str, float]:
    tp_all, fp_all, fn_all = 0, 0, 0
    tgt_w, tgt_h = image_size
    for image_path, gt_path in pairs:
        img = load_image_rgb(image_path, image_size=(tgt_w, tgt_h))
        _, gt_boxes_raw = parse_icdar_gt_file(gt_path)

        # Need original image size for proper scaling
        orig = load_image_rgb(image_path)
        src_h, src_w = orig.shape[:2]
        gt_boxes = resize_boxes(gt_boxes_raw, src_w, src_h, tgt_w, tgt_h)

        pred_boxes = baseline_text_regions(img)
        tp, fp, fn = match_boxes(pred_boxes, gt_boxes, iou_thresh=iou_thresh)
        tp_all += tp
        fp_all += fp
        fn_all += fn
    p, r, f1 = precision_recall_f1(tp_all, fp_all, fn_all)
    return {"precision": p, "recall": r, "f1": f1}


@torch.no_grad()
def predict_mask_and_boxes(
    model: TextDetectionNet,
    image_rgb: np.ndarray,
    device: torch.device,
    cfg: "TrainConfig",
) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
    x = torch.from_numpy((image_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)).unsqueeze(0).to(device)
    logits = model(x)
    pred_mask = (torch.sigmoid(logits)[0, 0].detach().cpu().numpy() >= cfg.conf_thresh).astype(np.uint8)
    pred_boxes = logits_to_boxes(logits, conf_thresh=cfg.conf_thresh, min_area=cfg.min_area)[0]
    return pred_mask, pred_boxes


def draw_boxes(image_bgr: np.ndarray, boxes: List[Tuple[int, int, int, int]], color: Tuple[int, int, int], thickness: int) -> None:
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, thickness)


def make_mask_overlay(image_rgb: np.ndarray, pred_mask: np.ndarray) -> np.ndarray:
    overlay = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    red_mask = np.zeros_like(overlay)
    red_mask[:, :, 2] = pred_mask * 255
    return cv2.addWeighted(overlay, 0.7, red_mask, 0.3, 0)


def add_panel_title(image_bgr: np.ndarray, title: str) -> np.ndarray:
    panel = image_bgr.copy()
    cv2.putText(panel, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return panel


def build_error_visualization(
    image_rgb: np.ndarray,
    gt_boxes: List[Tuple[int, int, int, int]],
    pred_boxes: List[Tuple[int, int, int, int]],
    pred_mask: np.ndarray,
    matched_pairs: List[Tuple[int, int, float]],
    unmatched_pred: List[int],
    unmatched_gt: List[int],
) -> np.ndarray:
    original = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    gt_panel = original.copy()
    pred_panel = original.copy()
    error_panel = original.copy()
    mask_panel = make_mask_overlay(image_rgb, pred_mask)

    draw_boxes(gt_panel, gt_boxes, (0, 255, 0), 2)
    draw_boxes(pred_panel, pred_boxes, (0, 255, 255), 2)

    for pred_idx, gt_idx, _ in matched_pairs:
        draw_boxes(error_panel, [gt_boxes[gt_idx]], (0, 255, 0), 2)
        draw_boxes(error_panel, [pred_boxes[pred_idx]], (0, 180, 0), 2)
    for pred_idx in unmatched_pred:
        draw_boxes(error_panel, [pred_boxes[pred_idx]], (0, 0, 255), 2)
    for gt_idx in unmatched_gt:
        draw_boxes(error_panel, [gt_boxes[gt_idx]], (255, 0, 0), 2)

    summary = (
        f"TP={len(matched_pairs)} FP={len(unmatched_pred)} FN={len(unmatched_gt)} "
        f"Pred={len(pred_boxes)} GT={len(gt_boxes)}"
    )
    cv2.putText(error_panel, summary, (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    top = np.hstack([add_panel_title(original, "Input Image"), add_panel_title(gt_panel, "Ground Truth Boxes")])
    bottom = np.hstack([add_panel_title(mask_panel, "Predicted Mask"), add_panel_title(error_panel, "Error Overlay")])
    return np.vstack([top, bottom])


def save_error_visualizations(
    model: TextDetectionNet,
    pairs: List[Tuple[str, str]],
    image_size: Tuple[int, int],
    device: torch.device,
    cfg: "TrainConfig",
    out_dir: str,
    max_examples: int,
) -> Dict[str, object]:
    os.makedirs(out_dir, exist_ok=True)
    records = []
    tgt_w, tgt_h = image_size

    for image_path, gt_path in pairs:
        image_rgb = load_image_rgb(image_path, image_size=(tgt_w, tgt_h))
        _, gt_boxes_raw = parse_icdar_gt_file(gt_path)
        original = load_image_rgb(image_path)
        src_h, src_w = original.shape[:2]
        gt_boxes = resize_boxes(gt_boxes_raw, src_w, src_h, tgt_w, tgt_h)
        pred_mask, pred_boxes = predict_mask_and_boxes(model, image_rgb, device, cfg)
        matched_pairs, unmatched_pred, unmatched_gt = match_boxes_detailed(pred_boxes, gt_boxes, cfg.iou_thresh)

        records.append(
            {
                "image_path": image_path,
                "gt_path": gt_path,
                "tp": len(matched_pairs),
                "fp": len(unmatched_pred),
                "fn": len(unmatched_gt),
                "error_score": len(unmatched_pred) + len(unmatched_gt),
            }
        )

    records.sort(key=lambda item: (item["error_score"], item["fn"], item["fp"]), reverse=True)
    selected = [item for item in records if item["error_score"] > 0][:max_examples]
    if len(selected) < max_examples:
        selected = records[:max_examples]

    saved_files = []
    for rank, item in enumerate(selected, start=1):
        image_path = item["image_path"]
        gt_path = item["gt_path"]
        image_rgb = load_image_rgb(image_path, image_size=(tgt_w, tgt_h))
        _, gt_boxes_raw = parse_icdar_gt_file(gt_path)
        original = load_image_rgb(image_path)
        src_h, src_w = original.shape[:2]
        gt_boxes = resize_boxes(gt_boxes_raw, src_w, src_h, tgt_w, tgt_h)
        pred_mask, pred_boxes = predict_mask_and_boxes(model, image_rgb, device, cfg)
        matched_pairs, unmatched_pred, unmatched_gt = match_boxes_detailed(pred_boxes, gt_boxes, cfg.iou_thresh)
        canvas = build_error_visualization(image_rgb, gt_boxes, pred_boxes, pred_mask, matched_pairs, unmatched_pred, unmatched_gt)

        stem = os.path.splitext(os.path.basename(image_path))[0]
        filename = f"{rank:02d}_{stem}_fp{len(unmatched_pred)}_fn{len(unmatched_gt)}.png"
        save_path = os.path.join(out_dir, filename)
        cv2.imwrite(save_path, canvas)
        saved_files.append(save_path)

    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"saved_files": saved_files, "top_errors": selected}, f, indent=2)

    return {
        "directory": out_dir,
        "summary_json": summary_path,
        "saved_files": saved_files,
        "top_errors": selected,
    }


# -----------------------------
# Train and evaluate loops
# -----------------------------
@dataclass
class TrainConfig:
    batch_size: int = 4
    lr: float = 1e-3
    epochs: int = 25
    image_w: int = 640
    image_h: int = 640
    bce_weight: float = 1.0
    dice_weight: float = 1.0
    iou_thresh: float = 0.5
    conf_thresh: float = 0.5
    min_area: int = 40
    dropout: float = 0.2


def train_one_epoch(
    model: TextDetectionNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    cfg: TrainConfig,
) -> Dict[str, float]:
    model.train()
    bce_loss_fn = nn.BCEWithLogitsLoss()
    losses = []
    for batch in loader:
        x = batch["image"].to(device)
        y_mask = batch["target_mask"].to(device)

        optimizer.zero_grad()
        logits = model(x)
        bce = bce_loss_fn(logits, y_mask)
        dice = dice_loss_with_logits(logits, y_mask)
        loss = cfg.bce_weight * bce + cfg.dice_weight * dice
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    return {"train_loss": float(np.mean(losses)) if losses else 0.0}


@torch.no_grad()
def evaluate_model(
    model: TextDetectionNet,
    loader: DataLoader,
    device: torch.device,
    cfg: TrainConfig,
) -> Dict[str, float]:
    model.eval()
    bce_loss_fn = nn.BCEWithLogitsLoss()
    val_losses = []
    tp_all, fp_all, fn_all = 0, 0, 0

    for batch in loader:
        x = batch["image"].to(device)
        y_mask = batch["target_mask"].to(device)
        logits = model(x)
        bce = bce_loss_fn(logits, y_mask)
        dice = dice_loss_with_logits(logits, y_mask)
        val_losses.append((cfg.bce_weight * bce + cfg.dice_weight * dice).item())

        pred_boxes_batch = logits_to_boxes(logits, conf_thresh=cfg.conf_thresh, min_area=cfg.min_area)
        gt_boxes_batch = batch["gt_boxes"]
        for pred_boxes, gt_boxes in zip(pred_boxes_batch, gt_boxes_batch):
            tp, fp, fn = match_boxes(pred_boxes, gt_boxes, iou_thresh=cfg.iou_thresh)
            tp_all += tp
            fp_all += fp
            fn_all += fn

    p, r, f1 = precision_recall_f1(tp_all, fp_all, fn_all)
    return {
        "val_loss": float(np.mean(val_losses)) if val_losses else 0.0,
        "precision": p,
        "recall": r,
        "f1": f1,
    }


def run_training_stage(
    model: TextDetectionNet,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: TrainConfig,
    device: torch.device,
    stage_name: str,
) -> Dict[str, object]:
    optimizer = Adam(model.parameters(), lr=cfg.lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_metrics = {"f1": -1.0}
    best_epoch = 0
    history = {
        "epoch": [],
        "lr": [],
        "train_loss": [],
        "val_loss": [],
        "val_precision": [],
        "val_recall": [],
        "val_f1": [],
    }
    for epoch in range(1, cfg.epochs + 1):
        train_stats = train_one_epoch(model, train_loader, optimizer, device, cfg)
        val_stats = evaluate_model(model, val_loader, device, cfg)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_stats["f1"])

        history["epoch"].append(epoch)
        history["lr"].append(float(current_lr))
        history["train_loss"].append(float(train_stats["train_loss"]))
        history["val_loss"].append(float(val_stats["val_loss"]))
        history["val_precision"].append(float(val_stats["precision"]))
        history["val_recall"].append(float(val_stats["recall"]))
        history["val_f1"].append(float(val_stats["f1"]))

        if val_stats["f1"] > best_metrics.get("f1", -1.0):
            best_metrics = dict(val_stats)
            best_epoch = epoch

        print(
            f"[{stage_name}] Epoch {epoch:03d}/{cfg.epochs} "
            f"train_loss={train_stats['train_loss']:.4f} "
            f"val_loss={val_stats['val_loss']:.4f} "
            f"P={val_stats['precision']:.4f} R={val_stats['recall']:.4f} F1={val_stats['f1']:.4f}"
        )
    return {
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "history": history,
    }


# -----------------------------
# Main experiment orchestration
# -----------------------------
def build_loader(dataset: Dataset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )


def split_pairs(pairs: List[Tuple[str, str]], val_ratio: float = 0.1):
    n = len(pairs)
    n_val = max(1, int(n * val_ratio))
    random.shuffle(pairs)
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]
    return train_pairs, val_pairs


def ensure_nonempty(name: str, pairs: List[Tuple[str, str]]) -> None:
    if not pairs:
        raise RuntimeError(f"No valid image-annotation pairs found for {name}. Check your directory paths and naming.")


def unzip_if_needed(zip_path: str, out_dir: str, tag: str) -> str:
    target_dir = os.path.join(out_dir, tag)
    os.makedirs(target_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)
    return target_dir


def count_files_with_ext(root_dir: str, extensions: Tuple[str, ...]) -> int:
    count = 0
    for root, _, files in os.walk(root_dir):
        for f in files:
            if f.lower().endswith(extensions):
                count += 1
    return count


def infer_best_subdir(root_dir: str, extensions: Tuple[str, ...]) -> str:
    best_dir = root_dir
    best_count = count_files_with_ext(root_dir, extensions)
    for root, _, _ in os.walk(root_dir):
        c = count_files_with_ext(root, extensions)
        if c > best_count:
            best_count = c
            best_dir = root
    return best_dir


def resolve_icdar_paths(args) -> Tuple[str, str]:
    image_dir = args.icdar_image_dir
    gt_dir = args.icdar_gt_dir

    if image_dir and gt_dir:
        return image_dir, gt_dir

    if not args.icdar_image_zip or not args.icdar_gt_zip:
        raise RuntimeError(
            "Provide either (--icdar-image-dir and --icdar-gt-dir) "
            "or (--icdar-image-zip and --icdar-gt-zip)."
        )

    extract_root = args.extract_root or os.path.join(os.getcwd(), "extracted_data")
    os.makedirs(extract_root, exist_ok=True)

    print("Extracting ICDAR image ZIP...")
    image_root = unzip_if_needed(args.icdar_image_zip, extract_root, "icdar_images_zip")
    print("Extracting ICDAR localization/transcription ZIP...")
    gt_root = unzip_if_needed(args.icdar_gt_zip, extract_root, "icdar_gt_zip")

    image_dir = infer_best_subdir(image_root, (".jpg", ".jpeg", ".png", ".bmp"))
    gt_dir = infer_best_subdir(gt_root, (".txt",))

    print(f"Resolved ICDAR image directory: {image_dir}")
    print(f"Resolved ICDAR GT directory: {gt_dir}")
    return image_dir, gt_dir


def save_results(path: str, results: Dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {path}")


def main():
    project_dir = os.path.dirname(os.path.abspath(__file__))
    default_icdar_image_zip = os.path.join(project_dir, "icdar_training_images.zip")
    default_icdar_gt_zip = os.path.join(project_dir, "icdar_training_localization_transcription_gt.zip")
    default_extract_root = os.path.join(project_dir, "icdar_extracted_data")
    parser = argparse.ArgumentParser(description="ICDAR2015 text detection baseline vs DL pipeline")
    parser.add_argument("--icdar-image-dir", type=str, default="", help="Path to ICDAR images (1000 training images)")
    parser.add_argument("--icdar-gt-dir", type=str, default="", help="Path to ICDAR gt text files")
    parser.add_argument(
        "--icdar-image-zip",
        type=str,
        default=default_icdar_image_zip,
        help="Path to zipped ICDAR training images",
    )
    parser.add_argument(
        "--icdar-gt-zip",
        type=str,
        default=default_icdar_gt_zip,
        help="Path to zipped ICDAR localization/transcription gt",
    )
    parser.add_argument(
        "--extract-root",
        type=str,
        default=default_extract_root,
        help="Directory used for ZIP extraction (default: ./extracted_data)",
    )
    parser.add_argument("--epochs-icdar", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image-w", type=int, default=640)
    parser.add_argument("--image-h", type=int, default=640)
    parser.add_argument("--iou-thresh", type=float, default=0.5)
    parser.add_argument("--conf-thresh", type=float, default=0.5)
    parser.add_argument("--min-area", type=int, default=40, help="Minimum connected-component area kept as a predicted text region")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout probability used in the U-Net bottleneck and decoder")
    parser.add_argument("--error-vis-count", type=int, default=6, help="Number of validation examples to save for explicit error analysis")
    parser.add_argument("--error-vis-dir", type=str, default="error_analysis", help="Directory used to save error visualization panels")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=str, default="results_compare.json")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    cfg = TrainConfig(
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs_icdar,
        image_w=args.image_w,
        image_h=args.image_h,
        iou_thresh=args.iou_thresh,
        conf_thresh=args.conf_thresh,
        min_area=args.min_area,
        dropout=args.dropout,
    )
    image_size = (cfg.image_w, cfg.image_h)

    icdar_image_dir, icdar_gt_dir = resolve_icdar_paths(args)
    icdar_pairs = discover_icdar_pairs(icdar_image_dir, icdar_gt_dir)
    ensure_nonempty("ICDAR2015", icdar_pairs)
    print(f"ICDAR pairs discovered: {len(icdar_pairs)}")
    if len(icdar_pairs) < 1000:
        print("Warning: fewer than 1000 ICDAR pairs found. Continue with discovered subset.")

    icdar_train_pairs, icdar_val_pairs = split_pairs(icdar_pairs, val_ratio=0.1)
    icdar_train_ds = ICDARTextDataset(icdar_train_pairs, image_size=image_size, train=True)
    icdar_val_ds = ICDARTextDataset(icdar_val_pairs, image_size=image_size, train=False)
    icdar_train_loader = build_loader(icdar_train_ds, cfg.batch_size, shuffle=True)
    icdar_val_loader = build_loader(icdar_val_ds, cfg.batch_size, shuffle=False)

    print("Evaluating traditional baseline on ICDAR validation split...")
    baseline_metrics = evaluate_baseline_icdar(icdar_val_pairs, image_size=image_size, iou_thresh=cfg.iou_thresh)
    print(
        f"[Baseline] P={baseline_metrics['precision']:.4f} "
        f"R={baseline_metrics['recall']:.4f} F1={baseline_metrics['f1']:.4f}"
    )

    model = TextDetectionNet(dropout=cfg.dropout).to(device)
    print("Training DL model on ICDAR...")
    dl_icdar_result = run_training_stage(
        model=model,
        train_loader=icdar_train_loader,
        val_loader=icdar_val_loader,
        cfg=cfg,
        device=device,
        stage_name="ICDAR",
    )

    print("Running final evaluation on ICDAR validation split...")
    final_icdar_eval = evaluate_model(model, icdar_val_loader, device, cfg)
    error_analysis = save_error_visualizations(
        model=model,
        pairs=icdar_val_pairs,
        image_size=image_size,
        device=device,
        cfg=cfg,
        out_dir=args.error_vis_dir,
        max_examples=args.error_vis_count,
    )

    results = {
        "baseline_icdar_detection": baseline_metrics,
        "dl_icdar_best": dl_icdar_result["best_metrics"],
        "dl_icdar_best_epoch": dl_icdar_result["best_epoch"],
        "dl_icdar_history": dl_icdar_result["history"],
        "dl_icdar_final_eval": final_icdar_eval,
        "error_analysis": error_analysis,
        "config": {
            "batch_size": cfg.batch_size,
            "lr": cfg.lr,
            "image_size": [cfg.image_w, cfg.image_h],
            "dropout": cfg.dropout,
            "min_area": cfg.min_area,
            "losses": ["BCEWithLogits", "Dice"],
            "optimizer": "Adam",
            "scheduler": "ReduceLROnPlateau",
            "metrics": ["Validation Loss", "Precision", "Recall", "F1"],
        },
    }
    save_results(args.output_json, results)

    print("\n=== Comparison (ICDAR validation) ===")
    print(
        f"Baseline   : P={baseline_metrics['precision']:.4f} "
        f"R={baseline_metrics['recall']:.4f} F1={baseline_metrics['f1']:.4f}"
    )
    print(
        f"DL (final) : val_loss={final_icdar_eval['val_loss']:.4f} "
        f"P={final_icdar_eval['precision']:.4f} R={final_icdar_eval['recall']:.4f} F1={final_icdar_eval['f1']:.4f}"
    )
    print(f"Saved error analysis panels to: {error_analysis['directory']}")


if __name__ == "__main__":
    main()
