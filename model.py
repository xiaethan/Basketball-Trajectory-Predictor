"""Live free-throw model.

Training fits ShotVideoNet, a ResNet18 plus a two-layer GRU, on Basketball-51
clips. A folder ending in 1 is a make and a folder ending in 0 is a miss.
The network reads 8 frames and outputs the probability the shot goes in.

The webcam path uses YOLOv8 to follow the ball. OpenCV finds the face and
hands and starts the parabola only when the ball is up in a shooting pose,
so dribbles are ignored. RANSAC draws the arc. The same video network, if
models/model.pt is the trained ShotVideoNet, supplies the make probability.
The on-screen accuracy is how sure that call is. A live shot has no label,
so that number is not a score against ground truth.

Training writes:

    - models/model.pt: ShotVideoNet weights
    - models/shot_params.npz: threshold and clip settings

Held-out scoring writes data/processed/shot_model/.
"""

from __future__ import annotations

import csv
import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data" / "raw" / "Basketball_51 dataset"
ALL_DATA_GLOB = "Basketball_51*"
MODEL_PATH = ROOT / "models" / "model_v4_cut80.pt"
V5_MODEL_CANDIDATES = (
    ROOT / "models" / "model_v6_cut80.pt",
    ROOT / "models" / "model_v5_cut80.pt",
    ROOT / "models" / "model_v5_cut100.pt",
    ROOT / "models" / "model_v4_cut80.pt",
    ROOT / "models" / "model.pt",
)
PARAMS_PATH = ROOT / "models" / "shot_params.npz"
EVAL_DIR = ROOT / "data" / "processed" / "shot_model"
CLIP_FRAMES = 8
CLIP_SIZE = 160
V6_FRAMES = 8
V6_CACHE_FRAMES = 12
V6_RIM_FRAMES = 8
V6_RIM_SIZE = 96
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
CLIP_MEAN = 0.5
CLIP_STD = 0.5
YOLO26_DET_WEIGHTS = "yolo26s.pt"
YOLO26_POSE_WEIGHTS = "yolo26n-pose.pt"
RIM_YOLO_WEIGHTS = ROOT / "models" / "rim_yolo26n.pt"

FEATURE_NAMES = (
    "poly_a",
    "apex_y",
    "arrival_offset",
    "inlier_fraction",
)
KINEMATIC_FEATURE_NAMES = (
    "ball_detect_rate",
    "inlier_fraction",
    "poly_a",
    "apex_above_rim",
    "arrival_offset",
    "abs_arrival_offset",
    "entry_angle_norm",
    "release_vx_norm",
    "release_vy_norm",
    "end_dx_to_rim_norm",
    "end_dy_to_rim_norm",
    "rim_locked",
    "pose_detect_rate",
    "elbow_angle_norm",
    "elbow_delta_norm",
    "shoulder_angle_norm",
    "min_knee_angle_norm",
    "wrist_above_head_frac",
)
KINEMATIC_DIM = len(KINEMATIC_FEATURE_NAMES)
V6_KINEMATIC_FEATURE_NAMES = (
    "rim_locked",
    "rim_cx_norm",
    "rim_cy_norm",
    "rim_rad_norm",
    "shooter_dx_to_rim",
    "shooter_dist_to_rim",
    "pose_detect_rate",
    "elbow_angle_norm",
    "elbow_delta_norm",
    "shoulder_angle_norm",
    "min_knee_angle_norm",
    "wrist_above_head_frac",
    "rim_late_motion",
    "rim_top_bottom_ratio",
    "ball_detect_rate",
    "inlier_fraction",
    "arrival_offset",
    "entry_angle_norm",
)
V6_KIN_DIM = len(V6_KINEMATIC_FEATURE_NAMES)
RIM_MAKE_FRACTION = 0.70
MIN_POINTS = 6


class ShotVideoNet(nn.Module):
    """ResNet18 over the frames of a shot, then a GRU, then a make logit.

    About 11 million parameters. The frame tower sees the shooter and the
    ball; the GRU reads those frames in order.
    """

    def __init__(self):
        super().__init__()
        backbone = resnet18(weights=None)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.temporal = nn.GRU(512, 256, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        batch, frames, channels, height, width = clips.shape
        encoded = self.backbone(clips.reshape(batch * frames, channels, height, width))
        sequence, _hidden = self.temporal(encoded.reshape(batch, frames, -1))
        return self.head(sequence[:, -1]).squeeze(-1)


class ShotVideoNetV5(nn.Module):
    """Pretrained ResNet18 + frame-diff motion tower + BiGRU-Attention + YOLO26 kinematic fusion."""

    def __init__(self, pretrained: bool = True, kin_dim: int = KINEMATIC_DIM):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.motion_net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.temporal = nn.GRU(
            512 + 64,
            256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.25,
        )
        self.attn = nn.Sequential(
            nn.Linear(512, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.vis_proj = nn.Sequential(
            nn.Linear(1024, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.25),
        )
        self.visual_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )
        self.kin_dim = kin_dim
        self.register_buffer("kin_mean", torch.zeros(kin_dim, dtype=torch.float32))
        self.register_buffer("kin_std", torch.ones(kin_dim, dtype=torch.float32))
        self.kin_net = nn.Sequential(
            nn.Linear(kin_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 64),
            nn.ReLU(),
        )
        self.fusion_head = nn.Sequential(
            nn.Linear(256 + 64, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, clips: torch.Tensor, kinematics: torch.Tensor | None = None) -> torch.Tensor:
        batch, frames, channels, height, width = clips.shape
        spatial = self.backbone(clips.reshape(batch * frames, channels, height, width))
        spatial = spatial.reshape(batch, frames, -1)

        diffs = torch.zeros_like(clips)
        if frames > 1:
            diffs[:, 1:] = torch.abs(clips[:, 1:] - clips[:, :-1])
        motion = self.motion_net(diffs.reshape(batch * frames, channels, height, width))
        motion = motion.reshape(batch, frames, -1)

        seq, _ = self.temporal(torch.cat([spatial, motion], dim=-1))
        weights = torch.softmax(self.attn(seq), dim=1)
        attn_ctx = (weights * seq).sum(dim=1)
        vis_ctx = self.vis_proj(torch.cat([attn_ctx, seq[:, -1]], dim=-1))
        vis_logit = self.visual_head(vis_ctx)
        if kinematics is None:
            return vis_logit.squeeze(-1)

        kin_norm = (kinematics - self.kin_mean) / self.kin_std.clamp_min(1e-4)
        kin_ctx = self.kin_net(kin_norm)
        fused_logit = self.fusion_head(torch.cat([vis_ctx, kin_ctx], dim=-1))
        return (vis_logit + fused_logit).squeeze(-1)


def _make_motion_tower():
    return nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )


class ShotVideoNetV6(nn.Module):
    """Unified ResNet18 + Spatial Rim-RoI Pooling + Motion + BiGRU-Attn + Kinematic MLP."""

    def __init__(self, pretrained: bool = True, kin_dim: int = V6_KIN_DIM):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.motion_net = _make_motion_tower()
        self.rim_spatial_proj = nn.Sequential(
            nn.Linear(512, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.30),
        )
        self.temporal = nn.GRU(
            512 + 128 + 64,
            256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.30,
        )
        self.attn = nn.Sequential(nn.Linear(512, 128), nn.Tanh(), nn.Linear(128, 1))
        self.vis_proj = nn.Sequential(
            nn.Linear(1024, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.35),
        )
        self.global_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(128, 1),
        )

        self.kin_dim = kin_dim
        self.register_buffer("kin_mean", torch.zeros(kin_dim, dtype=torch.float32))
        self.register_buffer("kin_std", torch.ones(kin_dim, dtype=torch.float32))
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))
        self.kin_net = nn.Sequential(
            nn.Linear(kin_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 64),
            nn.ReLU(),
        )
        self.fusion_head = nn.Sequential(
            nn.Linear(256 + 64, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(128, 1),
        )

    def _backbone_grid(self, flat_imgs: torch.Tensor) -> torch.Tensor:
        x = self.backbone.conv1(flat_imgs)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        return x

    def forward(
        self,
        clips: torch.Tensor,
        rim_clips: torch.Tensor | None = None,
        kinematics: torch.Tensor | None = None,
        return_aux: bool = False,
    ):
        batch, frames, channels, height, width = clips.shape
        if kinematics is None:
            kin_tensor = torch.zeros((batch, self.kin_dim), dtype=clips.dtype, device=clips.device)
        else:
            kin_tensor = kinematics

        fmap = self._backbone_grid(clips.reshape(batch * frames, channels, height, width))
        _, ch_f, hf, wf = fmap.shape
        global_feat = self.backbone.avgpool(fmap).reshape(batch, frames, ch_f)

        # Differentiable Gaussian RoI pooling on layer4 grid centered on detected rim
        locked = kin_tensor[:, 0] > 0.5
        rx = torch.where(locked, kin_tensor[:, 1].clamp(0.05, 0.95), torch.full_like(kin_tensor[:, 1], 0.50))
        ry = torch.where(locked, kin_tensor[:, 2].clamp(0.05, 0.70), torch.full_like(kin_tensor[:, 2], 0.25))
        gx = (torch.arange(wf, device=clips.device, dtype=clips.dtype) + 0.5) / wf
        gy = (torch.arange(hf, device=clips.device, dtype=clips.dtype) + 0.5) / hf
        dist2 = (gx.view(1, 1, wf) - rx.view(batch, 1, 1)) ** 2 + (gy.view(1, hf, 1) - ry.view(batch, 1, 1)) ** 2
        roi_w = torch.softmax((-dist2 / (2.0 * (0.24 ** 2))).reshape(batch, hf * wf), dim=-1).reshape(batch, 1, 1, hf, wf)
        fmap_bt = fmap.reshape(batch, frames, ch_f, hf, wf)
        rim_pooled = (fmap_bt * roi_w).sum(dim=(-2, -1))  # (B, T, 512)
        rim_feat = self.rim_spatial_proj(rim_pooled)

        diffs = torch.zeros_like(clips)
        if frames > 1:
            diffs[:, 1:] = torch.abs(clips[:, 1:] - clips[:, :-1])
        motion = self.motion_net(diffs.reshape(batch * frames, channels, height, width)).reshape(batch, frames, -1)

        seq, _ = self.temporal(torch.cat([global_feat, rim_feat, motion], dim=-1))
        weights = torch.softmax(self.attn(seq), dim=1)
        attn_ctx = (weights * seq).sum(dim=1)
        vis_ctx = self.vis_proj(torch.cat([attn_ctx, seq[:, -1]], dim=-1))
        g_logit = self.global_head(vis_ctx).squeeze(-1)

        kin_norm = (kin_tensor - self.kin_mean) / self.kin_std.clamp_min(1e-4)
        kin_ctx = self.kin_net(kin_norm)
        fused_logit = self.fusion_head(torch.cat([vis_ctx, kin_ctx], dim=-1)).squeeze(-1)
        out_logit = fused_logit + 0.50 * g_logit
        if return_aux:
            return out_logit, g_logit, fused_logit
        return out_logit


def fit_parabola(xs, ys, n_iter=80, thresh=0.35, seed=0):
    """Fit y = a x^2 + b x + c with a short RANSAC loop.

    Coordinates are in rim radii. Returns (coefficients, inlier mask), or
    (None, None) when the points do not determine a curve.
    """
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    n = len(xs)
    if n < 3 or np.ptp(xs) < 1e-3:
        return None, None
    rng = np.random.default_rng(seed)
    best_inliers = None
    best_count = -1
    for _ in range(n_iter):
        idx = rng.choice(n, size=3, replace=False)
        if np.unique(np.round(xs[idx], 2)).size < 2:
            continue
        try:
            coef = np.polyfit(xs[idx], ys[idx], 2)
        except np.linalg.LinAlgError:
            continue
        residual = np.abs(ys - np.polyval(coef, xs))
        inliers = residual < thresh
        count = int(inliers.sum())
        if count > best_count:
            best_count = count
            best_inliers = inliers
    if best_inliers is None or best_count < 3:
        return None, None
    try:
        coef = np.polyfit(xs[best_inliers], ys[best_inliers], 2)
    except np.linalg.LinAlgError:
        return None, None
    return coef, best_inliers


def _descending_offset(coef, last_x):
    """Horizontal position, in rim radii, where the arc crosses rim height."""
    a, b, c = (float(v) for v in coef)
    if abs(a) < 1e-8:
        return None
    disc = b * b - 4.0 * a * c
    if disc < 0:
        return None
    root = np.sqrt(disc)
    roots = ((-b + root) / (2.0 * a), (-b - root) / (2.0 * a))
    apex = -b / (2.0 * a)
    if last_x >= apex:
        side = [r for r in roots if r >= apex - 1e-6]
    else:
        side = [r for r in roots if r <= apex + 1e-6]
    pool = side or list(roots)
    return float(min(pool, key=lambda r: abs(r - last_x)))


def trajectory_features(xs, ys, rim, seed=0):
    """Rim-normalized parabola features for one ball track.

    xs and ys are pixel coordinates. rim is {cx, cy, radius}.
    """
    radius = float(rim["radius"])
    if radius < 1.0:
        return None
    dx = (np.asarray(xs, dtype=float) - rim["cx"]) / radius
    dy = (np.asarray(ys, dtype=float) - rim["cy"]) / radius
    coef, inliers = fit_parabola(dx, dy, seed=seed)
    if coef is None:
        return None
    a, b, _c = (float(v) for v in coef)
    if abs(a) < 1e-8 or abs(a) > 8.0 or abs(b) > 40.0:
        return None
    apex_y = float(np.polyval(coef, -b / (2.0 * a)))
    offset = _descending_offset(coef, float(dx[-1]))
    if offset is None or abs(offset) > 8.0:
        return None
    features = np.array(
        [a, apex_y, float(offset), float(inliers.mean())],
        dtype=np.float32,
    )
    return {"features": features, "coef": coef, "offset": offset, "inliers": inliers}


def is_make(offset, fraction=RIM_MAKE_FRACTION):
    return offset is not None and abs(offset) <= fraction


def _counts(predicted, actual):
    predicted = predicted.astype(bool)
    actual = actual.astype(bool)
    right_makes = int(np.sum(predicted & actual))
    right_misses = int(np.sum(~predicted & ~actual))
    wrong_makes = int(np.sum(predicted & ~actual))
    wrong_misses = int(np.sum(~predicted & actual))
    precision = right_makes / (right_makes + wrong_makes) if right_makes + wrong_makes else 0.0
    recall = right_makes / (right_makes + wrong_misses) if right_makes + wrong_misses else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    majority = float(max(np.mean(actual), 1.0 - np.mean(actual))) if len(actual) else 0.0
    return {
        "shots": int(len(actual)),
        "right_makes": right_makes,
        "right_misses": right_misses,
        "wrong_makes": wrong_makes,
        "wrong_misses": wrong_misses,
        "accuracy": float(np.mean(predicted == actual)) if len(actual) else 0.0,
        "precision_make": float(precision),
        "recall_make": float(recall),
        "f1_make": float(f1),
        "majority_baseline": majority,
    }


def training_device():
    """Use CUDA, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _labeled_clips(root=DATA_ROOT):
    """Basketball-51 clips. A folder ending in 1 is a make, ending in 0 is a miss."""
    rows = []
    if not root.is_dir():
        raise FileNotFoundError(f"Labeled clips not found: {root}")
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv"}:
            continue
        name = path.parent.name.lower()
        if name.endswith("1"):
            rows.append((path, 1.0))
        elif name.endswith("0"):
            rows.append((path, 0.0))
    if len(rows) < 8:
        raise RuntimeError(f"Need labeled shot clips in {root}. Found {len(rows)}.")
    return rows


def _shot_type(path):
    name = Path(path).parent.name.lower()
    return name[:-1] if name.endswith(("0", "1")) else name


def _split_rows(seed=0):
    """Same 85/15 split training uses, so the scored clips were not fit."""
    rows = _labeled_clips()
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    split = int(0.85 * len(order))
    train_rows = [rows[int(i)] for i in order[:split]]
    test_rows = [rows[int(i)] for i in order[split:]]
    return train_rows, test_rows


def _all_labeled_clips():
    """All Basketball-51 chunks under data/raw/Basketball_51*."""
    rows = []
    for chunk in sorted((ROOT / "data" / "raw").glob(ALL_DATA_GLOB)):
        if not chunk.is_dir():
            continue
        for path in sorted(chunk.rglob("*")):
            if path.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv"}:
                continue
            name = path.parent.name.lower()
            if name.endswith("1"):
                rows.append((path, 1.0))
            elif name.endswith("0"):
                rows.append((path, 0.0))
    if len(rows) < 8:
        raise RuntimeError(f"Need labeled shot clips in {ROOT / 'data' / 'raw'}. Found {len(rows)}.")
    return rows


def _split_rows_v6(seed=0):
    """Full 10,311-clip 85/15 split preserving Iteration 5's held-out 514 clips strictly in test."""
    base_train, base_test = _split_rows(seed=seed)
    extra_rows = [
        (p, y)
        for p, y in _all_labeled_clips()
        if p.parent.parent != DATA_ROOT
    ]
    rng = np.random.default_rng(seed + 6)
    order = rng.permutation(len(extra_rows))
    split = int(0.85 * len(order))
    extra_train = [extra_rows[int(i)] for i in order[:split]]
    extra_test = [extra_rows[int(i)] for i in order[split:]]
    return base_train + extra_train, base_test + extra_test, base_test


def describe_model():
    """Architecture counts. These do not depend on a saved checkpoint."""
    net = ShotVideoNet()
    parameters = sum(parameter.numel() for parameter in net.parameters())
    return {
        "name": "ShotVideoNet",
        "parameters": int(parameters),
        "frames": CLIP_FRAMES,
        "size": CLIP_SIZE,
        "backbone": "resnet18, weights=None",
        "temporal": "GRU 512 -> 256, 2 layers, dropout 0.2",
        "head": "Linear 256 -> 128 -> 1",
        "threshold": 0.5,
        "device": str(training_device()),
    }


def dataset_summary(seed=0, out_dir=EVAL_DIR):
    """Write clip counts and the held-out majority-class baseline."""
    train_rows, test_rows = _split_rows(seed)
    rows = train_rows + test_rows
    by_type = {}
    for path, label in rows:
        bucket = by_type.setdefault(_shot_type(path), {"makes": 0, "misses": 0})
        bucket["makes" if label == 1.0 else "misses"] += 1
    test_makes = sum(label == 1.0 for _, label in test_rows)
    test_misses = len(test_rows) - test_makes
    summary = {
        "clips": len(rows),
        "train_clips": len(train_rows),
        "held_out_clips": len(test_rows),
        "makes": sum(label == 1.0 for _, label in rows),
        "misses": sum(label == 0.0 for _, label in rows),
        "held_out_makes": test_makes,
        "held_out_misses": test_misses,
        "majority_baseline": max(test_makes, test_misses) / len(test_rows),
        "by_type": by_type,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "dataset_counts.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["shot_type", "makes", "misses", "clips"])
        writer.writeheader()
        for shot_type in sorted(by_type):
            makes = by_type[shot_type]["makes"]
            misses = by_type[shot_type]["misses"]
            writer.writerow({
                "shot_type": shot_type,
                "makes": makes,
                "misses": misses,
                "clips": makes + misses,
            })
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def read_clip(path, n_frames=CLIP_FRAMES, size=CLIP_SIZE):
    """Sample frames evenly through one clip and scale them to [-1, 1]."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return None
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    indexes = np.linspace(0, max(count - 1, 0), n_frames).astype(int)
    frames = []
    for index in indexes:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok:
            continue
        frame = cv2.cvtColor(cv2.resize(frame, (size, size)), cv2.COLOR_BGR2RGB)
        frames.append(frame)
    capture.release()
    if not frames:
        return None
    while len(frames) < n_frames:
        frames.append(frames[-1])
    clip = np.stack(frames[:n_frames]).astype(np.float32) / 255.0
    clip = (clip - CLIP_MEAN) / CLIP_STD
    return np.transpose(clip, (0, 3, 1, 2))


def _load_batch(rows):
    clips = []
    labels = []
    for path, label in rows:
        clip = read_clip(path)
        if clip is None:
            continue
        clips.append(clip)
        labels.append(label)
    if not clips:
        return None, None
    return np.stack(clips), np.asarray(labels, dtype=np.float32)


def train(epochs=8, seed=0, batch_size=4, model_path=MODEL_PATH, params_path=PARAMS_PATH):
    """Train the video model on Basketball-51 and save the weights.

    Eight epochs over the full clip set is about one to two hours on MPS.
    The previous model was a tiny layer on a few hundred synthetic numbers,
    which is why that version finished in seconds.
    """
    device = training_device()
    train_rows, test_rows = _split_rows(seed)
    rows = train_rows + test_rows
    rng = np.random.default_rng(seed)
    print(
        f"Training ShotVideoNet on {device}: {len(train_rows)} clips, {epochs} epochs. "
        "Expect about one to two hours. The first batch line appears after a few clips are read.",
        flush=True,
    )

    torch.manual_seed(seed)
    net = ShotVideoNet().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    losses = []
    clock = __import__("time").perf_counter()

    for epoch in range(epochs):
        epoch_rows = [train_rows[int(i)] for i in rng.permutation(len(train_rows))]
        total = 0.0
        count = 0
        net.train()
        batches = range(0, len(epoch_rows), batch_size)
        for step, start in enumerate(batches, start=1):
            clips, labels = _load_batch(epoch_rows[start:start + batch_size])
            if clips is None:
                continue
            batch = torch.tensor(clips, device=device)
            target = torch.tensor(labels, device=device)
            optimizer.zero_grad()
            loss = loss_fn(net(batch), target)
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu()) * len(labels)
            count += len(labels)
            if step == 1 or step % 50 == 0:
                print(f"  epoch {epoch + 1}  batch {step}  clips {count}", flush=True)
        epoch_loss = total / max(count, 1)
        losses.append(epoch_loss)
        minutes = (__import__("time").perf_counter() - clock) / 60
        print(f"epoch {epoch + 1}/{epochs}  loss {epoch_loss:.4f}  {minutes:.1f} min", flush=True)

    net.eval()
    predicted = []
    actual = []
    with torch.no_grad():
        for start in range(0, len(test_rows), batch_size):
            clips, labels = _load_batch(test_rows[start:start + batch_size])
            if clips is None:
                continue
            batch = torch.tensor(clips, device=device)
            probs = torch.sigmoid(net(batch)).detach().cpu().numpy()
            predicted.append(probs >= 0.5)
            actual.append(labels)
    report = _counts(np.concatenate(predicted), np.concatenate(actual))
    report["train_loss"] = losses[-1]
    report["losses"] = losses
    report["device"] = str(device)
    report["epochs"] = epochs
    report["clips"] = len(rows)
    net.cpu()

    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "frames": CLIP_FRAMES, "size": CLIP_SIZE}, model_path)
    np.savez(
        params_path,
        threshold=np.float32(0.5),
        frames=np.int32(CLIP_FRAMES),
        size=np.int32(CLIP_SIZE),
        mean=np.float32(CLIP_MEAN),
        std=np.float32(CLIP_STD),
        rim_make_fraction=np.float32(RIM_MAKE_FRACTION),
    )
    report["model_path"] = str(model_path)
    report["params_path"] = str(params_path)
    return report


# def load_shot_model(model_path=MODEL_PATH, params_path=PARAMS_PATH):
#     if not model_path.is_file() or not params_path.is_file():
#         raise FileNotFoundError("Train the shot model first. Run the Train cell in main.ipynb.")
#     checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
#     state = checkpoint.get("state_dict", {})
#     if not any(key.startswith("backbone.") for key in state):
#         raise FileNotFoundError(
#             "models/model.pt is the small 705-parameter network from the fast run, "
#             "not ShotVideoNet. Run the Train cell. The video checkpoint is about 45 MB."
#         )
#     net = ShotVideoNet()
#     net.load_state_dict(state)
#     net.eval()
#     params = np.load(params_path, allow_pickle=False)
#     return net, {key: params[key] for key in params.files}

def default_model_path():
    for candidate in V5_MODEL_CANDIDATES:
        if candidate.is_file():
            return candidate
    return MODEL_PATH


def load_shot_model(model_path=None, params_path=PARAMS_PATH):
    resolved = default_model_path() if model_path is None else Path(model_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {resolved}")
    checkpoint = torch.load(resolved, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", {})
    arch = checkpoint.get("arch")
    if arch == "ShotVideoNetV6" or "rim_backbone.conv1.weight" in state:
        kin_dim = int(checkpoint.get("kin_dim", V6_KIN_DIM))
        net = ShotVideoNetV6(pretrained=False, kin_dim=kin_dim)
    elif arch == "ShotVideoNetV5" or "motion_net.0.weight" in state:
        kin_dim = int(checkpoint.get("kin_dim", KINEMATIC_DIM))
        net = ShotVideoNetV5(pretrained=False, kin_dim=kin_dim)
    else:
        net = ShotVideoNet()
    net.load_state_dict(state)
    net.eval()
    if params_path.is_file():
        loaded = np.load(params_path, allow_pickle=False)
        params = {key: loaded[key] for key in loaded.files}
    else:
        params = {"threshold": np.float32(0.5)}
    params.setdefault("threshold", np.float32(checkpoint.get("threshold", 0.5)))
    if isinstance(net, ShotVideoNetV6):
        params["arch"] = "ShotVideoNetV6"
    elif isinstance(net, ShotVideoNetV5):
        params["arch"] = "ShotVideoNetV5"
    else:
        params["arch"] = "ShotVideoNet"
    params["model_path"] = str(resolved)
    if "frames" in checkpoint:
        params["frames"] = np.int32(checkpoint["frames"])
    if "size" in checkpoint:
        params["size"] = np.int32(checkpoint["size"])
    if "rim_frames" in checkpoint:
        params["rim_frames"] = np.int32(checkpoint["rim_frames"])
    if "rim_size" in checkpoint:
        params["rim_size"] = np.int32(checkpoint["rim_size"])
    return net, params


def _middle_frame(path, size=CLIP_SIZE):
    capture = cv2.VideoCapture(str(path))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    capture.set(cv2.CAP_PROP_POS_FRAMES, count // 2)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        return None
    return cv2.resize(frame, (size * 2, size * 2))


def evaluate(seed=0, batch_size=4, out_dir=EVAL_DIR, examples=8):
    """Score the held-out Basketball-51 clips and write the results.

    Writes metrics.json, predictions.csv, and a few labeled example frames
    under data/processed/shot_model/. The split matches training, seed 0.
    """
    net, params = load_shot_model()
    device = training_device()
    net = net.to(device)
    _train_rows, test_rows = _split_rows(seed)
    threshold = float(params.get("threshold", 0.5))
    records = []
    print(f"Scoring {len(test_rows)} held-out clips on {device}", flush=True)

    net.eval()
    with torch.no_grad():
        for start in range(0, len(test_rows), batch_size):
            chunk = test_rows[start:start + batch_size]
            clips = []
            kept = []
            for path, label in chunk:
                clip = read_clip(path)
                if clip is None:
                    continue
                clips.append(clip)
                kept.append((path, label))
            if not clips:
                continue
            batch = torch.tensor(np.stack(clips), device=device)
            probabilities = torch.sigmoid(net(batch)).detach().cpu().numpy()
            for (path, label), probability in zip(kept, probabilities):
                probability = float(probability)
                predicted = probability >= threshold
                records.append({
                    "clip": str(path.relative_to(ROOT)),
                    "shot_type": _shot_type(path),
                    "label": "make" if label == 1.0 else "miss",
                    "probability": round(probability, 4),
                    "prediction": "make" if predicted else "miss",
                    "correct": int(predicted == (label == 1.0)),
                })
            done = min(start + batch_size, len(test_rows))
            if done == batch_size or done % 100 == 0 or done == len(test_rows):
                print(f"  scored {done}/{len(test_rows)}", flush=True)

    if not records:
        raise RuntimeError("No held-out clips could be read.")

    predicted = np.array([row["prediction"] == "make" for row in records])
    actual = np.array([row["label"] == "make" for row in records])
    probabilities = np.array([row["probability"] for row in records], dtype=float)
    report = _counts(predicted, actual)
    report["mean_probability_makes"] = float(probabilities[actual].mean()) if actual.any() else 0.0
    report["mean_probability_misses"] = float(probabilities[~actual].mean()) if (~actual).any() else 0.0
    report["threshold"] = threshold
    report["device"] = str(device)
    by_type = {}
    for shot_type in sorted({row["shot_type"] for row in records}):
        chosen = [row for row in records if row["shot_type"] == shot_type]
        type_predicted = np.array([row["prediction"] == "make" for row in chosen])
        type_actual = np.array([row["label"] == "make" for row in chosen])
        by_type[shot_type] = _counts(type_predicted, type_actual)
    report["by_type"] = by_type

    out_dir.mkdir(parents=True, exist_ok=True)
    example_dir = out_dir / "examples"
    example_dir.mkdir(parents=True, exist_ok=True)
    for stale in example_dir.glob("*.jpg"):
        stale.unlink()
    groups = {
        "right_make": [row for row in records if row["label"] == "make" and row["correct"]],
        "right_miss": [row for row in records if row["label"] == "miss" and row["correct"]],
        "wrong_make": [row for row in records if row["label"] == "miss" and not row["correct"]],
        "wrong_miss": [row for row in records if row["label"] == "make" and not row["correct"]],
    }
    saved = []
    per_group = max(1, examples // 4)
    for name, group in groups.items():
        group = sorted(group, key=lambda row: abs(row["probability"] - 0.5), reverse=True)
        for row in group[:per_group]:
            frame = _middle_frame(ROOT / row["clip"])
            if frame is None:
                continue
            caption = f"{name}  P(make)={row['probability']:.2f}  label={row['label']}"
            cv2.putText(frame, caption, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            filename = f"{name}_{Path(row['clip']).stem}.jpg"
            cv2.imwrite(str(example_dir / filename), frame)
            saved.append(str((example_dir / filename).relative_to(ROOT)))
    report["examples"] = saved

    metrics_path = out_dir / "metrics.json"
    predictions_path = out_dir / "predictions.csv"
    public = {key: value for key, value in report.items() if key != "by_type"}
    public["by_type"] = by_type
    metrics_path.write_text(json.dumps(public, indent=2) + "\n")
    with predictions_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["clip", "shot_type", "label", "probability", "prediction", "correct"])
        writer.writeheader()
        writer.writerows(records)
    report["metrics_path"] = str(metrics_path.relative_to(ROOT))
    report["predictions_path"] = str(predictions_path.relative_to(ROOT))
    return report


# def frames_to_clip(frames):
#     """Turn recent BGR camera frames into the network's clip tensor layout."""
#     size = CLIP_SIZE
#     chosen = frames if len(frames) <= CLIP_FRAMES else [frames[int(i)] for i in np.linspace(0, len(frames) - 1, CLIP_FRAMES)]
#     images = []
#     for frame in chosen:
#         image = cv2.cvtColor(cv2.resize(frame, (size, size)), cv2.COLOR_BGR2RGB)
#         images.append(image.astype(np.float32) / 255.0)
#     while len(images) < CLIP_FRAMES:
#         images.append(images[-1])
#     clip = np.stack(images[:CLIP_FRAMES])
#     clip = (clip - CLIP_MEAN) / CLIP_STD
#     return np.transpose(clip, (0, 3, 1, 2))

def frames_to_clip(frames, n_frames=CLIP_FRAMES, size=CLIP_SIZE):
    """Turn recent BGR camera frames into the network's clip tensor layout."""
    chosen = frames if len(frames) <= n_frames else [frames[int(i)] for i in np.linspace(0, len(frames) - 1, n_frames)]
    images = []
    for frame in chosen:
        resized = frame if frame.shape[:2] == (size, size) else cv2.resize(frame, (size, size))
        image = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        images.append(image.astype(np.float32) / 255.0)
    while len(images) < n_frames:
        images.append(images[-1])
    clip = np.stack(images[:n_frames])
    clip = np.transpose(clip, (0, 3, 1, 2))
    return (clip - IMAGENET_MEAN) / IMAGENET_STD


def extract_rim_crop_sequence(
    frames,
    rim=None,
    n_frames=V6_RIM_FRAMES,
    size=V6_RIM_SIZE,
):
    """Crop a tight rim+net window across the final `n_frames` of a shot clip."""
    tail = frames[-min(len(frames), n_frames):] if frames else []
    if not tail:
        return np.zeros((n_frames, size, size, 3), dtype=np.uint8)
    while len(tail) < n_frames:
        tail = [tail[0]] + list(tail)
    fh, fw = tail[0].shape[:2]
    if rim is not None:
        rad = max(14.0, float(rim["radius"]))
        cx = float(rim["cx"])
        cy = float(rim["cy"])
        x1 = int(max(0, round(cx - 3.3 * rad)))
        x2 = int(min(fw, round(cx + 3.3 * rad)))
        y1 = int(max(0, round(cy - 2.3 * rad)))
        y2 = int(min(fh, round(cy + 3.5 * rad)))
    else:
        x1, x2 = int(0.18 * fw), int(0.82 * fw)
        y1, y2 = 0, int(0.52 * fh)
    if x2 - x1 < 24:
        mid = int(0.5 * (x1 + x2))
        x1, x2 = max(0, mid - 24), min(fw, mid + 24)
    if y2 - y1 < 24:
        mid = int(0.5 * (y1 + y2))
        y1, y2 = max(0, mid - 24), min(fh, mid + 24)
    crops = []
    for f in tail[:n_frames]:
        crop = f[y1:y2, x1:x2]
        if crop.size == 0:
            crop = f
        crops.append(cv2.resize(crop, (size, size)))
    return np.stack(crops).astype(np.uint8)


def predict_clip(frames, net, params, device=None, kinematics=None, rim=None, return_logit=False):
    """Return P(make) (temperature-calibrated for V6) and threshold flag."""
    if device is None:
        device = training_device()
    net = net.to(device)
    default_f = V6_FRAMES if isinstance(net, ShotVideoNetV6) else CLIP_FRAMES
    n_frames = int(params.get("frames", default_f))
    size = int(params.get("size", CLIP_SIZE))
    clip = torch.tensor(frames_to_clip(frames, n_frames=n_frames, size=size), device=device).unsqueeze(0)
    with torch.no_grad():
        if isinstance(net, ShotVideoNetV6):
            kin_tensor = None
            if kinematics is not None:
                kin_tensor = torch.tensor(np.asarray(kinematics, dtype=np.float32), device=device).unsqueeze(0)
            raw_logit = float(net(clip, None, kin_tensor).item())
            temp = max(0.25, float(net.temperature.item()))
            cal_logit = raw_logit / temp
            probability = float(1.0 / (1.0 + np.exp(-cal_logit)))
        elif isinstance(net, ShotVideoNetV5):
            kin_tensor = None
            if kinematics is not None:
                kin_tensor = torch.tensor(
                    np.asarray(kinematics, dtype=np.float32),
                    device=device,
                ).unsqueeze(0)
            cal_logit = float(net(clip, kin_tensor).item())
            probability = float(1.0 / (1.0 + np.exp(-cal_logit)))
        else:
            cal_logit = float(net(clip).item())
            probability = float(1.0 / (1.0 + np.exp(-cal_logit)))
    flag = probability >= float(params["threshold"])
    if return_logit:
        return probability, flag, cal_logit
    return probability, flag


TORSO_LINKS = ((5, 6), (11, 12), (5, 11), (6, 12))
ARM_LINKS = ((5, 7), (7, 9), (6, 8), (8, 10))
LEG_LINKS = ((11, 13), (13, 15), (12, 14), (14, 16))


def _joint_angle(a, b, c):
    """Angle in degrees at vertex b formed by segments ba and bc."""
    ba = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    bc = np.asarray(c, dtype=float) - np.asarray(b, dtype=float)
    norm = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if norm < 1e-6:
        return None
    cos_theta = float(np.clip(np.dot(ba, bc) / norm, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def _extract_poses(pose_result):
    """Parse person bounding boxes and 17 COCO keypoints from one YOLO-pose result."""
    if pose_result is None or pose_result.boxes is None or len(pose_result.boxes) == 0:
        return []
    boxes = pose_result.boxes.xyxy.cpu().numpy()
    if pose_result.keypoints is None or pose_result.keypoints.xy is None:
        return [
            {"box": tuple(float(v) for v in box), "kps": None, "conf": None}
            for box in boxes
        ]
    kps_xy = pose_result.keypoints.xy.cpu().numpy()
    if pose_result.keypoints.conf is not None:
        kps_conf = pose_result.keypoints.conf.cpu().numpy()
    else:
        kps_conf = np.ones(kps_xy.shape[:2], dtype=np.float32)
    poses = []
    for box, xy, cf in zip(boxes, kps_xy, kps_conf):
        poses.append({
            "box": tuple(float(v) for v in box),
            "kps": np.asarray(xy, dtype=np.float32),
            "conf": np.asarray(cf, dtype=np.float32),
        })
    return poses


def _person_head_zone(box, kps=None, conf=None, min_conf=0.25):
    """Return (hx, hy, radius) estimating a person's head circle for ball disambiguation."""
    x1, y1, x2, y2 = (float(v) for v in box)
    box_h = max(1.0, y2 - y1)
    box_w = max(1.0, x2 - x1)
    if kps is not None and conf is not None:
        face_pts = [kps[idx] for idx in range(5) if conf[idx] >= min_conf]
        if face_pts:
            pts = np.asarray(face_pts, dtype=float)
            hx = float(pts[:, 0].mean())
            hy = float(pts[:, 1].mean())
            if conf[3] < min_conf and conf[4] < min_conf:
                hy -= 0.03 * box_h
            spans = []
            if conf[3] >= min_conf and conf[4] >= min_conf:
                spans.append(0.75 * float(np.linalg.norm(kps[3] - kps[4])))
            if conf[1] >= min_conf and conf[2] >= min_conf:
                spans.append(1.45 * float(np.linalg.norm(kps[1] - kps[2])))
            if conf[5] >= min_conf and conf[6] >= min_conf:
                spans.append(0.36 * float(np.linalg.norm(kps[5] - kps[6])))
            radius = max(spans) if spans else 0.12 * box_h
            radius = float(np.clip(radius, max(12.0, 0.07 * box_h), 0.20 * box_h))
            return hx, hy, radius
    hx = 0.5 * (x1 + x2)
    hy = y1 + 0.13 * box_h
    radius = max(14.0, min(0.14 * box_h, 0.42 * box_w))
    return float(hx), float(hy), float(radius)


def _orange_ratio(frame, box):
    """Fraction of pixels inside box matching basketball orange/brown leather hues."""
    height, width = frame.shape[:2]
    x1 = max(0, int(box[0]))
    y1 = max(0, int(box[1]))
    x2 = min(width, int(box[2]))
    y2 = min(height, int(box[3]))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return 0.0
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (2, 75, 50), (26, 255, 255))
    return float(np.mean(mask > 0))


class BallTracker:
    """Velocity-gated basketball tracker with pose-guided head-false-positive rejection."""

    def __init__(self):
        self.center = None
        self.vx = 0.0
        self.vy = 0.0
        self.missed = 0
        self.head_rejected = 0

    def reset(self):
        self.center = None
        self.vx = 0.0
        self.vy = 0.0
        self.missed = 0

    def predicted(self):
        if self.center is None or self.missed > 5:
            return None
        return (self.center[0] + self.vx, self.center[1] + self.vy + 0.55)

    def _on_miss(self):
        self.missed += 1
        if self.center is not None and self.missed <= 5:
            self.center = (self.center[0] + self.vx, self.center[1] + self.vy + 0.55)
        elif self.missed > 10:
            self.reset()
        return None

    def update(self, frame, det_result, poses=None, det_people=None, conf_min=0.16, strict_conf=0.20):
        self.head_rejected = 0
        if det_result is None or det_result.boxes is None or len(det_result.boxes) == 0:
            return self._on_miss()
        names = det_result.names
        ball_ids = [index for index, name in names.items() if name == "sports ball"]
        if not ball_ids:
            return self._on_miss()

        boxes = det_result.boxes
        keep = boxes.cls.cpu().numpy().astype(int) == ball_ids[0]
        if not np.any(keep):
            return self._on_miss()

        xyxy = boxes.xyxy.cpu().numpy()[keep]
        confs = boxes.conf.cpu().numpy()[keep] if boxes.conf is not None else np.ones(len(xyxy), dtype=float)

        frame_h, _frame_w = frame.shape[:2]
        scale = max(0.5, frame_h / 720.0)
        head_zones = []
        wrists = []
        for pose in (poses or []):
            head_zones.append(_person_head_zone(pose["box"], pose.get("kps"), pose.get("conf")))
            kps, cf = pose.get("kps"), pose.get("conf")
            if kps is not None and cf is not None:
                for idx in (9, 10):
                    if cf[idx] >= 0.25:
                        wrists.append((float(kps[idx, 0]), float(kps[idx, 1])))
        for pbox in (det_people or []):
            px = 0.5 * (pbox[0] + pbox[2])
            if not any(abs(px - hx) < 1.5 * hr for hx, _hy, hr in head_zones):
                head_zones.append(_person_head_zone(pbox))

        pred = self.predicted()
        speed = float(np.hypot(self.vx, self.vy))
        gate = (140.0 + 35.0 * self.missed) * scale

        best_score = -1e9
        best_center = None
        for box, conf in zip(xyxy, confs):
            x1, y1, x2, y2 = (float(v) for v in box)
            w = x2 - x1
            h = y2 - y1
            if min(w, h) < 4.0 or max(w, h) > 0.24 * frame_h:
                continue
            aspect = max(w, h) / max(1.0, min(w, h))
            if aspect > 1.85:
                continue

            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            orange = _orange_ratio(frame, (x1, y1, x2, y2))
            near_wrist = any(np.hypot(cx - wx, cy - wy) < 48.0 * scale for wx, wy in wrists)

            in_head = False
            for hx, hy, hr in head_zones:
                if np.hypot(cx - hx, cy - hy) < 0.98 * hr:
                    continuing = pred is not None and np.hypot(cx - pred[0], cy - pred[1]) < 0.95 * hr and speed > 2.2 * scale
                    wrist_hold = any(np.hypot(cx - wx, cy - wy) < 1.35 * hr for wx, wy in wrists)
                    high_conf_ball = float(conf) >= 0.45 and (orange >= 0.06 or float(conf) >= 0.65)
                    if not (high_conf_ball or (continuing and (orange >= 0.06 or float(conf) >= 0.30)) or (wrist_hold and orange >= 0.08 and float(conf) >= 0.24)):
                        in_head = True
                        break
            if in_head:
                self.head_rejected += 1
                continue

            if pred is not None:
                dist = float(np.hypot(cx - pred[0], cy - pred[1]))
                if dist > gate:
                    continue
                score = float(conf) + 0.25 * orange - 0.002 * dist
            else:
                if float(conf) < strict_conf and not (float(conf) >= conf_min and (orange >= 0.08 or near_wrist)):
                    continue
                score = float(conf) + 0.30 * orange + (0.15 if near_wrist else 0.0)

            if score > best_score:
                best_score = score
                best_center = (cx, cy)

        if best_center is None:
            return self._on_miss()

        if self.center is not None and self.missed <= 5:
            dt_steps = max(1, self.missed + 1)
            new_vx = (best_center[0] - self.center[0]) / dt_steps
            new_vy = (best_center[1] - self.center[1]) / dt_steps
            self.vx = 0.6 * new_vx + 0.4 * self.vx
            self.vy = 0.6 * new_vy + 0.4 * self.vy
        else:
            self.vx = 0.0
            self.vy = 0.0
        self.center = best_center
        self.missed = 0
        return best_center


class PoseTracker:
    """Tracks full-body stick-figure keypoints and shooting biomechanics."""

    def __init__(self, alpha=0.65):
        self.alpha = alpha
        self.shooter_box = None
        self.kps = None
        self.conf = None
        self.all_poses = []
        self.prev_wrist_y = None
        self.wrist_vy = 0.0
        self.missed = 0

    def reset(self):
        self.shooter_box = None
        self.kps = None
        self.conf = None
        self.prev_wrist_y = None
        self.wrist_vy = 0.0
        self.missed = 0

    def update(self, poses, ball_center=None, det_people=None, fresh=True):
        if not fresh and self.shooter_box is not None and self.kps is not None:
            return self.kinematics(ball_center)
        self.all_poses = poses or []
        if not self.all_poses:
            self.missed += 1
            if self.missed > 12:
                self.reset()
            if det_people:
                if ball_center is not None:
                    self.shooter_box = _shooter_box(det_people, ball_center)
                elif self.shooter_box is None:
                    self.shooter_box = max(det_people, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            return None

        def pose_score(pose):
            x1, y1, x2, y2 = pose["box"]
            cx = 0.5 * (x1 + x2)
            cy = y1 + 0.35 * (y2 - y1)
            dist_ball = float(np.hypot(cx - ball_center[0], cy - ball_center[1])) if ball_center is not None else 0.0
            if self.shooter_box is not None:
                pcx = 0.5 * (self.shooter_box[0] + self.shooter_box[2])
                pcy = self.shooter_box[1] + 0.35 * (self.shooter_box[3] - self.shooter_box[1])
                dist_prev = float(np.hypot(cx - pcx, cy - pcy))
            else:
                dist_prev = 0.0
            raise_bonus = 0.0
            kps, cf = pose.get("kps"), pose.get("conf")
            if kps is not None and cf is not None and cf[5] >= 0.25 and cf[6] >= 0.25:
                sh_y = 0.5 * (kps[5, 1] + kps[6, 1])
                if (cf[9] >= 0.25 and kps[9, 1] < sh_y) or (cf[10] >= 0.25 and kps[10, 1] < sh_y):
                    raise_bonus = 120.0
            return dist_ball + 0.35 * dist_prev - raise_bonus - 0.1 * (y2 - y1)

        chosen = min(self.all_poses, key=pose_score)
        self.shooter_box = chosen["box"]
        new_kps = chosen.get("kps")
        new_conf = chosen.get("conf")
        if new_kps is not None and new_conf is not None:
            if self.kps is None or self.missed > 4:
                self.kps = new_kps.copy()
                self.conf = new_conf.copy()
            else:
                valid = new_conf >= 0.15
                self.kps[valid] = self.alpha * new_kps[valid] + (1.0 - self.alpha) * self.kps[valid]
                self.conf = np.where(valid, np.maximum(new_conf, 0.5 * self.conf), self.conf * 0.65)
        self.missed = 0
        metrics = self.kinematics(ball_center)
        if metrics is not None and metrics["wrist_pt"] is not None:
            wy = metrics["wrist_pt"][1]
            if self.prev_wrist_y is not None:
                self.wrist_vy = 0.6 * (wy - self.prev_wrist_y) + 0.4 * self.wrist_vy
            self.prev_wrist_y = wy
            metrics["wrist_vy"] = float(self.wrist_vy)
        return metrics

    def kinematics(self, ball_center=None, min_conf=0.25):
        if self.kps is None or self.conf is None or self.shooter_box is None:
            return None
        kps, cf = self.kps, self.conf
        sides = []
        for name, (sh, el, wr) in (("left", (5, 7, 9)), ("right", (6, 8, 10))):
            if cf[wr] >= min_conf and cf[sh] >= min_conf:
                dist = float(np.hypot(kps[wr, 0] - ball_center[0], kps[wr, 1] - ball_center[1])) if ball_center is not None else 0.0
                sides.append((kps[wr, 1] + 0.25 * dist, name, sh, el, wr))
        if sides:
            _, side_name, sh, el, wr = min(sides, key=lambda item: item[0])
            elbow_angle = _joint_angle(kps[sh], kps[el], kps[wr]) if cf[el] >= min_conf else None
            wrist_pt = (float(kps[wr, 0]), float(kps[wr, 1]))
            hip_idx = 11 if side_name == "left" else 12
            shoulder_angle = _joint_angle(kps[hip_idx], kps[sh], kps[el]) if (cf[hip_idx] >= min_conf and cf[el] >= min_conf) else None
        else:
            side_name = "right"
            elbow_angle = None
            shoulder_angle = None
            wrist_pt = None

        knee_angles = []
        for hip, knee, ankle in ((11, 13, 15), (12, 14, 16)):
            if cf[hip] >= min_conf and cf[knee] >= min_conf and cf[ankle] >= min_conf:
                ang = _joint_angle(kps[hip], kps[knee], kps[ankle])
                if ang is not None:
                    knee_angles.append(ang)
        knee_angle = float(min(knee_angles)) if knee_angles else None

        torso_lean = None
        if cf[5] >= min_conf and cf[6] >= min_conf and cf[11] >= min_conf and cf[12] >= min_conf:
            mid_sh = 0.5 * (kps[5] + kps[6])
            mid_hip = 0.5 * (kps[11] + kps[12])
            dx = float(mid_sh[0] - mid_hip[0])
            dy = float(mid_hip[1] - mid_sh[1])
            torso_lean = float(np.degrees(np.arctan2(abs(dx), max(1.0, dy))))

        x1, y1, x2, y2 = self.shooter_box
        body_h = max(1.0, y2 - y1)
        sh_pts = [kps[i, 1] for i in (5, 6) if cf[i] >= min_conf]
        shoulder_y = float(np.mean(sh_pts)) if sh_pts else y1 + 0.25 * body_h
        hip_pts = [kps[i, 1] for i in (11, 12) if cf[i] >= min_conf]
        hip_y = float(np.mean(hip_pts)) if hip_pts else y1 + 0.58 * body_h
        hx, hy, hr = _person_head_zone(self.shooter_box, kps, cf, min_conf=min_conf)

        wrist_above_shoulder = wrist_pt is not None and wrist_pt[1] <= shoulder_y + 0.08 * body_h
        wrist_above_head = wrist_pt is not None and wrist_pt[1] <= hy
        return {
            "side": side_name,
            "elbow_angle": elbow_angle,
            "shoulder_angle": shoulder_angle,
            "knee_angle": knee_angle,
            "torso_lean_deg": torso_lean,
            "wrist_above_shoulder": bool(wrist_above_shoulder),
            "wrist_above_head": bool(wrist_above_head),
            "wrist_vy": float(self.wrist_vy),
            "wrist_pt": wrist_pt,
            "shoulder_y": shoulder_y,
            "hip_y": hip_y,
            "head": (hx, hy, hr),
            "body_h": body_h,
        }

    def is_shooting(self, ball_center, min_conf=0.25):
        info = self.kinematics(ball_center, min_conf=min_conf)
        if info is None or ball_center is None:
            return None, info
        if ball_center[1] > info["hip_y"]:
            return False, info
        kps, cf = self.kps, self.conf
        body_h = info["body_h"]
        for wr in (9, 10):
            if cf[wr] >= min_conf:
                wx, wy = float(kps[wr, 0]), float(kps[wr, 1])
                near_ball = np.hypot(wx - ball_center[0], wy - ball_center[1]) < 0.80 * body_h
                raised = wy <= info["shoulder_y"] + 0.22 * body_h
                if near_ball and raised:
                    return True, info
        if info["wrist_above_shoulder"] and (info["elbow_angle"] or 0.0) >= 95.0 and ball_center[1] < info["shoulder_y"] + 0.2 * body_h:
            return True, info
        scx = 0.5 * (self.shooter_box[0] + self.shooter_box[2])
        if ball_center[1] <= info["shoulder_y"] + 0.12 * body_h and abs(ball_center[0] - scx) <= 0.75 * body_h:
            return True, info
        return False, info

    def _draw_one(self, frame, box, kps, cf, active=True, min_conf=0.25):
        if kps is None or cf is None:
            return
        hx, hy, hr = _person_head_zone(box, kps, cf, min_conf=min_conf)
        head_color = (0, 220, 255) if active else (130, 130, 130)
        torso_color = (90, 235, 130) if active else (130, 130, 130)
        arm_color = (255, 200, 50) if active else (130, 130, 130)
        leg_color = (255, 130, 60) if active else (130, 130, 130)
        thick = 2 if active else 1

        cv2.circle(frame, (int(hx), int(hy)), int(hr), head_color, thick, cv2.LINE_AA)
        if cf[5] >= min_conf and cf[6] >= min_conf:
            mid_sh = (int(0.5 * (kps[5, 0] + kps[6, 0])), int(0.5 * (kps[5, 1] + kps[6, 1])))
            cv2.line(frame, (int(hx), int(hy + 0.6 * hr)), mid_sh, head_color, thick, cv2.LINE_AA)
            if cf[11] >= min_conf and cf[12] >= min_conf:
                mid_hip = (int(0.5 * (kps[11, 0] + kps[12, 0])), int(0.5 * (kps[11, 1] + kps[12, 1])))
                cv2.line(frame, mid_sh, mid_hip, torso_color, thick, cv2.LINE_AA)

        for links, color in ((TORSO_LINKS, torso_color), (ARM_LINKS, arm_color), (LEG_LINKS, leg_color)):
            for i, j in links:
                if cf[i] >= min_conf and cf[j] >= min_conf:
                    p1 = (int(kps[i, 0]), int(kps[i, 1]))
                    p2 = (int(kps[j, 0]), int(kps[j, 1]))
                    cv2.line(frame, p1, p2, color, thick, cv2.LINE_AA)

        if active:
            for idx in range(5, 17):
                if cf[idx] >= min_conf:
                    cv2.circle(frame, (int(kps[idx, 0]), int(kps[idx, 1])), 3, (255, 255, 255), -1, cv2.LINE_AA)

    def draw(self, frame, active_only=False):
        if not active_only:
            for pose in self.all_poses:
                if self.shooter_box is not None and pose["box"] == self.shooter_box:
                    continue
                self._draw_one(frame, pose["box"], pose.get("kps"), pose.get("conf"), active=False)
        if self.shooter_box is not None and self.kps is not None and self.conf is not None:
            self._draw_one(frame, self.shooter_box, self.kps, self.conf, active=True)


_RIM_YOLO_CACHE = {}


def _get_rim_yolo(weights=RIM_YOLO_WEIGHTS):
    key = str(weights)
    if key not in _RIM_YOLO_CACHE:
        path = Path(weights)
        if not path.is_file():
            _RIM_YOLO_CACHE[key] = None
        else:
            from ultralytics import YOLO
            _RIM_YOLO_CACHE[key] = YOLO(str(path))
    return _RIM_YOLO_CACHE[key]


class RimTracker:
    """YOLO26n rim object detector + sub-pixel ring centering + ROI structural fallback."""

    def __init__(self, use_yolo=True, rim_weights=RIM_YOLO_WEIGHTS, yolo_stride=2):
        self.rim = None
        self.vx = 0.0
        self.vy = 0.0
        self.missed = 0
        self.pending = None
        self.pending_hits = 0
        self.use_yolo = bool(use_yolo)
        self.rim_weights = rim_weights
        self.yolo_stride = max(1, int(yolo_stride))
        self.frame_idx = 0

    def reset(self):
        self.rim = None
        self.vx = 0.0
        self.vy = 0.0
        self.missed = 0
        self.pending = None
        self.pending_hits = 0
        self.frame_idx = 0

    @staticmethod
    def _box_to_rim(frame, box):
        """Convert rim+net YOLO bounding box to (cx, cy, radius) with gentle ring alignment."""
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = (float(v) for v in box)
        bw = max(6.0, x2 - x1)
        bh = max(6.0, y2 - y1)
        max_dim = max(width, height)
        cx = 0.5 * (x1 + x2)
        cy = y1 + 0.24 * bh
        radius = float(np.clip(0.44 * bw, 0.010 * max_dim, 0.080 * max_dim))

        # Gentle sub-pixel orange ring refinement inside top 48% of the rim+net box
        rx1, rx2 = max(0, int(x1)), min(width, int(x2))
        ry1, ry2 = max(0, int(y1)), min(height, int(y1 + 0.48 * bh))
        if rx2 - rx1 >= 8 and ry2 - ry1 >= 4:
            crop = frame[ry1:ry2, rx1:rx2]
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            m1 = cv2.inRange(hsv, (0, 85, 50), (16, 255, 255))
            m2 = cv2.inRange(hsv, (164, 85, 50), (180, 255, 255))
            rmask = cv2.bitwise_or(m1, m2)
            ys_r, xs_r = np.where(rmask > 0)
            if len(ys_r) >= max(6, int(0.03 * crop.shape[0] * crop.shape[1])):
                oy = float(ry1 + np.median(ys_r))
                ox = float(rx1 + np.median(xs_r))
                if abs(oy - cy) < 0.22 * bh:
                    cy = 0.55 * cy + 0.45 * oy
                if abs(ox - cx) < 0.16 * bw:
                    cx = 0.70 * cx + 0.30 * ox
        return {"cx": float(cx), "cy": float(cy), "radius": float(radius)}

    def _yolo_candidate(self, frame, rim_det_result=None, ball_center=None, person_boxes=None):
        height, width = frame.shape[:2]
        res = rim_det_result
        if res is None and self.use_yolo:
            search_stride = min(4, self.yolo_stride) if self.rim is None else (2 if self.missed > 0 else self.yolo_stride)
            need_run = (self.frame_idx <= 1) or (self.frame_idx % search_stride == 0)
            if need_run:
                rim_m = _get_rim_yolo(self.rim_weights)
                if rim_m is not None:
                    conf_th = 0.16 if self.rim is not None else 0.24
                    res = rim_m.predict(
                        frame,
                        conf=conf_th,
                        imgsz=640,
                        device=training_device(),
                        verbose=False,
                    )[0]
        if res is None or res.boxes is None or len(res.boxes) == 0:
            return None

        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy() if res.boxes.conf is not None else np.ones(len(xyxy))
        best = None
        for box, conf in zip(xyxy, confs):
            x1, y1, x2, y2 = (float(v) for v in box)
            if y1 > 0.54 * height or (x2 - x1) < 6 or (y2 - y1) < 6:
                continue
            cand = self._box_to_rim(frame, (x1, y1, x2, y2))
            cx, cy, rad = cand["cx"], cand["cy"], cand["radius"]
            if person_boxes and any((pb[0] <= cx <= pb[2] and pb[1] <= cy <= pb[1] + 0.65 * (pb[3] - pb[1])) for pb in person_boxes):
                continue
            score = float(conf) * ((x2 - x1) ** 0.25)
            if self.rim is not None:
                pred_x = self.rim["cx"] + self.vx
                pred_y = self.rim["cy"] + self.vy
                score -= 0.004 * float(np.hypot(cx - pred_x, cy - pred_y))
            if best is None or score > best[0]:
                best = (score, cand)
        return best[1] if best is not None else None

    def update(self, frame, ball_center=None, poses=None, det_people=None, rim_det_result=None):
        self.frame_idx += 1
        height, width = frame.shape[:2]
        person_boxes = [p["box"] for p in (poses or [])] + list(det_people or [])
        cand = self._yolo_candidate(frame, rim_det_result=rim_det_result, ball_center=ball_center, person_boxes=person_boxes)

        if cand is None:
            # Structural HSV + net verification fallback (ROI-restricted when locked, throttled when searching)
            use_roi = self.rim is not None and self.missed <= 12
            if not use_roi and self.frame_idx > 2 and (self.frame_idx % 3 != 0):
                self.missed += 1
                if self.rim is not None and self.missed <= 18:
                    self.rim["cx"] = float(np.clip(self.rim["cx"] + 0.5 * self.vx, 0.0, float(width)))
                    self.rim["cy"] = float(np.clip(self.rim["cy"] + 0.5 * self.vy, 0.0, float(height)))
                elif self.missed > 32:
                    self.reset()
                return self.rim
            if use_roi:
                px = self.rim["cx"] + self.vx
                py = self.rim["cy"] + self.vy
                half = max(90.0, 3.0 * self.rim["radius"], 0.14 * width)
                x1 = max(0, int(px - half))
                y1 = max(0, int(py - half))
                x2 = min(width, int(px + half))
                y2 = min(int(height * 0.60), int(py + half))
                if x2 - x1 < 24 or y2 - y1 < 24:
                    use_roi = False
            if not use_roi:
                x1, y1, x2, y2 = 0, 0, width, int(height * 0.48)

            roi = frame[y1:y2, x1:x2]
            if roi.size > 0:
                hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                s_min = 80 if use_roi else 110
                mask1 = cv2.inRange(hsv, (0, s_min, 55), (15, 255, 255))
                mask2 = cv2.inRange(hsv, (165, s_min, 55), (180, 255, 255))
                mask = cv2.bitwise_or(mask1, mask2)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 7), np.uint8))
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                max_dim = max(width, height)
                min_area = max(12.0, 0.00005 * width * height)
                min_bw = max(8, int(0.015 * width))
                max_bw = int(0.18 * width)
                best = None
                for contour in contours:
                    area = float(cv2.contourArea(contour))
                    if area < min_area:
                        continue
                    bx, by, bw, bh = cv2.boundingRect(contour)
                    if bw < min_bw or bw > max_bw or bh < 3:
                        continue
                    aspect = bw / max(1.0, float(bh))
                    if aspect < 1.2 or aspect > 7.5:
                        continue
                    cx = float(x1 + bx + 0.5 * bw)
                    cy = float(y1 + by + 0.5 * bh)
                    if cy < 0.005 * height or cy > 0.48 * height:
                        continue
                    radius = float(np.clip(0.5 * bw, 0.010 * max_dim, 0.080 * max_dim))
                    if ball_center is not None and np.hypot(cx - ball_center[0], cy - ball_center[1]) < max(18.0, 1.4 * radius):
                        continue
                    if any((pb[0] <= cx <= pb[2] and pb[1] <= cy <= pb[1] + 0.65 * (pb[3] - pb[1])) for pb in person_boxes):
                        continue

                    nx1 = max(0, int(cx - 1.2 * radius))
                    nx2 = min(width, int(cx + 1.2 * radius))
                    ny1 = max(0, int(cy + 0.15 * radius))
                    ny2 = min(height, int(cy + 2.5 * radius))
                    net_score = 0.0
                    if ny2 - ny1 >= 6 and nx2 - nx1 >= 6:
                        net_bgr = frame[ny1:ny2, nx1:nx2]
                        net_hsv = cv2.cvtColor(net_bgr, cv2.COLOR_BGR2HSV)
                        white = float(np.mean(cv2.inRange(net_hsv, (0, 0, 110), (180, 90, 255)) > 0))
                        edges = float(np.mean(cv2.Canny(cv2.cvtColor(net_bgr, cv2.COLOR_BGR2GRAY), 40, 120) > 0))
                        if self.rim is None and edges < 0.030:
                            continue
                        net_score = (0.4 + white) * (0.2 + 6.0 * edges)
                    side = 1.0 - min(cx, width - cx) / (0.5 * width + 1e-6)
                    score = (radius ** 0.85) * (0.3 + net_score) * (0.35 + side) + 0.012 * area
                    if self.rim is not None:
                        pred_x = self.rim["cx"] + self.vx
                        pred_y = self.rim["cy"] + self.vy
                        score -= 0.05 * float(np.hypot(cx - pred_x, cy - pred_y))
                    if best is None or score > best[0]:
                        best = (score, {"cx": cx, "cy": cy, "radius": radius})
                if best is not None:
                    cand = best[1]

        if cand is None:
            self.missed += 1
            if self.rim is not None and self.missed <= 18:
                self.rim["cx"] = float(np.clip(self.rim["cx"] + 0.5 * self.vx, 0.0, float(width)))
                self.rim["cy"] = float(np.clip(self.rim["cy"] + 0.5 * self.vy, 0.0, float(height)))
            elif self.missed > 32:
                self.reset()
            return self.rim

        if self.rim is not None:
            jump = float(np.hypot(cand["cx"] - self.rim["cx"], cand["cy"] - self.rim["cy"]))
            if jump > max(85.0, 0.22 * width):
                if self.pending is not None and np.hypot(cand["cx"] - self.pending["cx"], cand["cy"] - self.pending["cy"]) < 45.0:
                    self.pending_hits += 1
                else:
                    self.pending = cand
                    self.pending_hits = 1
                if self.pending_hits < 2:
                    self.missed += 1
                    return self.rim
            self.pending = None
            self.pending_hits = 0
            self.vx = 0.30 * (cand["cx"] - self.rim["cx"]) + 0.70 * self.vx
            self.vy = 0.30 * (cand["cy"] - self.rim["cy"]) + 0.70 * self.vy
            self.rim = {
                "cx": float(0.40 * cand["cx"] + 0.60 * self.rim["cx"]),
                "cy": float(0.40 * cand["cy"] + 0.60 * self.rim["cy"]),
                "radius": float(0.30 * cand["radius"] + 0.70 * self.rim["radius"]),
            }
        else:
            self.rim = cand
            self.vx = 0.0
            self.vy = 0.0
        self.missed = 0
        return self.rim


def summarize_shot_kinematics(points, pose_history, rim, frame_shape, n_frames):
    """Build the 18-dim Iteration 5 kinematic/trajectory/rim vector."""
    vec = np.zeros(KINEMATIC_DIM, dtype=np.float32)
    height, width = frame_shape[:2]
    total_frames = max(int(n_frames), 1)
    vec[0] = float(np.clip(len(points) / total_frames, 0.0, 1.0))

    scale_r = float(rim["radius"]) if rim is not None else max(8.0, 0.05 * width)
    shot = None
    if rim is not None and len(points) >= 3:
        xs, ys = zip(*points)
        shot = trajectory_features(xs, ys, rim)
        if shot is not None:
            f = shot["features"]
            vec[1] = float(np.clip(f[3], 0.0, 1.0))
            vec[2] = float(np.clip(f[0], -8.0, 8.0))
            vec[3] = float(np.clip(-f[1], -12.0, 12.0))
            vec[4] = float(np.clip(f[2], -8.0, 8.0))
            vec[5] = float(np.clip(abs(f[2]), 0.0, 8.0))
            a, b, _c = (float(v) for v in shot["coef"])
            slope = 2.0 * a * f[2] + b
            vec[6] = float(np.degrees(np.arctan(abs(slope))) / 90.0)

    if len(points) >= 2:
        k = min(3, len(points) - 1)
        vec[7] = float(np.clip((points[k][0] - points[0][0]) / (k * scale_r), -5.0, 5.0))
        vec[8] = float(np.clip((points[k][1] - points[0][1]) / (k * scale_r), -5.0, 5.0))
    if points and rim is not None:
        vec[9] = float(np.clip((points[-1][0] - rim["cx"]) / scale_r, -12.0, 12.0))
        vec[10] = float(np.clip((rim["cy"] - points[-1][1]) / scale_r, -12.0, 12.0))
    vec[11] = 1.0 if rim is not None else 0.0

    poses = [p for p in (pose_history or []) if p is not None]
    vec[12] = float(np.clip(len(poses) / total_frames, 0.0, 1.0))
    if poses:
        elbows = [p["elbow_angle"] for p in poses if p.get("elbow_angle") is not None]
        shoulders = [p["shoulder_angle"] for p in poses if p.get("shoulder_angle") is not None]
        knees = [p["knee_angle"] for p in poses if p.get("knee_angle") is not None]
        above_head = [1.0 if p.get("wrist_above_head") else 0.0 for p in poses]
        if elbows:
            vec[13] = float(np.clip(elbows[-1] / 180.0, 0.0, 1.0))
            vec[14] = float(np.clip((max(elbows) - min(elbows)) / 180.0, 0.0, 1.0))
        if shoulders:
            vec[15] = float(np.clip(shoulders[-1] / 180.0, 0.0, 1.0))
        if knees:
            vec[16] = float(np.clip(min(knees) / 180.0, 0.0, 1.0))
        vec[17] = float(np.mean(above_head))
    return vec, shot


def extract_sequence_kinematics(frames_bgr, det_results, pose_results, conf_min=0.18, strict_conf=0.22):
    """Run BallTracker, PoseTracker, and RimTracker over one clip's sampled frames."""
    ball_tracker = BallTracker()
    pose_tracker = PoseTracker()
    rim_tracker = RimTracker()
    points = []
    pose_history = []
    for frame, det_res, pose_res in zip(frames_bgr, det_results, pose_results):
        poses = _extract_poses(pose_res)
        det_people = _people(det_res)
        ball_center = ball_tracker.update(
            frame,
            det_res,
            poses=poses,
            det_people=det_people,
            conf_min=conf_min,
            strict_conf=strict_conf,
        )
        kin = pose_tracker.update(poses, ball_center=ball_center, det_people=det_people)
        rim_tracker.update(frame, ball_center=ball_center, poses=poses, det_people=det_people)
        if ball_center is not None:
            points.append(ball_center)
        if kin is not None:
            pose_history.append(kin)
    shape = frames_bgr[0].shape if frames_bgr else (240, 320, 3)
    vec, _shot = summarize_shot_kinematics(points, pose_history, rim_tracker.rim, shape, len(frames_bgr))
    return vec


def _grab_clip_frames(path, cutoff=1.0, n_frames=CLIP_FRAMES):
    """Sequentially grab evenly spaced BGR frames within the first `cutoff` fraction."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return None
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    end_frame = max(1, int(round((count - 1) * cutoff)))
    targets = np.linspace(0, end_frame, n_frames).astype(int)
    target_map = {}
    for pos, idx in enumerate(targets):
        target_map.setdefault(int(idx), []).append(pos)
    frames = [None] * n_frames
    last_ok = None
    for frame_idx in range(int(targets[-1]) + 1):
        if frame_idx in target_map:
            ok, frame = capture.read()
            if ok:
                last_ok = frame
                for pos in target_map[frame_idx]:
                    frames[pos] = frame
        elif not capture.grab():
            break
    capture.release()
    if last_ok is None:
        return None
    for idx in range(n_frames):
        if frames[idx] is None:
            frames[idx] = frames[idx - 1] if idx > 0 and frames[idx - 1] is not None else last_ok
    return frames


def _clip_tensor_from_bgr(frames_bgr, size=CLIP_SIZE, augment=False, rng=None):
    """Convert raw BGR frames to ImageNet-normalized (T, C, H, W) float32 tensor."""
    if rng is None:
        rng = np.random.default_rng()
    flip = augment and rng.random() < 0.5
    gain = float(rng.uniform(0.85, 1.15)) if (augment and rng.random() < 0.5) else 1.0
    rgb = []
    for frame in frames_bgr:
        resized = frame if frame.shape[:2] == (size, size) else cv2.resize(frame, (size, size))
        if flip:
            resized = resized[:, ::-1, :]
        img = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if gain != 1.0:
            img = np.clip(img * gain, 0.0, 1.0)
        rgb.append(img)
    arr = np.transpose(np.stack(rgb), (0, 3, 1, 2))
    return (arr - IMAGENET_MEAN) / IMAGENET_STD


def _maybe_empty_cache(device):
    if device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def extract_kinematics_dataset(
    rows,
    cutoff=0.80,
    n_frames=CLIP_FRAMES,
    out_path=None,
    det_weights=YOLO26_DET_WEIGHTS,
    pose_weights=YOLO26_POSE_WEIGHTS,
    chunk_clips=4,
    det_imgsz=640,
    pose_imgsz=320,
):
    """Stream YOLO26 + Pose + RimTracker over rows in tiny chunks (low RAM & <1 MB disk)."""
    import gc
    from ultralytics import YOLO

    if out_path is not None:
        out_path = Path(out_path)
        if out_path.is_file():
            loaded = np.load(out_path, allow_pickle=False)
            saved_paths = [str(p) for p in loaded["paths"].tolist()]
            want_paths = [str(p) for p, _ in rows]
            if saved_paths == want_paths:
                return loaded["kinematics"].astype(np.float32)

    device = training_device()
    det_model = YOLO(_resolve_weights(det_weights))
    pose_model = YOLO(_resolve_weights(pose_weights))
    target_classes = [idx for idx, name in det_model.names.items() if name in ("person", "sports ball")] or None

    vectors = []
    total = len(rows)
    for start in range(0, total, chunk_clips):
        chunk = rows[start:start + chunk_clips]
        raw_list = [_grab_clip_frames(path, cutoff=cutoff, n_frames=n_frames) for path, _ in chunk]
        flat = [fr for fs in raw_list if fs is not None for fr in fs]
        if flat:
            drs = det_model.predict(
                flat,
                conf=0.10,
                imgsz=det_imgsz,
                device=device,
                classes=target_classes,
                batch=min(16, len(flat)),
                verbose=False,
            )
            prs = pose_model.predict(
                flat,
                conf=0.20,
                imgsz=pose_imgsz,
                device=device,
                batch=min(16, len(flat)),
                verbose=False,
            )
        else:
            drs, prs = [], []

        offset = 0
        for fs in raw_list:
            if fs is None:
                vectors.append(np.zeros(KINEMATIC_DIM, dtype=np.float32))
                continue
            vec = extract_sequence_kinematics(
                fs,
                drs[offset:offset + n_frames],
                prs[offset:offset + n_frames],
                conf_min=0.10,
                strict_conf=0.10,
            )
            vectors.append(vec)
            offset += n_frames

        del raw_list, flat, drs, prs
        done = min(start + chunk_clips, total)
        if done % 40 == 0 or done == total:
            gc.collect()
            _maybe_empty_cache(device)
        if done % 400 == 0 or done == total:
            print(f"[v5 kinematics cut={int(round(cutoff * 100))}%] {done}/{total}", flush=True)

    kin_matrix = np.stack(vectors).astype(np.float32)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            kinematics=kin_matrix,
            paths=np.array([str(p) for p, _ in rows]),
            cutoff=np.float32(cutoff),
        )
    return kin_matrix


def _load_v5_batch(rows, kin_rows=None, cutoff=0.80, n_frames=CLIP_FRAMES, size=CLIP_SIZE, augment=False, rng=None):
    clips = []
    labels = []
    kins = []
    kept_types = []
    for idx, (path, label) in enumerate(rows):
        frames = _grab_clip_frames(path, cutoff=cutoff, n_frames=n_frames)
        if frames is None:
            continue
        clips.append(_clip_tensor_from_bgr(frames, size=size, augment=augment, rng=rng))
        labels.append(label)
        kept_types.append(_shot_type(path))
        if kin_rows is not None:
            kins.append(kin_rows[idx])
    if not clips:
        return None, None, None, []
    kin_arr = np.stack(kins).astype(np.float32) if kin_rows is not None else None
    return np.stack(clips), np.asarray(labels, dtype=np.float32), kin_arr, kept_types


def _eval_v5_loader(net, rows, kin_rows, cutoff, batch_size, device, threshold=0.5):
    import gc

    net.eval()
    probs, actuals, types = [], [], []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            chunk_rows = rows[start:start + batch_size]
            chunk_kin = kin_rows[start:start + batch_size] if kin_rows is not None else None
            clips, labels, kins, kept_types = _load_v5_batch(chunk_rows, chunk_kin, cutoff=cutoff, augment=False)
            if clips is None:
                continue
            clip_t = torch.tensor(clips, device=device)
            kin_t = torch.tensor(kins, device=device) if kins is not None else None
            logits = net(clip_t, kin_t)
            probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
            actuals.extend(labels.tolist())
            types.extend(kept_types)
            del clip_t, kin_t, clips, kins
            if (start // batch_size) % 25 == 0:
                gc.collect()
                _maybe_empty_cache(device)
    probs = np.asarray(probs, dtype=float)
    actuals = np.asarray(actuals, dtype=float)
    report = _counts(probs >= threshold, actuals)
    report["mean_probability_makes"] = float(probs[actuals == 1.0].mean()) if (actuals == 1.0).any() else 0.0
    report["mean_probability_misses"] = float(probs[actuals == 0.0].mean()) if (actuals == 0.0).any() else 0.0
    by_type = {}
    for st in sorted(set(types)):
        mask = np.array([t == st for t in types])
        by_type[st] = _counts(probs[mask] >= threshold, actuals[mask])
    report["by_type"] = by_type
    report["cutoff"] = float(cutoff)
    return report


def train_v5(
    cutoff=0.80,
    epochs=6,
    batch_size=16,
    lr=1e-4,
    seed=0,
    kinematics_path=None,
    model_path=None,
    freeze_early=True,
):
    """Train ShotVideoNetV5 on Basketball-51 with low memory streaming."""
    import gc
    import time

    device = training_device()
    train_rows, test_rows = _split_rows(seed=seed)
    all_rows = train_rows + test_rows
    if kinematics_path is not None:
        kin_all = extract_kinematics_dataset(all_rows, cutoff=cutoff, out_path=kinematics_path, det_imgsz=480, pose_imgsz=320)
        train_kin = kin_all[:len(train_rows)]
        test_kin = kin_all[len(train_rows):]
    else:
        train_kin = None
        test_kin = None

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = ShotVideoNetV5(pretrained=True).to(device)
    if freeze_early:
        for name, param in net.backbone.named_parameters():
            if not name.startswith(("layer3.", "layer4.")):
                param.requires_grad_(False)
    if train_kin is not None:
        mean = train_kin.mean(axis=0).astype(np.float32)
        std = np.maximum(train_kin.std(axis=0), 1e-3).astype(np.float32)
        net.kin_mean.copy_(torch.from_numpy(mean).to(device))
        net.kin_std.copy_(torch.from_numpy(std).to(device))

    backbone_params = [p for p in net.backbone.parameters() if p.requires_grad]
    head_params = [p for n, p in net.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": backbone_params, "lr": lr * 0.5}, {"params": head_params, "lr": lr}],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    losses = []
    t0 = time.perf_counter()
    print(f"Training ShotVideoNetV5 on {device}: {len(train_rows)} train, {len(test_rows)} held-out, cutoff={cutoff:.0%}", flush=True)

    for epoch in range(epochs):
        order = rng.permutation(len(train_rows))
        net.train()
        running = 0.0
        seen = 0
        for step, start in enumerate(range(0, len(order), batch_size), start=1):
            idx_slice = order[start:start + batch_size]
            batch_rows = [train_rows[int(i)] for i in idx_slice]
            batch_kin = train_kin[idx_slice] if train_kin is not None else None
            clips, labels, kins, _types = _load_v5_batch(batch_rows, batch_kin, cutoff=cutoff, augment=True, rng=rng)
            if clips is None:
                continue
            clip_t = torch.tensor(clips, device=device)
            label_t = torch.tensor(labels, device=device)
            kin_t = torch.tensor(kins, device=device) if kins is not None else None
            optimizer.zero_grad()
            loss = loss_fn(net(clip_t, kin_t), label_t)
            loss.backward()
            optimizer.step()
            running += float(loss.detach().cpu()) * len(labels)
            seen += len(labels)
            del clip_t, label_t, kin_t, clips, kins, loss
            if step % 50 == 0:
                gc.collect()
                _maybe_empty_cache(device)
        scheduler.step()
        epoch_loss = running / max(seen, 1)
        losses.append(epoch_loss)
        mins = (time.perf_counter() - t0) / 60.0
        print(f"[v5 cut={int(round(cutoff*100))}%] epoch {epoch + 1}/{epochs}  loss={epoch_loss:.4f}  {mins:.1f}m", flush=True)
        gc.collect()
        _maybe_empty_cache(device)

    report = _eval_v5_loader(net, test_rows, test_kin, cutoff=cutoff, batch_size=batch_size, device=device)
    print(
        f"--> V5 Cutoff {int(round(cutoff*100))}%: Acc={report['accuracy']:.1%} "
        f"(Prec={report['precision_make']:.1%}, Rec={report['recall_make']:.1%}, F1={report['f1_make']:.1%})",
        flush=True,
    )
    final_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    ckpt_path = Path(model_path) if model_path is not None else (ROOT / "models" / f"model_v5_cut{int(round(cutoff * 100))}.pt")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "ShotVideoNetV5",
            "state_dict": final_state,
            "cutoff": float(cutoff),
            "frames": CLIP_FRAMES,
            "size": CLIP_SIZE,
            "kin_dim": KINEMATIC_DIM,
            "threshold": 0.5,
            "metrics": report,
            "losses": losses,
        },
        ckpt_path,
    )
    report["losses"] = losses
    report["model_path"] = str(ckpt_path)
    return report


def evaluate_v5(model_path=None, cutoff=0.80, batch_size=8, seed=0, kinematics_path=None):
    """Evaluate a saved ShotVideoNetV5 checkpoint on the held-out split."""
    device = training_device()
    net, params = load_shot_model(model_path=model_path)
    net = net.to(device)
    train_rows, test_rows = _split_rows(seed=seed)
    test_kin = None
    if kinematics_path is not None and Path(kinematics_path).is_file():
        all_rows = train_rows + test_rows
        kin_all = extract_kinematics_dataset(all_rows, cutoff=cutoff, out_path=kinematics_path)
        test_kin = kin_all[len(train_rows):]
    return _eval_v5_loader(net, test_rows, test_kin, cutoff=cutoff, batch_size=batch_size, device=device, threshold=float(params.get("threshold", 0.5)))


def summarize_v6_kinematics(frames_bgr, points, pose_history, rim, frame_shape, shooter_box=None):
    """Build the 18-dim Iteration 6 rim-anchored kinematic/motion/trajectory vector."""
    vec = np.zeros(V6_KIN_DIM, dtype=np.float32)
    height, width = frame_shape[:2]
    total_frames = max(len(frames_bgr), 1)

    vec[0] = 1.0 if rim is not None else 0.0
    if rim is not None:
        vec[1] = float(np.clip(rim["cx"] / max(width, 1), 0.0, 1.0))
        vec[2] = float(np.clip(rim["cy"] / max(height, 1), 0.0, 1.0))
        vec[3] = float(np.clip(rim["radius"] / max(width, 1), 0.0, 0.25))
        if shooter_box is not None:
            scx = 0.5 * (shooter_box[0] + shooter_box[2])
            scy = shooter_box[1] + 0.35 * (shooter_box[3] - shooter_box[1])
            vec[4] = float(np.clip((scx - rim["cx"]) / max(0.25 * width, 1.0), -4.0, 4.0))
            vec[5] = float(np.clip(np.hypot(scx - rim["cx"], scy - rim["cy"]) / max(width, 1), 0.0, 2.0))

    poses = [p for p in (pose_history or []) if p is not None]
    vec[6] = float(np.clip(len(poses) / total_frames, 0.0, 1.0))
    if poses:
        elbows = [p["elbow_angle"] for p in poses if p.get("elbow_angle") is not None]
        shoulders = [p["shoulder_angle"] for p in poses if p.get("shoulder_angle") is not None]
        knees = [p["knee_angle"] for p in poses if p.get("knee_angle") is not None]
        above_head = [1.0 if p.get("wrist_above_head") else 0.0 for p in poses]
        if elbows:
            vec[7] = float(np.clip(elbows[-1] / 180.0, 0.0, 1.0))
            vec[8] = float(np.clip((max(elbows) - min(elbows)) / 180.0, 0.0, 1.0))
        if shoulders:
            vec[9] = float(np.clip(shoulders[-1] / 180.0, 0.0, 1.0))
        if knees:
            vec[10] = float(np.clip(min(knees) / 180.0, 0.0, 1.0))
        vec[11] = float(np.mean(above_head))

    # Rim-zone pixel motion in final 4 frames (captures ball entry & net disturbance)
    if len(frames_bgr) >= 3:
        tail = frames_bgr[-min(4, len(frames_bgr)):]
        fh, fw = tail[0].shape[:2]
        if rim is not None:
            rad = max(12.0, float(rim["radius"]))
            x1 = max(0, int(rim["cx"] - 1.5 * rad))
            x2 = min(fw, int(rim["cx"] + 1.5 * rad))
            y_top = max(0, int(rim["cy"] - 1.5 * rad))
            y_mid = int(np.clip(rim["cy"], y_top + 2, fh - 2))
            y_bot = min(fh, int(rim["cy"] + 2.2 * rad))
        else:
            x1, x2 = int(0.25 * fw), int(0.75 * fw)
            y_top, y_mid, y_bot = 0, int(0.22 * fh), int(0.45 * fh)
        if x2 - x1 >= 6 and y_bot - y_top >= 6:
            diffs_top, diffs_bot = [], []
            for a_f, b_f in zip(tail[:-1], tail[1:]):
                g1 = cv2.cvtColor(a_f[y_top:y_bot, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
                g2 = cv2.cvtColor(b_f[y_top:y_bot, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
                d = np.abs(g2 - g1) / 255.0
                split_r = max(1, y_mid - y_top)
                diffs_top.append(float(np.mean(d[:split_r])))
                diffs_bot.append(float(np.mean(d[split_r:])))
            m_top = float(np.mean(diffs_top)) if diffs_top else 0.0
            m_bot = float(np.mean(diffs_bot)) if diffs_bot else 0.0
            vec[12] = float(np.clip((m_top + m_bot) * 4.0, 0.0, 1.0))
            vec[13] = float(np.clip(m_top / max(m_top + m_bot, 1e-4), 0.0, 1.0))

    vec[14] = float(np.clip(len(points) / total_frames, 0.0, 1.0))
    shot = None
    if rim is not None and len(points) >= 3:
        xs, ys = zip(*points)
        shot = trajectory_features(xs, ys, rim)
        if shot is not None:
            f = shot["features"]
            vec[15] = float(np.clip(f[3], 0.0, 1.0))
            vec[16] = float(np.clip(f[2], -8.0, 8.0))
            a, b, _c = (float(v) for v in shot["coef"])
            slope = 2.0 * a * f[2] + b
            vec[17] = float(np.degrees(np.arctan(abs(slope))) / 90.0)
    return vec, shot


def _encode_clip_jpeg_blob(frames_bgr, rim, n_global=V6_CACHE_FRAMES, size_global=CLIP_SIZE, n_rim=V6_RIM_FRAMES, size_rim=V6_RIM_SIZE):
    g_blobs = []
    for f in frames_bgr[:n_global]:
        rs = f if f.shape[:2] == (size_global, size_global) else cv2.resize(f, (size_global, size_global))
        ok, buf = cv2.imencode(".jpg", rs, [cv2.IMWRITE_JPEG_QUALITY, 86])
        g_blobs.append(buf.tobytes() if ok else b"")
    rim_crops = extract_rim_crop_sequence(frames_bgr, rim=rim, n_frames=n_rim, size=size_rim)
    r_blobs = []
    for rc in rim_crops:
        ok, buf = cv2.imencode(".jpg", rc, [cv2.IMWRITE_JPEG_QUALITY, 88])
        r_blobs.append(buf.tobytes() if ok else b"")
    return g_blobs, r_blobs


def build_v6_cache(
    rows,
    cutoff=0.80,
    cache_dir=None,
    kin_out_path=None,
    chunk_clips=16,
):
    """Stream-extract 12 global JPEGs + 8 rim-zoom JPEGs + 18-dim kinematics for all clips."""
    import gc
    import struct
    from ultralytics import YOLO

    cache_dir = Path(cache_dir) if cache_dir is not None else (ROOT / "data" / "processed" / f"v6_cache_cut{int(round(cutoff * 100))}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    bin_path = cache_dir / "clips.bin"
    idx_path = cache_dir / "index.npz"
    kin_path = Path(kin_out_path) if kin_out_path is not None else (ROOT / "models" / f"v6_kinematics_cut{int(round(cutoff * 100))}.npz")

    want_paths = [str(p) for p, _ in rows]
    if bin_path.is_file() and idx_path.is_file() and kin_path.is_file():
        idx_d = np.load(idx_path, allow_pickle=False)
        kin_d = np.load(kin_path, allow_pickle=False)
        if idx_d["paths"].tolist() == want_paths and kin_d["paths"].tolist() == want_paths:
            return cache_dir, kin_d["kinematics"].astype(np.float32)

    device = training_device()
    rim_model = _get_rim_yolo(RIM_YOLO_WEIGHTS)
    pose_model = YOLO(_resolve_weights(YOLO26_POSE_WEIGHTS))
    det_model = YOLO(_resolve_weights(YOLO26_DET_WEIGHTS))
    ball_cls = [idx for idx, name in det_model.names.items() if name in ("person", "sports ball")] or None

    kin_vectors = []
    offsets = []
    lengths = []
    total = len(rows)
    cursor = 0

    with bin_path.open("wb") as fh:
        for start in range(0, total, chunk_clips):
            chunk = rows[start:start + chunk_clips]
            raw_list = [_grab_clip_frames(p, cutoff=cutoff, n_frames=V6_CACHE_FRAMES) for p, _ in chunk]

            # Batch YOLO rim on 2 key frames per clip + pose on 4 frames + ball on last 8 frames
            rim_inputs = [fs[idx] for fs in raw_list if fs is not None for idx in (5, 11)]
            pose_inputs = [fs[idx] for fs in raw_list if fs is not None for idx in (2, 5, 8, 11)]
            det_inputs = [fs[idx] for fs in raw_list if fs is not None for idx in range(4, 12)]

            if rim_model is not None and rim_inputs:
                rr = rim_model.predict(rim_inputs, conf=0.14, imgsz=640, device=device, batch=32, verbose=False)
            else:
                rr = []
            pr = pose_model.predict(pose_inputs, conf=0.20, imgsz=320, device=device, batch=32, verbose=False) if pose_inputs else []
            dr = det_model.predict(det_inputs, conf=0.10, imgsz=480, device=device, classes=ball_cls, batch=32, verbose=False) if det_inputs else []

            r_off, p_off, d_off = 0, 0, 0
            for fs in raw_list:
                if fs is None:
                    kin_vectors.append(np.zeros(V6_KIN_DIM, dtype=np.float32))
                    offsets.append(cursor)
                    lengths.append(0)
                    continue

                # Track rim from YOLO26n (with structural fallback)
                rt = RimTracker(use_yolo=True)
                rim_cand = None
                if rim_model is not None:
                    for ri in (0, 1):
                        res_r = rr[r_off + ri]
                        rim_cand = rt.update(fs[5 if ri == 0 else 11], rim_det_result=res_r)
                    r_off += 2
                else:
                    rim_cand = rt.update(fs[7])

                pose_tracker = PoseTracker()
                pose_hist = []
                for pi in range(4):
                    poses = _extract_poses(pr[p_off + pi])
                    k = pose_tracker.update(poses)
                    if k is not None:
                        pose_hist.append(k)
                p_off += 4

                ball_tracker = BallTracker()
                pts = []
                for di in range(8):
                    b_res = dr[d_off + di]
                    dp = _people(b_res)
                    bc = ball_tracker.update(fs[4 + di], b_res, det_people=dp, conf_min=0.10, strict_conf=0.10)
                    if bc is not None:
                        pts.append(bc)
                d_off += 8

                vec, _shot = summarize_v6_kinematics(
                    fs,
                    pts,
                    pose_hist,
                    rim_cand,
                    fs[0].shape,
                    shooter_box=pose_tracker.shooter_box,
                )
                kin_vectors.append(vec)

                g_blobs, r_blobs = _encode_clip_jpeg_blob(fs, rim_cand)
                rec_bytes = bytearray()
                blobs = g_blobs + r_blobs
                rec_bytes.extend(struct.pack("<I", len(blobs)))
                for b in blobs:
                    rec_bytes.extend(struct.pack("<I", len(b)))
                    rec_bytes.extend(b)
                fh.write(rec_bytes)
                offsets.append(cursor)
                lengths.append(len(rec_bytes))
                cursor += len(rec_bytes)

            del raw_list, rim_inputs, pose_inputs, det_inputs, rr, pr, dr
            done = min(start + chunk_clips, total)
            if done % 80 == 0 or done == total:
                gc.collect()
                _maybe_empty_cache(device)
            if done % 400 == 0 or done == total:
                print(f"[v6 cache cut={int(round(cutoff * 100))}%] {done}/{total}", flush=True)

    kin_mat = np.stack(kin_vectors).astype(np.float32)
    kin_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        kin_path,
        kinematics=kin_mat,
        paths=np.array(want_paths),
        cutoff=np.float32(cutoff),
    )
    np.savez_compressed(
        idx_path,
        paths=np.array(want_paths),
        offsets=np.asarray(offsets, dtype=np.int64),
        lengths=np.asarray(lengths, dtype=np.int32),
        cutoff=np.float32(cutoff),
    )
    return cache_dir, kin_mat


def _decode_v6_record(fh, offset, length, augment=False, rng=None, kin_vec=None):
    import struct

    kin_out = None if kin_vec is None else np.array(kin_vec, dtype=np.float32, copy=True)
    if length <= 0:
        g_arr = np.zeros((V6_FRAMES, 3, CLIP_SIZE, CLIP_SIZE), dtype=np.float32)
        return (g_arr, None, kin_out) if kin_vec is not None else (g_arr, None)
    fh.seek(int(offset))
    buf = fh.read(int(length))
    pos = 4
    n_blobs = struct.unpack_from("<I", buf, 0)[0]
    pick = {0, 2, 3, 5, 6, 8, 9, 11} if n_blobs >= 12 else set(range(V6_FRAMES))
    imgs = []
    for bi in range(n_blobs):
        blen = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        if bi in pick:
            if blen > 0:
                arr = np.frombuffer(buf, dtype=np.uint8, count=blen, offset=pos)
                dec = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            else:
                dec = None
            imgs.append(dec)
        pos += blen

    if rng is None:
        rng = np.random.default_rng()
    flip = augment and rng.random() < 0.5
    gain = float(rng.uniform(0.85, 1.15)) if (augment and rng.random() < 0.55) else 1.0
    bias = float(rng.uniform(-0.04, 0.04)) if (augment and rng.random() < 0.40) else 0.0

    if kin_out is not None and augment and flip:
        if kin_out[0] > 0.5:
            kin_out[1] = float(np.clip(1.0 - kin_out[1], 0.0, 1.0))
        kin_out[4] = -kin_out[4]

    out = []
    last = np.zeros((CLIP_SIZE, CLIP_SIZE, 3), dtype=np.uint8)
    for im in imgs[:V6_FRAMES]:
        if im is None:
            im = last
        else:
            last = im
        if im.shape[:2] != (CLIP_SIZE, CLIP_SIZE):
            im = cv2.resize(im, (CLIP_SIZE, CLIP_SIZE))
        if flip:
            im = im[:, ::-1, :]
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if gain != 1.0 or bias != 0.0:
            rgb = np.clip(rgb * gain + bias, 0.0, 1.0)
        out.append(rgb)
    while len(out) < V6_FRAMES:
        out.append(out[-1] if out else np.zeros((CLIP_SIZE, CLIP_SIZE, 3), dtype=np.float32))
    arr = np.transpose(np.stack(out[:V6_FRAMES]), (0, 3, 1, 2))
    g_arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return (g_arr, None, kin_out) if kin_vec is not None else (g_arr, None)


def _eval_v6_cache(net, indices, labels, types, kin_mat, bin_path, offsets, lengths, batch_size, device, threshold=0.5):
    import gc

    net.eval()
    probs, logits_all, actuals, kept_types = [], [], [], []
    temp = max(0.25, float(net.temperature.item()))
    with bin_path.open("rb") as fh, torch.no_grad():
        for start in range(0, len(indices), batch_size):
            sl = indices[start:start + batch_size]
            gs, ks, ls, ts = [], [], [], []
            for idx in sl:
                g_a, _ = _decode_v6_record(fh, offsets[idx], lengths[idx], augment=False)
                gs.append(g_a)
                ks.append(kin_mat[idx])
                ls.append(labels[idx])
                ts.append(types[idx])
            g_t = torch.tensor(np.stack(gs), device=device)
            k_t = torch.tensor(np.stack(ks), device=device)
            out_logit = net(g_t, None, k_t)
            logits_np = out_logit.cpu().numpy()
            logits_all.extend(logits_np.tolist())
            probs.extend((1.0 / (1.0 + np.exp(-logits_np / temp))).tolist())
            actuals.extend(ls)
            kept_types.extend(ts)
            del g_t, k_t
            if (start // batch_size) % 30 == 0:
                gc.collect()
                _maybe_empty_cache(device)

    probs_np = np.asarray(probs, dtype=float)
    logits_np = np.asarray(logits_all, dtype=float)
    actuals_np = np.asarray(actuals, dtype=float)
    report = _counts(probs_np >= threshold, actuals_np)
    report["mean_probability_makes"] = float(probs_np[actuals_np == 1.0].mean()) if (actuals_np == 1.0).any() else 0.0
    report["mean_probability_misses"] = float(probs_np[actuals_np == 0.0].mean()) if (actuals_np == 0.0).any() else 0.0
    # Calibration metrics: Brier score & log loss
    eps = 1e-6
    p_clip = np.clip(probs_np, eps, 1.0 - eps)
    report["brier_score"] = float(np.mean((probs_np - actuals_np) ** 2))
    report["nll"] = float(-np.mean(actuals_np * np.log(p_clip) + (1.0 - actuals_np) * np.log(1.0 - p_clip)))
    by_type = {}
    for st in sorted(set(kept_types)):
        mask = np.array([t == st for t in kept_types])
        by_type[st] = _counts(probs_np[mask] >= threshold, actuals_np[mask])
    report["by_type"] = by_type
    return report, logits_np, probs_np, actuals_np


def _fit_temperature(logits_np, labels_np):
    """Find scalar temperature T > 0 minimizing validation NLL."""
    from scipy.optimize import minimize_scalar

    y = np.asarray(labels_np, dtype=float)
    z = np.asarray(logits_np, dtype=float)

    def nll(t):
        p = 1.0 / (1.0 + np.exp(-np.clip(z / max(t, 0.2), -20.0, 20.0)))
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        return -float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(nll, bounds=(0.5, 4.0), method="bounded")
    return float(res.x)


def train_v6(
    cutoff=0.80,
    epochs=8,
    batch_size=16,
    lr=1.5e-4,
    seed=0,
    cache_dir=None,
    kinematics_path=None,
    model_path=None,
    freeze_early=True,
    clean_cache_after=False,
):
    """Train dual-stream ShotVideoNetV6 on all 10,311 Basketball-51 clips with temperature calibration."""
    import gc
    import shutil
    import time

    device = training_device()
    train_rows, test_rows, test_v5_subset = _split_rows_v6(seed=seed)
    # Hold out 10% of train_rows cleanly for checkpoint selection + temperature calibration (zero leakage into test!)
    rng = np.random.default_rng(seed + 106)
    tr_perm = rng.permutation(len(train_rows))
    val_count = int(0.10 * len(train_rows))
    val_sub = [train_rows[int(i)] for i in tr_perm[:val_count]]
    fit_sub = [train_rows[int(i)] for i in tr_perm[val_count:]]

    all_rows = fit_sub + val_sub + test_rows
    cache_path, kin_all = build_v6_cache(
        all_rows,
        cutoff=cutoff,
        cache_dir=cache_dir,
        kin_out_path=kinematics_path,
    )
    bin_path = cache_path / "clips.bin"
    idx_d = np.load(cache_path / "index.npz", allow_pickle=False)
    offsets = idx_d["offsets"]
    lengths = idx_d["lengths"]
    labels_all = [float(y) for _, y in all_rows]
    types_all = [_shot_type(p) for p, _ in all_rows]

    n_fit = len(fit_sub)
    n_val = len(val_sub)
    fit_indices = np.arange(0, n_fit)
    val_indices = np.arange(n_fit, n_fit + n_val)
    test_indices = np.arange(n_fit + n_val, len(all_rows))
    v5_set = {str(p) for p, _ in test_v5_subset}
    v5_indices = np.array([int(i) for i in test_indices if str(all_rows[int(i)][0]) in v5_set], dtype=int)

    torch.manual_seed(seed)
    net = ShotVideoNetV6(pretrained=True, kin_dim=V6_KIN_DIM).to(device)
    if freeze_early:
        for name, param in net.backbone.named_parameters():
            if not name.startswith(("layer3.", "layer4.")):
                param.requires_grad_(False)

    fit_kin = kin_all[fit_indices]
    mean = fit_kin.mean(axis=0).astype(np.float32)
    std = np.maximum(fit_kin.std(axis=0), 1e-3).astype(np.float32)
    net.kin_mean.copy_(torch.from_numpy(mean).to(device))
    net.kin_std.copy_(torch.from_numpy(std).to(device))

    bb_params = [p for p in net.backbone.parameters() if p.requires_grad]
    bb_ids = {id(p) for p in bb_params}
    head_params = [p for p in net.parameters() if p.requires_grad and id(p) not in bb_ids]
    optimizer = torch.optim.AdamW(
        [{"params": bb_params, "lr": lr * 0.45}, {"params": head_params, "lr": lr}],
        weight_decay=3e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")

    # Mitigate 1-class folder partitions (dataset 4 FT1/3P0, dataset 3 3P0) & balance within shot types
    base_w = np.ones(n_fit, dtype=np.float32)
    cell_sum = {}
    type_sum = {}
    for idx in range(n_fit):
        st = types_all[idx]
        lbl = int(labels_all[idx] >= 0.5)
        fd_name = fit_sub[idx][0].parent.parent.name
        w0 = 0.20 if (
            (fd_name == "Basketball_51 dataset 4" and st in ("ft", "3p"))
            or (fd_name == "Basketball_51 dataset 3" and st == "3p")
        ) else (1.35 if (fd_name == "Basketball_51 dataset" and st == "ft") else 1.0)
        base_w[idx] = w0
        cell_sum[(st, lbl)] = cell_sum.get((st, lbl), 0.0) + w0
        type_sum[st] = type_sum.get(st, 0.0) + w0
    fit_weights = np.ones(n_fit, dtype=np.float32)
    for idx in range(n_fit):
        st = types_all[idx]
        lbl = int(labels_all[idx] >= 0.5)
        w_bal = (0.5 * type_sum[st]) / max(cell_sum[(st, lbl)], 1e-4)
        fit_weights[idx] = float(base_w[idx] * np.clip(0.65 * w_bal + 0.35, 0.45, 2.2))
    fit_weights /= max(float(fit_weights.mean()), 1e-6)

    losses = []
    val_accs = []
    best_val_score = -1.0
    best_val_acc = -1.0
    best_state = None
    t0 = time.perf_counter()
    print(
        f"Training ShotVideoNetV6 on {device}: fit={n_fit}, val={n_val}, test={len(test_indices)} (v5_sub={len(v5_indices)}), cutoff={cutoff:.0%}",
        flush=True,
    )

    from sklearn.metrics import roc_auc_score
    for epoch in range(epochs):
        order = rng.permutation(fit_indices)
        net.train()
        running = 0.0
        seen = 0
        with bin_path.open("rb") as fh:
            for step, start in enumerate(range(0, len(order), batch_size), start=1):
                sl = order[start:start + batch_size]
                gs, ks, ls, ws = [], [], [], []
                for idx in sl:
                    g_a, _r_a, k_aug = _decode_v6_record(
                        fh,
                        offsets[idx],
                        lengths[idx],
                        augment=True,
                        rng=rng,
                        kin_vec=kin_all[idx],
                    )
                    gs.append(g_a)
                    ks.append(k_aug)
                    ls.append(labels_all[idx])
                    ws.append(fit_weights[idx])
                g_t = torch.tensor(np.stack(gs), device=device)
                k_t = torch.tensor(np.stack(ks), device=device)
                y_raw = torch.tensor(ls, dtype=torch.float32, device=device)
                w_t = torch.tensor(ws, dtype=torch.float32, device=device)
                y_smooth = y_raw * 0.98 + 0.01

                optimizer.zero_grad()
                out_l, g_l, _f_l = net(g_t, None, k_t, return_aux=True)
                per_ex = 0.70 * loss_fn(out_l, y_smooth) + 0.30 * loss_fn(g_l, y_smooth)
                loss = (per_ex * w_t).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                optimizer.step()

                running += float(loss.detach().cpu()) * len(ls)
                seen += len(ls)
                del g_t, k_t, y_raw, w_t, y_smooth, out_l, g_l, _f_l, per_ex, loss
                if step % 60 == 0:
                    gc.collect()
                    _maybe_empty_cache(device)

        scheduler.step()
        epoch_loss = running / max(seen, 1)
        losses.append(epoch_loss)
        val_rep, _val_l, val_probs, val_act = _eval_v6_cache(net, val_indices, labels_all, types_all, kin_all, bin_path, offsets, lengths, batch_size, device)
        val_acc = float(val_rep["accuracy"])
        val_auc = float(roc_auc_score(val_act, val_probs))
        val_score = 0.65 * val_auc + 0.35 * val_acc
        val_accs.append(val_acc)
        if val_score > best_val_score:
            best_val_score = val_score
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        mins = (time.perf_counter() - t0) / 60.0
        print(
            f"[v6 cut={int(round(cutoff*100))}%] epoch {epoch + 1}/{epochs}  loss={epoch_loss:.4f}  val_acc={val_acc:.1%}  val_auc={val_auc:.4f}  {mins:.1f}m",
            flush=True,
        )
        gc.collect()
        _maybe_empty_cache(device)

    if best_state is not None:
        net.load_state_dict(best_state)
    net = net.to(device)

    # Fit temperature scaling strictly on validation slice
    _vrep, val_logits, _, val_actuals = _eval_v6_cache(net, val_indices, labels_all, types_all, kin_all, bin_path, offsets, lengths, batch_size, device)
    best_temp = _fit_temperature(val_logits, val_actuals)
    net.temperature.fill_(best_temp)

    report_full, _, _, _ = _eval_v6_cache(net, test_indices, labels_all, types_all, kin_all, bin_path, offsets, lengths, batch_size, device)
    report_v5_sub, _, _, _ = _eval_v6_cache(net, v5_indices, labels_all, types_all, kin_all, bin_path, offsets, lengths, batch_size, device)
    report_full["temperature"] = best_temp
    report_full["val_best_acc"] = best_val_acc
    report_full["v5_subset_metrics"] = report_v5_sub
    report_full["losses"] = losses
    report_full["val_accs"] = val_accs
    report_full["cutoff"] = float(cutoff)
    print(
        f"--> V6 Cutoff {int(round(cutoff*100))}% (T={best_temp:.2f}): "
        f"Full-1547 Acc={report_full['accuracy']:.1%} (Prec={report_full['precision_make']:.1%}, Rec={report_full['recall_make']:.1%}, F1={report_full['f1_make']:.1%}, Brier={report_full['brier_score']:.4f}) | "
        f"V5-514 Acc={report_v5_sub['accuracy']:.1%}",
        flush=True,
    )

    final_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    ckpt_path = Path(model_path) if model_path is not None else (ROOT / "models" / f"model_v6_cut{int(round(cutoff * 100))}.pt")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "ShotVideoNetV6",
            "state_dict": final_state,
            "cutoff": float(cutoff),
            "frames": V6_FRAMES,
            "size": CLIP_SIZE,
            "rim_frames": V6_RIM_FRAMES,
            "rim_size": V6_RIM_SIZE,
            "kin_dim": V6_KIN_DIM,
            "temperature": float(best_temp),
            "threshold": 0.5,
            "metrics": report_full,
            "losses": losses,
        },
        ckpt_path,
    )
    report_full["model_path"] = str(ckpt_path)
    if clean_cache_after and cache_path.is_dir():
        shutil.rmtree(cache_path)
    return report_full


def evaluate_v6(model_path=None, cutoff=0.80, batch_size=16, seed=0, cache_dir=None, kinematics_path=None):
    """Evaluate ShotVideoNetV6 on the held-out 1,547-clip full split and 514-clip V5 subset."""
    device = training_device()
    net, params = load_shot_model(model_path=model_path)
    net = net.to(device)
    train_rows, test_rows, test_v5_subset = _split_rows_v6(seed=seed)
    rng = np.random.default_rng(seed + 106)
    tr_perm = rng.permutation(len(train_rows))
    val_count = int(0.10 * len(train_rows))
    val_sub = [train_rows[int(i)] for i in tr_perm[:val_count]]
    fit_sub = [train_rows[int(i)] for i in tr_perm[val_count:]]
    all_rows = fit_sub + val_sub + test_rows
    cache_path, kin_all = build_v6_cache(
        all_rows,
        cutoff=cutoff,
        cache_dir=cache_dir,
        kin_out_path=kinematics_path,
    )
    bin_path = cache_path / "clips.bin"
    idx_d = np.load(cache_path / "index.npz", allow_pickle=False)
    offsets = idx_d["offsets"]
    lengths = idx_d["lengths"]
    labels_all = [float(y) for _, y in all_rows]
    types_all = [_shot_type(p) for p, _ in all_rows]
    n_fit = len(fit_sub)
    n_val = len(val_sub)
    test_indices = np.arange(n_fit + n_val, len(all_rows))
    v5_set = {str(p) for p, _ in test_v5_subset}
    v5_indices = np.array([int(i) for i in test_indices if str(all_rows[int(i)][0]) in v5_set], dtype=int)
    threshold = float(params.get("threshold", 0.5))
    rep_full, _, _, _ = _eval_v6_cache(net, test_indices, labels_all, types_all, kin_all, bin_path, offsets, lengths, batch_size, device, threshold=threshold)
    rep_v5, _, _, _ = _eval_v6_cache(net, v5_indices, labels_all, types_all, kin_all, bin_path, offsets, lengths, batch_size, device, threshold=threshold)
    rep_full["v5_subset_metrics"] = rep_v5
    rep_full["cutoff"] = float(cutoff)
    return rep_full


def locate_rim(frame):
    """Lock onto an orange ring in the upper part of the frame."""
    return RimTracker().update(frame)


def _ball_center(result, last_center):
    names = result.names
    ball_ids = [index for index, name in names.items() if name == "sports ball"]
    if not ball_ids or result.boxes is None or len(result.boxes) == 0:
        return None
    boxes = result.boxes
    keep = boxes.cls.cpu().numpy().astype(int) == ball_ids[0]
    if not np.any(keep):
        return None
    xyxy = boxes.xyxy.cpu().numpy()[keep]
    centers = np.column_stack(((xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2))
    if last_center is None:
        choice = 0
    else:
        distance = np.hypot(centers[:, 0] - last_center[0], centers[:, 1] - last_center[1])
        choice = int(np.argmin(distance))
        if distance[choice] > 180:
            return None
    return (float(centers[choice, 0]), float(centers[choice, 1]))


def _draw_parabola(frame, coef, rim, last_x):
    radius = rim["radius"]
    dx = (last_x - rim["cx"]) / radius
    a, b, _c = (float(v) for v in coef)
    apex = -b / (2.0 * a) if abs(a) > 1e-8 else dx
    start, end = sorted((apex, dx))
    span = max(0.4, end - start)
    sample = np.linspace(start - 0.15 * span, end + 0.35 * span, 40)
    pixels = []
    height, width = frame.shape[:2]
    for x_norm in sample:
        y_norm = float(np.polyval(coef, x_norm))
        x_px = int(rim["cx"] + x_norm * radius)
        y_px = int(rim["cy"] + y_norm * radius)
        if 0 <= x_px < width and 0 <= y_px < height:
            pixels.append((x_px, y_px))
    if len(pixels) >= 2:
        cv2.polylines(frame, [np.array(pixels, np.int32)], False, (80, 220, 60), 2, cv2.LINE_AA)


def _skin_mask(image):
    """OpenCV skin mask used to find the face and hands inside a person box."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 40, 70), (25, 200, 255)),
        cv2.inRange(hsv, (160, 40, 70), (180, 200, 255)),
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def body_parts(frame, box):
    """Return the face and hand blobs OpenCV finds on the shooter.

    The face is the highest skin region. Other skin regions are treated as hands.
    """
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width - 1, x2), min(height - 1, y2)
    if x2 - x1 < 24 or y2 - y1 < 48:
        return None
    crop = frame[y1:y2, x1:x2]
    contours, _ = cv2.findContours(_skin_mask(crop), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    crop_h, crop_w = crop.shape[:2]
    min_area = 0.004 * crop_h * crop_w
    parts = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue
        parts.append({
            "cx": float(x1 + moments["m10"] / moments["m00"]),
            "cy": float(y1 + moments["m01"] / moments["m00"]),
            "area": float(area),
        })
    if not parts:
        return None
    parts.sort(key=lambda part: part["cy"])
    body_h = y2 - y1
    face = parts[0]
    hands = [part for part in parts[1:] if part["cy"] > face["cy"] + 0.06 * body_h]
    return {
        "box": (x1, y1, x2, y2),
        "face": face,
        "hands": hands,
        "shoulder_y": y1 + 0.32 * body_h,
        "hip_y": y1 + 0.58 * body_h,
    }


def about_to_shoot(frame, person_box, ball):
    """True when the ball is in the shooting pocket, not a dribble.

    A dribble keeps the ball below the hips. A shot starts when OpenCV sees a
    hand at chest or shoulder height next to the ball. If skin blobs are
    missed, the upper half of the person box is the fallback pocket.
    """
    if person_box is None or ball is None:
        return False, None
    parts = body_parts(frame, person_box)
    x1, y1, x2, y2 = (float(v) for v in person_box)
    body_h = max(1.0, y2 - y1)
    hip_y = y1 + 0.58 * body_h
    if ball[1] > hip_y:
        return False, parts
    if parts is not None and parts["hands"]:
        raised = [hand for hand in parts["hands"] if hand["cy"] <= parts["hip_y"]]
        if not raised:
            return False, parts
        hand = min(raised, key=lambda item: (item["cx"] - ball[0]) ** 2 + (item["cy"] - ball[1]) ** 2)
        near_hand = np.hypot(hand["cx"] - ball[0], hand["cy"] - ball[1]) < 0.5 * body_h
        hand_is_up = hand["cy"] < y1 + 0.5 * body_h
        return bool(near_hand and hand_is_up), parts
    in_pocket = (x1 - 0.15 * (x2 - x1)) <= ball[0] <= (x2 + 0.15 * (x2 - x1))
    return bool(in_pocket and ball[1] < y1 + 0.48 * body_h), parts


def _people(result):
    person_ids = [index for index, name in result.names.items() if name == "person"]
    if not person_ids or result.boxes is None or len(result.boxes) == 0:
        return []
    keep = result.boxes.cls.cpu().numpy().astype(int) == person_ids[0]
    if not np.any(keep):
        return []
    return [tuple(float(v) for v in box) for box in result.boxes.xyxy.cpu().numpy()[keep]]


def _shooter_box(people, ball):
    if not people or ball is None:
        return None
    def score(box):
        cx = 0.5 * (box[0] + box[2])
        chest_y = box[1] + 0.35 * (box[3] - box[1])
        return (cx - ball[0]) ** 2 + (chest_y - ball[1]) ** 2
    return min(people, key=score)


def _resolve_weights(weights):
    path = Path(weights)
    if path.is_file():
        return str(path)
    for candidate in (ROOT / path, ROOT / "data" / "processed" / "free_throw_yolo" / path.name):
        if candidate.is_file():
            return str(candidate)
    return weights


def _safe_logit(p):
    p = float(np.clip(p, 1e-4, 1.0 - 1e-4))
    return float(np.log(p / (1.0 - p)))


def _sigmoid(z):
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0))))


def compute_form_modifier(pose_kin):
    """Return bounded log-odds shooting-form modifier in [-0.30, +0.30] from pose angles."""
    if not isinstance(pose_kin, dict):
        return 0.0
    delta = 0.0
    knee = pose_kin.get("knee_angle")
    if knee is not None:
        if 100.0 <= knee <= 152.0:
            delta += 0.08
        elif knee > 172.0:
            delta -= 0.05
    elbow = pose_kin.get("elbow_angle")
    if elbow is not None:
        if 80.0 <= elbow <= 160.0:
            delta += 0.06
    if pose_kin.get("wrist_above_head"):
        delta += 0.08
    elif pose_kin.get("wrist_above_shoulder"):
        delta += 0.04
    lean = pose_kin.get("torso_lean_deg")
    if lean is not None:
        if lean <= 16.0:
            delta += 0.06
        elif lean >= 32.0:
            delta -= 0.10
    return float(np.clip(delta, -0.30, 0.30))


def compute_physics_make_prob(points, rim, shot_info):
    """Compute entry-angle-aware parabolic physics make probability and confidence weight."""
    if shot_info is None or rim is None or len(points) < MIN_POINTS:
        return None, 0.0, 0.0
    radius = max(1.0, float(rim["radius"]))
    xs, ys = zip(*points)
    dx = (np.asarray(xs, dtype=float) - float(rim["cx"])) / radius
    dy = (np.asarray(ys, dtype=float) - float(rim["cy"])) / radius

    # Exclude post-net vertical drop points from incoming free-flight parabola fit
    flight_end = len(dx)
    seen_high = False
    for i in range(len(dy)):
        if dy[i] <= 0.6 and abs(dx[i]) <= 2.2:
            seen_high = True
        elif seen_high and dy[i] > 1.25:
            if i >= MIN_POINTS:
                flight_end = i
            break

    use_shot = shot_info
    dx_f, dy_f = dx, dy
    if flight_end < len(dx):
        sub_shot = trajectory_features(xs[:flight_end], ys[:flight_end], rim)
        if sub_shot is not None:
            use_shot = sub_shot
            dx_f = dx[:flight_end]
            dy_f = dy[:flight_end]

    coef = use_shot["coef"]
    inliers = use_shot["inliers"]
    inlier_frac = float(np.mean(inliers))
    if inlier_frac < 0.45:
        return None, 0.0, 0.0

    y_hat = np.polyval(coef, dx_f[inliers])
    ss_res = float(np.sum((dy_f[inliers] - y_hat) ** 2))
    ss_tot = float(np.sum((dy_f[inliers] - np.mean(dy_f[inliers])) ** 2))
    r2 = float(np.clip(1.0 - ss_res / max(ss_tot, 1e-5), 0.0, 1.0))

    offset = float(use_shot["offset"])
    a, b, _c = (float(v) for v in coef)
    slope = 2.0 * a * offset + b
    entry_rad = float(np.arctan(abs(slope)))
    sin_entry = float(np.sin(entry_rad))
    # Effective horizontal hoop opening grows with steeper entry arc
    eff_radius = 0.85 * sin_entry + 0.16
    clearance = eff_radius - abs(offset)
    logit_phys = 3.4 * clearance + 0.45 * (sin_entry - 0.65)

    # Cap pure-extrapolation confidence while the ball is still far from the rim
    min_abs_dx = float(np.min(np.abs(dx)))
    prox_conf = float(np.clip(1.75 / max(min_abs_dx, 1.0), 0.28, 1.0))
    conf = float(np.clip(inlier_frac * (0.35 + 0.65 * r2) * min(1.0, len(dx_f) / 9.0) * prox_conf, 0.0, 1.0))

    # Rim-zone / net-exit crossing observation (includes ball emerging below net up to 4.5*r)
    min_dy = float(np.min(dy))
    if min_dy <= 1.25 and min_abs_dx <= 2.4 and len(dy) >= 6:
        for i in range(1, len(dy)):
            if 0.15 <= dy[i] <= 4.5 and dy[i - 1] < dy[i] and abs(dx[i]) <= 2.6:
                if abs(dx[i]) <= 0.90:
                    logit_phys += 1.65
                    conf = max(conf, 0.82)
                elif abs(dx[i]) >= 1.22:
                    logit_phys -= 1.45
                    conf = max(conf, 0.78)
                break

    return _sigmoid(logit_phys), float(logit_phys), conf


def predict_live_accuracy(
    video_logit=None,
    points=(),
    rim=None,
    shot_info=None,
    pose_kin=None,
    court_prob=None,
):
    """Calibrated log-odds fusion of court spatial prior, shooter form, physics, and video."""
    base_prior = float(court_prob) if court_prob is not None else 0.36
    form_delta = compute_form_modifier(pose_kin)
    pre_shot_logit = _safe_logit(base_prior) + form_delta
    pre_shot_prob = _sigmoid(pre_shot_logit)

    p_phys, phys_logit, phys_conf = compute_physics_make_prob(points, rim, shot_info)
    if video_logit is None and p_phys is None:
        return None, pre_shot_prob, {
            "court_prob": court_prob,
            "pre_shot_prob": pre_shot_prob,
            "phys_prob": None,
            "video_prob": None,
        }

    w_prior = 0.16
    total_w = w_prior
    total_z = w_prior * pre_shot_logit
    if p_phys is not None and phys_conf > 0.10:
        w_phys = 1.35 * phys_conf
        total_z += w_phys * phys_logit
        total_w += w_phys
    if video_logit is not None:
        w_vid = 1.20
        total_z += w_vid * float(video_logit)
        total_w += w_vid

    # Normalize gently toward calibrated log-odds scale while retaining confidence sharpness
    scale = min(1.35, total_w / 1.15)
    fused_prob = _sigmoid((total_z / max(total_w, 1e-6)) * scale)
    return fused_prob, pre_shot_prob, {
        "court_prob": court_prob,
        "pre_shot_prob": pre_shot_prob,
        "phys_prob": p_phys,
        "video_prob": _sigmoid(video_logit) if video_logit is not None else None,
    }


def _blend_live_probability(video_prob, shot_info, inlier_min=0.55):
    """Backward-compatible wrapper fusing neural video probability with parabola physics."""
    if shot_info is None:
        return video_prob
    offset = float(shot_info["offset"])
    inlier_frac = float(shot_info["inliers"].mean())
    if inlier_frac < inlier_min:
        return video_prob
    p_phys = float(1.0 / (1.0 + np.exp((abs(offset) - RIM_MAKE_FRACTION) * 3.2)))
    if video_prob is None:
        return p_phys
    return float(0.70 * video_prob + 0.30 * p_phys)


def _classify_shot(probability, threshold=0.5, margin=0.08, shot_info=None):
    """Classify a shot into ('MAKE' | 'MISS' | \"DON'T KNOW\", probability_or_none)."""
    if probability is not None:
        prob = float(np.clip(probability, 0.0, 1.0))
        if prob >= float(threshold) + margin:
            return "MAKE", prob
        if prob <= float(threshold) - margin:
            return "MISS", prob
        return "DON'T KNOW", prob
    if shot_info is not None:
        offset = abs(float(shot_info["offset"]))
        if offset <= 0.55:
            return "MAKE", None
        if offset >= 0.90:
            return "MISS", None
        return "DON'T KNOW", None
    return "DON'T KNOW", None


_STATUS_COLORS = {
    "MAKE": (80, 225, 110),
    "MISS": (75, 85, 245),
    "DON'T KNOW": (40, 200, 255),
    "shooting": (245, 205, 80),
    "dribbling": (210, 215, 220),
    "waiting": (175, 180, 190),
}


def _draw_hud(
    frame,
    pose,
    call,
    probability,
    makes,
    misses,
    unsure,
    fps,
    pose_kin,
    rim_locked,
    last_call=None,
    last_prob=None,
    court_info=None,
    pre_shot_prob=None,
):
    """Draw scaled prediction % card (live shot or court-adjusted expected accuracy) & scoreboard."""
    height, width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    ui_scale = max(0.58, min(2.6, width / 1280.0))
    pad = max(10, int(14 * ui_scale))

    active_call = call if call is not None else last_call
    active_prob = probability if call is not None else last_prob
    if active_call is not None:
        color = _STATUS_COLORS.get(active_call, (255, 255, 255))
        caption = "LIVE PREDICTION" if call is not None else "REGISTERED SHOT"
        headline = f"{active_call}  {active_prob:.0%}" if active_prob is not None else active_call
        bar_prob = active_prob
    elif pre_shot_prob is not None:
        color = _STATUS_COLORS.get(pose, (210, 215, 220))
        caption = "EXPECTED ACCURACY (COURT + FORM)"
        headline = f"{pose.upper()}   {pre_shot_prob:.1%}"
        bar_prob = pre_shot_prob
    else:
        color = _STATUS_COLORS.get(pose, (210, 215, 220))
        caption = "SHOT PREDICTION"
        headline = f"{pose.upper()}   --%"
        bar_prob = None

    limb_parts = []
    if pose_kin is not None:
        el = pose_kin.get("elbow_angle")
        kn = pose_kin.get("knee_angle")
        if el is not None:
            limb_parts.append(f"E:{el:.0f}")
        if kn is not None:
            limb_parts.append(f"K:{kn:.0f}")
    rim_tag = "RIM LOCKED" if rim_locked else "NO RIM"
    zone_tag = ""
    if court_info and court_info.get("zone"):
        hp = court_info.get("heatmap_prob")
        zone_tag = f"  |  {court_info['zone']}" + (f" ({hp:.0%})" if hp is not None else "")
    meta = f"{pose.upper()}  |  {rim_tag}  |  {fps:.0f} FPS"
    if limb_parts:
        meta += "  |  " + " ".join(limb_parts)
    if zone_tag:
        meta += zone_tag

    margin = max(12, int(16 * ui_scale))
    card_h = max(84, int(106 * ui_scale))
    head_size = cv2.getTextSize(headline, font, 0.90 * ui_scale, max(2, int(round(2.2 * ui_scale))))[0][0]
    meta_size = cv2.getTextSize(meta, font, 0.44 * ui_scale, max(1, int(round(1.0 * ui_scale))))[0][0]
    left_w = min(int(width * 0.54), max(int(360 * ui_scale), max(head_size, meta_size) + pad * 2 + 12))
    lx1, ly1 = margin, margin
    lx2, ly2 = lx1 + left_w, ly1 + card_h
    left_roi = frame[ly1:ly2, lx1:lx2]
    left_bg = left_roi.copy()
    cv2.rectangle(left_bg, (0, 0), (lx2 - lx1, ly2 - ly1), (16, 20, 26), -1)
    cv2.addWeighted(left_bg, 0.74, left_roi, 0.26, 0.0, left_roi)
    cv2.rectangle(frame, (lx1, ly1), (lx1 + max(4, int(5 * ui_scale)), ly2), color, -1)

    cv2.putText(
        frame,
        caption,
        (lx1 + pad, ly1 + int(20 * ui_scale)),
        font,
        0.42 * ui_scale,
        (170, 180, 195),
        max(1, int(round(1.0 * ui_scale))),
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        headline,
        (lx1 + pad, ly1 + int(54 * ui_scale)),
        font,
        0.90 * ui_scale,
        color,
        max(2, int(round(2.2 * ui_scale))),
        cv2.LINE_AA,
    )

    bar_x = lx1 + pad
    bar_y = ly1 + int(66 * ui_scale)
    bar_w = max(80, left_w - pad * 2)
    bar_t = max(6, int(8 * ui_scale))
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_t), (48, 54, 64), -1)
    if bar_prob is not None:
        fill_w = max(4, int(bar_w * np.clip(bar_prob, 0.0, 1.0)))
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_t), color, -1)

    cv2.putText(
        frame,
        meta,
        (lx1 + pad, ly2 - int(11 * ui_scale)),
        font,
        0.44 * ui_scale,
        (205, 214, 226),
        max(1, int(round(1.0 * ui_scale))),
        cv2.LINE_AA,
    )

    score_items = (
        ("MAKE", makes, _STATUS_COLORS["MAKE"], int(102 * ui_scale)),
        ("MISS", misses, _STATUS_COLORS["MISS"], int(102 * ui_scale)),
        ("DON'T KNOW", unsure, _STATUS_COLORS["DON'T KNOW"], int(152 * ui_scale)),
    )
    gap = max(6, int(8 * ui_scale))
    card_h_r = max(70, int(86 * ui_scale))
    total_w = sum(item[3] for item in score_items) + gap * (len(score_items) - 1)
    bx = width - margin - total_w
    by = margin
    highlight = last_call if call is None else None
    for title, count, col, box_w in score_items:
        card = frame[by:by + card_h_r, bx:bx + box_w]
        bg = card.copy()
        cv2.rectangle(bg, (0, 0), (box_w, card_h_r), (16, 20, 26), -1)
        cv2.addWeighted(bg, 0.74, card, 0.26, 0.0, card)
        cv2.rectangle(frame, (bx, by), (bx + box_w, by + max(4, int(5 * ui_scale))), col, -1)
        if highlight == title:
            cv2.rectangle(frame, (bx, by), (bx + box_w, by + card_h_r), col, max(2, int(round(2 * ui_scale))))
        cv2.putText(
            frame,
            title,
            (bx + int(10 * ui_scale), by + int(27 * ui_scale)),
            font,
            0.46 * ui_scale,
            col,
            max(1, int(round(1.2 * ui_scale))),
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            str(count),
            (bx + int(10 * ui_scale), by + card_h_r - int(14 * ui_scale)),
            font,
            1.02 * ui_scale,
            (248, 250, 252),
            max(2, int(round(2.2 * ui_scale))),
            cv2.LINE_AA,
        )
        bx += box_w + gap


def run_live(
    camera=0,
    seconds=30,
    weights=YOLO26_DET_WEIGHTS,
    pose_weights=YOLO26_POSE_WEIGHTS,
    imgsz=640,
    pose_imgsz=480,
    pose_stride=1,
    width=1280,
    height=720,
    target_fps=60,
    model_path=None,
    uncertain_margin=0.08,
    show_court_map=True,
    show_court_lines=True,
    court_stride=3,
    show_window=True,
    out_video=None,
):
    """Track ball, stick-figure limbs, YOLO26n rim, and court homography in real time.

    Fuses court position (filtered minimaxir jump-shot heatmap), shooting form,
    ball trajectory physics, and calibrated ShotVideoNetV6 to predict accuracy %
    and register MAKE / MISS / DON'T KNOW. Press q to stop.
    """
    from ultralytics import YOLO
    try:
        import court_homography as ch
    except ImportError:
        ch = None

    infer_device = training_device()
    try:
        net, params = load_shot_model(model_path=model_path)
        net = net.to(infer_device)
    except FileNotFoundError:
        net, params = None, None
    detector = YOLO(_resolve_weights(weights))
    pose_model = YOLO(_resolve_weights(pose_weights)) if pose_weights else None
    target_classes = [idx for idx, name in detector.names.items() if name in ("person", "sports ball")] or None
    is_file_source = isinstance(camera, (str, Path))

    # Warm up models before opening live camera so capture buffers don't stall during JIT/MPS setup
    warmup_w = int(width or 640)
    warmup_h = int(height or 480)
    dummy_frame = np.zeros((warmup_h, warmup_w, 3), dtype=np.uint8)
    detector.predict(
        dummy_frame,
        conf=0.18,
        imgsz=imgsz,
        device=infer_device,
        classes=target_classes,
        verbose=False,
    )
    if pose_model is not None:
        pose_model.predict(
            dummy_frame,
            conf=0.25,
            imgsz=pose_imgsz,
            device=infer_device,
            verbose=False,
        )
    rim_warmup = _get_rim_yolo(RIM_YOLO_WEIGHTS)
    if rim_warmup is not None:
        rim_warmup.predict(
            dummy_frame,
            conf=0.24,
            imgsz=640,
            device=infer_device,
            verbose=False,
        )
    if net is not None:
        if isinstance(net, ShotVideoNetV6):
            dummy_kin = np.zeros(V6_KIN_DIM, dtype=np.float32)
        elif isinstance(net, ShotVideoNetV5):
            dummy_kin = np.zeros(KINEMATIC_DIM, dtype=np.float32)
        else:
            dummy_kin = None
        predict_clip(
            [np.zeros((CLIP_SIZE, CLIP_SIZE, 3), dtype=np.uint8)],
            net,
            params,
            infer_device,
            kinematics=dummy_kin,
        )

    capture = cv2.VideoCapture(camera)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera {camera}.")
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not is_file_source:
        if width:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        if height:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        if target_fps and int(target_fps) <= 30:
            capture.set(cv2.CAP_PROP_FPS, int(target_fps))
        capture.grab()

    ball_tracker = BallTracker()
    pose_tracker = PoseTracker()
    rim_tracker = RimTracker(use_yolo=True, yolo_stride=10)
    court_tracker = ch.CourtHomographyTracker() if (ch is not None and show_court_map) else None
    src_fps = float(capture.get(cv2.CAP_PROP_FPS) or (target_fps or 30.0))
    cooldown_frames = max(36, int(round(1.6 * src_fps))) if is_file_source and src_fps > 1.0 else 0
    cooldown_until_frame = -1
    points = deque(maxlen=40)
    shot_raw_frames = deque(maxlen=28)
    shot_poses = deque(maxlen=28)
    shot_frame_count = 0
    frame_index = 0
    missed = 0
    upward_streak = 0
    below_waist_frames = 0
    makes = 0
    misses = 0
    unsure = 0
    shot_scored = False
    shot_released = False
    release_air_frames = 0
    in_shot = False
    cooldown_until = 0.0
    pose = "waiting"
    parts = None
    poses = []
    live_probability = None
    cached_video_logit = None
    last_call = None
    last_prob = None
    last_call_until = 0.0
    started = cv2.getTickCount() / cv2.getTickFrequency()
    prev_tick = started
    fps = 0.0
    threshold = float(params.get("threshold", 0.5)) if params is not None else 0.5
    window = "Basketball Trajectory Predictor"
    if show_window:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    writer = None

    def _compute_net_logit(raw_frames, pts, pose_hist, rim_now, frame_shape, s_box):
        if net is None or len(raw_frames) < 4:
            return None
        if isinstance(net, ShotVideoNetV6):
            kin_vec, _ = summarize_v6_kinematics(raw_frames, pts, pose_hist, rim_now, frame_shape, shooter_box=s_box)
        elif isinstance(net, ShotVideoNetV5):
            kin_vec, _ = summarize_shot_kinematics(pts, pose_hist, rim_now, frame_shape, max(len(raw_frames), 1))
        else:
            kin_vec = None
        _vp, _vf, v_logit = predict_clip(raw_frames, net, params, infer_device, kinematics=kin_vec, rim=rim_now, return_logit=True)
        return v_logit

    def score_active_shot(now_tick, shot_info, rim_now, frame_shape, court_prob_now, pose_kin_now):
        nonlocal makes, misses, unsure, shot_scored, live_probability, last_call, last_prob, last_call_until, cooldown_until, cooldown_until_frame, cached_video_logit
        if shot_scored or not shot_released:
            return None
        shot_scored = True
        if net is not None and len(shot_raw_frames) >= 4:
            cached_video_logit = _compute_net_logit(
                list(shot_raw_frames),
                list(points),
                list(shot_poses),
                rim_now,
                frame_shape,
                pose_tracker.shooter_box,
            )
        live_probability, _pre, _bd = predict_live_accuracy(
            video_logit=cached_video_logit,
            points=list(points),
            rim=rim_now,
            shot_info=shot_info,
            pose_kin=pose_kin_now,
            court_prob=court_prob_now,
        )
        outcome, prob = _classify_shot(live_probability, threshold=threshold, margin=uncertain_margin, shot_info=shot_info)
        if outcome == "MAKE":
            makes += 1
        elif outcome == "MISS":
            misses += 1
        else:
            unsure += 1
        last_call = outcome
        last_prob = prob
        last_call_until = now_tick + 2.5
        cooldown_until = now_tick + 1.4
        if cooldown_frames > 0:
            cooldown_until_frame = frame_index + cooldown_frames
        return outcome

    def reset_shot_state(clear_streak=False):
        nonlocal shot_frame_count, shot_scored, shot_released, release_air_frames, in_shot, live_probability, upward_streak, below_waist_frames, cached_video_logit
        points.clear()
        shot_raw_frames.clear()
        shot_poses.clear()
        shot_frame_count = 0
        below_waist_frames = 0
        release_air_frames = 0
        if clear_streak:
            upward_streak = 0
        shot_scored = False
        shot_released = False
        in_shot = False
        live_probability = None
        cached_video_logit = None

    last_shot_info = None
    last_rim = None
    last_shape = None
    last_court_prob = None
    last_pose_kin = None

    try:
        while True:
            ok, raw = capture.read()
            if not ok:
                if in_shot and shot_released and not shot_scored and len(points) >= 4 and last_shape is not None:
                    now_eof = cv2.getTickCount() / cv2.getTickFrequency()
                    score_active_shot(now_eof, last_shot_info, last_rim, last_shape, last_court_prob, last_pose_kin)
                break
            now = cv2.getTickCount() / cv2.getTickFrequency()
            if seconds is not None and now - started >= seconds:
                break
            # Normalize large 4K inputs cleanly to ~720p while keeping native webcam size
            if max(raw.shape[0], raw.shape[1]) > 1440:
                sc = 1280.0 / max(raw.shape[0], raw.shape[1])
                frame = cv2.resize(raw, (int(round(raw.shape[1] * sc)), int(round(raw.shape[0] * sc))))
            else:
                frame = raw

            dt = now - prev_tick
            prev_tick = now
            if frame_index > 0 and dt > 0:
                inst_fps = 1.0 / dt
                fps = inst_fps if fps == 0.0 else 0.85 * fps + 0.15 * inst_fps

            result = detector.predict(
                frame,
                conf=0.18,
                imgsz=imgsz,
                device=infer_device,
                classes=target_classes,
                verbose=False,
            )[0]
            det_people = _people(result)

            poses_fresh = False
            if pose_model is not None and (frame_index < 4 or frame_index % max(1, pose_stride) == 0 or not poses):
                pose_res = pose_model.predict(
                    frame,
                    conf=0.25,
                    imgsz=pose_imgsz,
                    device=infer_device,
                    verbose=False,
                )[0]
                poses = _extract_poses(pose_res)
                poses_fresh = True

            center = ball_tracker.update(frame, result, poses=poses, det_people=det_people)
            pose_kin = pose_tracker.update(poses, ball_center=center, det_people=det_people, fresh=poses_fresh)
            rim = rim_tracker.update(frame, ball_center=center, poses=poses, det_people=det_people)

            court_info = None
            if court_tracker is not None:
                if court_tracker.locked:
                    allow_court_solve = (frame_index == 0) or (frame_index % max(1, court_stride) == 0)
                else:
                    allow_court_solve = (frame_index < 3) or (frame_index % 4 == 0)
                shooter_pose = None
                if pose_tracker.shooter_box is not None and pose_tracker.kps is not None and pose_tracker.conf is not None:
                    shooter_pose = {
                        "box": pose_tracker.shooter_box,
                        "kps": pose_tracker.kps,
                        "conf": pose_tracker.conf,
                    }
                elif poses and pose_tracker.shooter_box is not None:
                    for p in poses:
                        if p["box"] == pose_tracker.shooter_box:
                            shooter_pose = p
                            break
                court_info = court_tracker.update(
                    frame,
                    rim=rim,
                    poses=poses,
                    shooter_box=pose_tracker.shooter_box,
                    shooter_pose=shooter_pose,
                    det_people=det_people,
                    recalibrate_every=18,
                    freeze_shooter=False,
                    allow_solve=allow_court_solve,
                )
            court_prob = court_info.get("heatmap_prob") if isinstance(court_info, dict) else None

            shooting, pose_info = pose_tracker.is_shooting(center)
            if shooting is None:
                shooter = pose_tracker.shooter_box or _shooter_box(det_people, center)
                shooting, parts = about_to_shoot(frame, shooter, center)
            else:
                parts = None
            active_kin = pose_info if isinstance(pose_info, dict) else pose_kin

            shot = None
            if rim is not None and len(points) >= MIN_POINTS:
                xs, ys = zip(*points)
                shot = trajectory_features(xs, ys, rim)

            scale_h = max(0.5, frame.shape[0] / 720.0)
            in_cooldown = (frame_index < cooldown_until_frame) if cooldown_frames > 0 else (now < cooldown_until)
            if center is None:
                missed += 1
                if missed > 1:
                    upward_streak = 0
                near_rim_now = (
                    rim is not None
                    and len(points) >= 4
                    and abs(points[-1][0] - rim["cx"]) <= 3.5 * rim["radius"]
                    and points[-1][1] <= rim["cy"] + 1.5 * rim["radius"]
                )
                wait_limit = (max(14, int(round(0.45 * src_fps))) if is_file_source else 10) if near_rim_now else (6 if is_file_source else 5)
                reset_limit = wait_limit + 5
                if in_shot and shot_released and not shot_scored and missed >= wait_limit and len(points) >= 4:
                    min_y_eof = min(p[1] for p in points)
                    if (points[0][1] - min_y_eof > max(10.0, 0.015 * frame.shape[0])) or (rim is not None and min_y_eof <= rim["cy"] + 3.6 * rim["radius"]) or len(points) >= 5:
                        score_active_shot(now, shot, rim, frame.shape, court_prob, active_kin)
                if missed > reset_limit:
                    reset_shot_state(clear_streak=True)
                    shot = None
                    pose = "waiting"
            else:
                if ball_tracker.vy < -1.5 * scale_h:
                    upward_streak += 1
                else:
                    upward_streak = 0
                upper_y = (pose_info["shoulder_y"] + 0.10 * pose_info["body_h"]) if isinstance(pose_info, dict) else (0.52 * frame.shape[0])
                airborne_shot = (not in_cooldown) and upward_streak >= 2 and center[1] < upper_y
                can_start = (not in_cooldown) and (shooting or airborne_shot)
                if can_start or in_shot:
                    missed = 0
                    in_shot = True
                    pose = "shooting"
                    points.append(center)
                    shot_raw_frames.append(frame.copy())
                    shot_poses.append(pose_kin)
                    shot_frame_count += 1

                    # Verify actual shot release (ball left hands above head/shoulder or entered hoop arc)
                    min_y_cur = min(p[1] for p in points)
                    sbox_gate = pose_tracker.shooter_box
                    body_h_gate = (
                        float(pose_info["body_h"])
                        if isinstance(pose_info, dict)
                        else (max(40.0, float(sbox_gate[3] - sbox_gate[1])) if sbox_gate is not None else 0.40 * frame.shape[0])
                    )
                    hip_y_gate = (
                        pose_info["hip_y"]
                        if isinstance(pose_info, dict)
                        else ((sbox_gate[1] + 0.58 * body_h_gate) if sbox_gate is not None else 0.62 * frame.shape[0])
                    )
                    sh_y_gate = (
                        pose_info["shoulder_y"]
                        if isinstance(pose_info, dict)
                        else ((sbox_gate[1] + 0.30 * body_h_gate) if sbox_gate is not None else 0.38 * frame.shape[0])
                    )
                    head_info = pose_info.get("head") if isinstance(pose_info, dict) else None
                    head_y_gate = float(head_info[1]) if head_info is not None else (
                        (sbox_gate[1] + 0.13 * body_h_gate) if sbox_gate is not None else 0.25 * frame.shape[0]
                    )
                    head_r_gate = float(head_info[2]) if head_info is not None else (0.12 * body_h_gate)

                    if pose_tracker.kps is not None and pose_tracker.conf is not None:
                        w_pts = [pose_tracker.kps[wi] for wi in (9, 10) if pose_tracker.conf[wi] >= 0.20]
                    else:
                        w_pts = []
                    if w_pts:
                        min_w_dist = min(float(np.hypot(center[0] - float(wp[0]), center[1] - float(wp[1]))) for wp in w_pts)
                        min_w_y = min(float(wp[1]) for wp in w_pts)
                        ball_above_wrists = (
                            center[1] <= (min_w_y - max(14.0 * scale_h, 0.10 * body_h_gate))
                            and min_w_dist >= max(16.0 * scale_h, 0.14 * body_h_gate)
                        )
                        ball_away = (min_w_dist >= max(24.0 * scale_h, 0.24 * body_h_gate)) or ball_above_wrists
                    else:
                        ball_away = (
                            center[1] <= (head_y_gate - 1.6 * head_r_gate)
                            or (center[1] <= (head_y_gate - 0.9 * head_r_gate) and ball_tracker.vy <= -2.0 * scale_h)
                        )

                    release_ceiling = min(sh_y_gate, head_y_gate + 0.15 * head_r_gate)
                    if ball_away and center[1] <= release_ceiling and (points[0][1] - center[1]) >= max(14.0 * scale_h, 0.02 * frame.shape[0]):
                        release_air_frames += 1
                    else:
                        release_air_frames = max(0, release_air_frames - 1)

                    if not shot_released:
                        rise_px = points[0][1] - min_y_cur
                        cond_air_release = (release_air_frames >= 2) and rise_px >= max(24.0 * scale_h, 0.14 * body_h_gate)
                        cond_high_arc = (
                            len(points) >= 5
                            and min_y_cur <= (head_y_gate - 0.85 * head_r_gate)
                            and rise_px >= max(36.0 * scale_h, 0.22 * body_h_gate)
                            and (
                                ball_away
                                or ((not w_pts) and center[1] <= head_y_gate - 1.6 * head_r_gate)
                                or center[1] <= head_y_gate - 2.2 * head_r_gate
                            )
                        )
                        cond_rim_reached = (
                            rim is not None
                            and min_y_cur <= rim["cy"] + max(24.0, 1.8 * rim["radius"])
                            and min(abs(p[0] - rim["cx"]) for p in points) <= max(55.0, 2.8 * rim["radius"])
                            and rise_px >= max(24.0 * scale_h, 0.14 * body_h_gate)
                            and (ball_away or (not w_pts) or min_y_cur <= rim["cy"] + 1.0 * rim["radius"])
                        )
                        if cond_air_release or cond_high_arc or cond_rim_reached:
                            shot_released = True

                    if shot_released and rim is not None and len(points) >= MIN_POINTS:
                        xs, ys = zip(*points)
                        shot = trajectory_features(xs, ys, rim)

                    # Detect ball returning below hip / dribble transition (never score an aborted pump fake)
                    rose_cur = (points[0][1] - min_y_cur) >= max(10.0, 0.016 * frame.shape[0])
                    returned_low = (
                        len(points) >= 5
                        and center[1] > max(hip_y_gate, min_y_cur + max(28.0, 0.05 * frame.shape[0]))
                        and ball_tracker.vy > -1.0
                    )
                    below_waist_frames = (below_waist_frames + 1) if returned_low else 0
                    pump_fake_dropped = (
                        (points[0][1] - min_y_cur) >= max(22.0 * scale_h, 0.12 * body_h_gate)
                        and center[1] >= min_y_cur + max(26.0 * scale_h, 0.15 * body_h_gate)
                        and ball_tracker.vy >= 0.0
                    )
                    aborted_gather = (
                        (not shot_released)
                        and (
                            center[1] > hip_y_gate + 0.03 * frame.shape[0]
                            or pump_fake_dropped
                            or (not shooting and center[1] > sh_y_gate + 0.08 * body_h_gate and ball_tracker.vy >= 0.0 and len(points) >= 6)
                        )
                    )
                    bounced_low = shot_scored and rose_cur and center[1] > (sh_y_gate + 0.12 * frame.shape[0]) and ball_tracker.vy < -1.5 * scale_h
                    if aborted_gather:
                        reset_shot_state(clear_streak=False)
                        shot = None
                        pose = "dribbling" if (pose_tracker.shooter_box is not None or det_people) else "waiting"
                    elif not shot_released and len(points) > 8 and (max(p[1] for p in points) - min_y_cur) < max(12.0, 0.02 * frame.shape[0]):
                        points.popleft()
                        if len(shot_raw_frames) > 8:
                            shot_raw_frames.popleft()
                        if len(shot_poses) > 8:
                            shot_poses.popleft()
                        shot_frame_count = min(shot_frame_count, len(shot_raw_frames))
                    elif below_waist_frames >= 3:
                        if shot_released and not shot_scored and (rose_cur or (rim is not None and min_y_cur <= rim["cy"] + 3.6 * rim["radius"])):
                            score_active_shot(now, shot, rim, frame.shape, court_prob, active_kin)
                        reset_shot_state(clear_streak=True)
                        shot = None
                        pose = "dribbling" if (pose_tracker.shooter_box is not None or det_people) else "waiting"
                    elif bounced_low or (shot_scored and len(points) >= 10 and not shooting and center[1] > sh_y_gate and ball_tracker.vy >= 0.0):
                        reset_shot_state(clear_streak=True)
                        shot = None
                        pose = "dribbling" if (pose_tracker.shooter_box is not None or det_people) else "waiting"
                else:
                    missed = 0
                    reset_shot_state()
                    shot = None
                    pose = "dribbling" if (pose_tracker.shooter_box is not None or det_people) else "waiting"

            last_shot_info = shot
            last_rim = rim
            last_shape = frame.shape
            last_court_prob = court_prob
            last_pose_kin = active_kin

            if net is not None and in_shot and shot_released and not shot_scored and (shot_frame_count == 6 or (shot_frame_count >= 8 and shot_frame_count % 8 == 0)):
                cached_video_logit = _compute_net_logit(
                    list(shot_raw_frames),
                    list(points),
                    list(shot_poses),
                    rim,
                    frame.shape,
                    pose_tracker.shooter_box,
                )

            fused_prob, pre_shot_prob, _bd = predict_live_accuracy(
                video_logit=cached_video_logit if (in_shot and shot_released) else None,
                points=list(points) if (in_shot and shot_released) else (),
                rim=rim,
                shot_info=shot if shot_released else None,
                pose_kin=active_kin,
                court_prob=court_prob,
            )
            if in_shot and shot_released and fused_prob is not None:
                live_probability = fused_prob

            call = None
            if in_shot and shot_released and (live_probability is not None or shot is not None):
                call, live_probability = _classify_shot(
                    live_probability,
                    threshold=threshold,
                    margin=uncertain_margin,
                    shot_info=shot,
                )

            if court_tracker is not None and show_court_lines and court_tracker.H_c2i is not None:
                ch.draw_court_overlay(frame, court_tracker.H_c2i, color=(0, 210, 145), thickness=1)
            if shot_released and shot is not None and points:
                _draw_parabola(frame, shot["coef"], rim, points[-1][0])

            if in_shot and shot_released and not shot_scored and len(points) >= 6:
                min_y = min(p[1] for p in points)
                rose_enough = (points[0][1] - min_y) >= max(14.0, 0.022 * frame.shape[0])
                reached_rim = (
                    rim is not None
                    and min_y <= rim["cy"] + max(24.0, rim["radius"] * 1.4)
                    and min(abs(p[0] - rim["cx"]) for p in points) <= max(45.0, 2.2 * rim["radius"])
                )
                near_rim_horz = rim is not None and abs(points[-1][0] - rim["cx"]) <= max(45.0, 1.8 * rim["radius"])
                descending = (points[-1][1] - points[-2][1]) > 0.5 or ball_tracker.vy > 0.6
                crossed_rim = (
                    rim is not None
                    and reached_rim
                    and near_rim_horz
                    and len(points) >= 8
                    and points[-1][1] >= rim["cy"] + 0.65 * rim["radius"]
                    and descending
                )
                fell_after_apex = (
                    (rose_enough or (rim is not None and min_y <= rim["cy"] + 3.6 * rim["radius"]))
                    and len(points) >= 8
                    and (points[-2][1] - min_y) > max(14.0, 0.022 * frame.shape[0])
                    and (points[-1][1] - min_y) > max(44.0, 0.065 * frame.shape[0])
                    and (points[-1][1] - points[-2][1]) > 0.4
                    and ball_tracker.vy > 1.2 * scale_h
                )
                if crossed_rim or fell_after_apex:
                    call = score_active_shot(now, shot, rim, frame.shape, court_prob, active_kin)

            if rim is not None:
                center_px = (int(rim["cx"]), int(rim["cy"]))
                rim_color = (0, 180, 255) if rim_tracker.missed == 0 else (0, 120, 180)
                cv2.circle(frame, center_px, int(rim["radius"]), rim_color, 2, cv2.LINE_AA)
                cv2.drawMarker(frame, center_px, rim_color, cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)

            pose_tracker.draw(frame)
            if parts is not None and pose_tracker.kps is None:
                cv2.circle(frame, (int(parts["face"]["cx"]), int(parts["face"]["cy"])), 4, (255, 200, 0), -1, cv2.LINE_AA)
                for hand in parts["hands"]:
                    cv2.circle(frame, (int(hand["cx"]), int(hand["cy"])), 4, (0, 140, 255), -1, cv2.LINE_AA)
            if shot_released:
                for point in points:
                    cv2.circle(frame, (int(point[0]), int(point[1])), 3, (0, 220, 255), -1, cv2.LINE_AA)
            if center is not None:
                cv2.circle(frame, (int(center[0]), int(center[1])), 7, (0, 255, 255), 2, cv2.LINE_AA)

            show_last_call = last_call if now <= last_call_until else None
            show_last_prob = last_prob if now <= last_call_until else None
            _draw_hud(
                frame,
                pose=pose,
                call=call,
                probability=live_probability,
                makes=makes,
                misses=misses,
                unsure=unsure,
                fps=fps,
                pose_kin=active_kin,
                rim_locked=rim is not None,
                last_call=show_last_call,
                last_prob=show_last_prob,
                court_info=court_info,
                pre_shot_prob=pre_shot_prob,
            )

            display_frame = frame
            if court_tracker is not None:
                map_h = min(frame.shape[0], 560)
                map_w = max(270, int(round(map_h * ch.COURT_WIDTH_FT / ch.HALF_COURT_LEN_FT)))
                minimap = court_tracker.render_minimap(width_px=map_w, height_px=map_h, pos_info=court_info)
                if map_h < frame.shape[0]:
                    sidebar = np.full((frame.shape[0], map_w, 3), (16, 20, 26), dtype=np.uint8)
                    y_off = (frame.shape[0] - map_h) // 2
                    sidebar[y_off:y_off + map_h] = minimap
                    minimap = sidebar
                display_frame = np.hstack([frame, minimap])

            if out_video is not None:
                if writer is None:
                    out_p = Path(out_video)
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    fps_out = capture.get(cv2.CAP_PROP_FPS) or 30.0
                    writer = cv2.VideoWriter(
                        str(out_p),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        min(30.0, float(fps_out)),
                        (display_frame.shape[1], display_frame.shape[0]),
                    )
                writer.write(display_frame)

            if show_window:
                cv2.imshow(window, display_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            frame_index += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if show_window:
            cv2.destroyAllWindows()
    return {"makes": makes, "misses": misses, "unsure": unsure, "frames": frame_index, "fps": round(fps, 1)}


if __name__ == "__main__":
    report = train()
    print(
        f"Device: {report['device']}  epochs: {report['epochs']}\n"
        f"Held-out shots: {report['shots']}  accuracy {report['accuracy']:.0%}\n"
        f"right makes {report['right_makes']}  right misses {report['right_misses']}\n"
        f"wrong makes {report['wrong_makes']}  wrong misses {report['wrong_misses']}\n"
        f"saved {report['model_path']}\n"
        f"saved {report['params_path']}"
    )
