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
from torchvision.models import resnet18
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data" / "raw" / "Basketball_51 dataset"
# MODEL_PATH = ROOT / "models" / "model.pt"
# PARAMS_PATH = ROOT / "models" / "shot_params.npz"
# EVAL_DIR = ROOT / "data" / "processed" / "shot_model"
# CLIP_FRAMES = 8
# CLIP_SIZE = 160
# CLIP_MEAN = 0.5
# CLIP_STD = 0.5

# put model_v4_cut80.pt inside local models/ folder and run python3 -c "import model_v4_cut65.pt; model_v4_cut65.pt.run_live(camera=0, seconds=None)"
MODEL_PATH = ROOT / "models" / "model_v4_cut80.pt"  # model_v4_cut65.pt
V5_MODEL_CANDIDATES = (
    ROOT / "models" / "model_v5_cut80.pt",
    ROOT / "models" / "model_v5_cut100.pt",
    ROOT / "models" / "model_v4_cut80.pt",
    ROOT / "models" / "model.pt",
)
PARAMS_PATH = ROOT / "models" / "shot_params.npz"
EVAL_DIR = ROOT / "data" / "processed" / "shot_model"
CLIP_FRAMES = 8
CLIP_SIZE = 160
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
CLIP_MEAN = 0.5
CLIP_STD = 0.5
YOLO26_DET_WEIGHTS = "yolo26s.pt"
YOLO26_POSE_WEIGHTS = "yolo26n-pose.pt"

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
    if arch == "ShotVideoNetV5" or "motion_net.0.weight" in state:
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
    params["arch"] = "ShotVideoNetV5" if isinstance(net, ShotVideoNetV5) else "ShotVideoNet"
    params["model_path"] = str(resolved)
    if "frames" in checkpoint:
        params["frames"] = np.int32(checkpoint["frames"])
    if "size" in checkpoint:
        params["size"] = np.int32(checkpoint["size"])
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


def predict_clip(frames, net, params, device=None, kinematics=None):
    """Return P(make) and whether that probability clears the threshold."""
    if device is None:
        device = training_device()
    net = net.to(device)
    n_frames = int(params.get("frames", CLIP_FRAMES))
    size = int(params.get("size", CLIP_SIZE))
    clip = torch.tensor(frames_to_clip(frames, n_frames=n_frames, size=size), device=device).unsqueeze(0)
    with torch.no_grad():
        if isinstance(net, ShotVideoNetV5):
            kin_tensor = None
            if kinematics is not None:
                kin_tensor = torch.tensor(
                    np.asarray(kinematics, dtype=np.float32),
                    device=device,
                ).unsqueeze(0)
            logits = net(clip, kin_tensor)
        else:
            logits = net(clip)
        probability = float(torch.sigmoid(logits).item())
    return probability, probability >= float(params["threshold"])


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

    def update(self, frame, det_result, poses=None, det_people=None, conf_min=0.18, strict_conf=0.22):
        self.head_rejected = 0
        if det_result is None or det_result.boxes is None or len(det_result.boxes) == 0:
            self.missed += 1
            return None
        names = det_result.names
        ball_ids = [index for index, name in names.items() if name == "sports ball"]
        if not ball_ids:
            self.missed += 1
            return None

        boxes = det_result.boxes
        keep = boxes.cls.cpu().numpy().astype(int) == ball_ids[0]
        if not np.any(keep):
            self.missed += 1
            return None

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
                if np.hypot(cx - hx, cy - hy) < 1.35 * hr:
                    continuing = pred is not None and np.hypot(cx - pred[0], cy - pred[1]) < 0.85 * hr and speed > 4.0 * scale
                    wrist_hold = any(np.hypot(cx - wx, cy - wy) < 1.25 * hr for wx, wy in wrists)
                    high_conf_ball = float(conf) >= 0.58 and orange >= 0.16
                    if not (high_conf_ball or (continuing and orange >= 0.14) or (wrist_hold and orange >= 0.20 and float(conf) >= 0.28)):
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
                if float(conf) < strict_conf and not (float(conf) >= conf_min and orange >= 0.18):
                    continue
                score = float(conf) + 0.30 * orange + (0.15 if near_wrist else 0.0)

            if score > best_score:
                best_score = score
                best_center = (cx, cy)

        if best_center is None:
            self.missed += 1
            if self.center is not None and self.missed <= 5:
                self.center = (self.center[0] + self.vx, self.center[1] + self.vy + 0.55)
            elif self.missed > 10:
                self.reset()
            return None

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

    def update(self, poses, ball_center=None, det_people=None):
        self.all_poses = poses or []
        if not self.all_poses:
            self.missed += 1
            if self.missed > 12:
                self.reset()
            if det_people and ball_center is not None:
                self.shooter_box = _shooter_box(det_people, ball_center)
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
                valid = new_conf >= 0.22
                self.kps[valid] = self.alpha * new_kps[valid] + (1.0 - self.alpha) * self.kps[valid]
                self.conf = np.where(valid, np.maximum(new_conf, 0.5 * self.conf), self.conf * 0.8)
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
                near_ball = np.hypot(wx - ball_center[0], wy - ball_center[1]) < 0.62 * body_h
                raised = wy <= info["shoulder_y"] + 0.16 * body_h
                if near_ball and raised:
                    return True, info
        if info["wrist_above_shoulder"] and (info["elbow_angle"] or 0.0) >= 95.0 and ball_center[1] < info["shoulder_y"] + 0.2 * body_h:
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


class RimTracker:
    """ROI-localized orange-rim tracker with person/ball exclusion and velocity smoothing."""

    def __init__(self):
        self.rim = None
        self.vx = 0.0
        self.vy = 0.0
        self.missed = 0
        self.pending = None
        self.pending_hits = 0

    def reset(self):
        self.rim = None
        self.vx = 0.0
        self.vy = 0.0
        self.missed = 0
        self.pending = None
        self.pending_hits = 0

    def update(self, frame, ball_center=None, poses=None, det_people=None):
        height, width = frame.shape[:2]
        use_roi = self.rim is not None and self.missed <= 10
        if use_roi:
            px = self.rim["cx"] + self.vx
            py = self.rim["cy"] + self.vy
            half = max(100.0, 3.2 * self.rim["radius"], 0.14 * width)
            x1 = max(0, int(px - half))
            y1 = max(0, int(py - half))
            x2 = min(width, int(px + half))
            y2 = min(int(height * 0.82), int(py + half))
            if x2 - x1 < 24 or y2 - y1 < 24:
                use_roi = False
        if not use_roi:
            x1, y1, x2, y2 = 0, 0, width, int(height * 0.58)

        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            self.missed += 1
            return self.rim

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask1 = cv2.inRange(hsv, (0, 115, 65), (15, 255, 255))
        mask2 = cv2.inRange(hsv, (166, 115, 65), (180, 255, 255))
        mask = cv2.bitwise_or(mask1, mask2)
        k_size = 3 if width < 640 else 5
        kernel = np.ones((k_size, k_size), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        person_boxes = [p["box"] for p in (poses or [])] + list(det_people or [])
        max_dim = max(width, height)
        min_area = max(12.0, 0.00010 * width * height)
        min_bw = max(6, int(0.015 * width))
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
            if aspect < 1.05 or aspect > 6.5:
                continue
            cx = float(x1 + bx + 0.5 * bw)
            cy = float(y1 + by + 0.5 * bh)
            if cy < 0.005 * height or cy > 0.56 * height:
                continue
            radius = float(np.clip(0.5 * bw, 0.010 * max_dim, 0.080 * max_dim))

            if ball_center is not None and np.hypot(cx - ball_center[0], cy - ball_center[1]) < max(18.0, 1.4 * radius):
                continue
            if any((pb[0] <= cx <= pb[2] and pb[1] <= cy <= pb[1] + 0.65 * (pb[3] - pb[1])) for pb in person_boxes):
                continue

            nx1 = max(0, int(cx - 1.3 * radius))
            nx2 = min(width, int(cx + 1.3 * radius))
            ny1 = max(0, int(cy + 0.15 * radius))
            ny2 = min(height, int(cy + 2.8 * radius))
            net_score = 0.0
            if ny2 - ny1 >= 6 and nx2 - nx1 >= 6:
                net_bgr = frame[ny1:ny2, nx1:nx2]
                net_hsv = cv2.cvtColor(net_bgr, cv2.COLOR_BGR2HSV)
                white = float(np.mean(cv2.inRange(net_hsv, (0, 0, 110), (180, 90, 255)) > 0))
                edges = float(np.mean(cv2.Canny(cv2.cvtColor(net_bgr, cv2.COLOR_BGR2GRAY), 40, 120) > 0))
                if self.rim is None and edges < 0.020:
                    continue
                net_score = (0.4 + white) * (0.2 + 6.0 * edges)

            side = 1.0 - min(cx, width - cx) / (0.5 * width + 1e-6)
            score = (radius ** 0.85) * (0.3 + net_score) * (0.35 + side) + 0.015 * area
            if self.rim is not None:
                pred_x = self.rim["cx"] + self.vx
                pred_y = self.rim["cy"] + self.vy
                score -= 0.05 * float(np.hypot(cx - pred_x, cy - pred_y))
            if best is None or score > best[0]:
                best = (score, {"cx": cx, "cy": cy, "radius": radius})

        if best is None:
            self.missed += 1
            if self.rim is not None and self.missed <= 12:
                self.rim["cx"] = float(np.clip(self.rim["cx"] + 0.7 * self.vx, 0.0, float(width)))
                self.rim["cy"] = float(np.clip(self.rim["cy"] + 0.7 * self.vy, 0.0, float(height)))
            elif self.missed > 24:
                self.reset()
            return self.rim

        cand = best[1]
        if self.rim is not None:
            jump = float(np.hypot(cand["cx"] - self.rim["cx"], cand["cy"] - self.rim["cy"]))
            if jump > max(85.0, 0.22 * width):
                if self.pending is not None and np.hypot(cand["cx"] - self.pending["cx"], cand["cy"] - self.pending["cy"]) < 40.0:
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
                "cx": float(0.35 * cand["cx"] + 0.65 * self.rim["cx"]),
                "cy": float(0.35 * cand["cy"] + 0.65 * self.rim["cy"]),
                "radius": float(0.20 * cand["radius"] + 0.80 * self.rim["radius"]),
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


def _blend_live_probability(video_prob, shot_info, inlier_min=0.55):
    """Fuse neural video probability with geometric parabola arrival physics when locked."""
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
):
    """Draw a scaled, color-coded prediction % card and MAKE/MISS/DON'T KNOW scoreboard."""
    height, width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    ui_scale = max(0.85, min(2.6, min(width / 1280.0, height / 720.0)))
    pad = max(12, int(14 * ui_scale))

    active_call = call if call is not None else last_call
    active_prob = probability if call is not None else last_prob
    if active_call is not None:
        color = _STATUS_COLORS.get(active_call, (255, 255, 255))
        caption = "LIVE PREDICTION" if call is not None else "REGISTERED SHOT"
        headline = f"{active_call}  {active_prob:.0%}" if active_prob is not None else active_call
    else:
        color = _STATUS_COLORS.get(pose, (210, 215, 220))
        caption = "SHOT PREDICTION"
        headline = f"{pose.upper()}   --%"

    limb_parts = []
    if pose_kin is not None:
        el = pose_kin.get("elbow_angle")
        kn = pose_kin.get("knee_angle")
        if el is not None:
            limb_parts.append(f"E:{el:.0f}")
        if kn is not None:
            limb_parts.append(f"K:{kn:.0f}")
    rim_tag = "RIM LOCKED" if rim_locked else "NO RIM"
    meta = f"{pose.upper()}  |  {rim_tag}  |  {fps:.0f} FPS"
    if limb_parts:
        meta += "  |  " + " ".join(limb_parts)

    # Top-left translucent prediction card
    margin = max(12, int(16 * ui_scale))
    card_h = max(84, int(106 * ui_scale))
    head_size = cv2.getTextSize(headline, font, 0.92 * ui_scale, max(2, int(round(2.2 * ui_scale))))[0][0]
    meta_size = cv2.getTextSize(meta, font, 0.46 * ui_scale, max(1, int(round(1.1 * ui_scale))))[0][0]
    left_w = min(int(width * 0.44), max(int(360 * ui_scale), max(head_size, meta_size) + pad * 2 + 12))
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
        0.92 * ui_scale,
        color,
        max(2, int(round(2.2 * ui_scale))),
        cv2.LINE_AA,
    )

    bar_x = lx1 + pad
    bar_y = ly1 + int(66 * ui_scale)
    bar_w = max(80, left_w - pad * 2)
    bar_t = max(6, int(8 * ui_scale))
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_t), (48, 54, 64), -1)
    if active_prob is not None:
        fill_w = max(4, int(bar_w * np.clip(active_prob, 0.0, 1.0)))
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_t), color, -1)

    cv2.putText(
        frame,
        meta,
        (lx1 + pad, ly2 - int(11 * ui_scale)),
        font,
        0.46 * ui_scale,
        (205, 214, 226),
        max(1, int(round(1.1 * ui_scale))),
        cv2.LINE_AA,
    )

    # Top-right persistent color-coded MAKE / MISS / DON'T KNOW scoreboard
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
    pose_stride=2,
    width=1280,
    height=720,
    target_fps=60,
    model_path=None,
    uncertain_margin=0.08,
):
    """Track ball, stick-figure limbs, and rim with YOLO26 + ShotVideoNet.

    Registers each shot as MAKE, MISS, or DON'T KNOW with a live prediction %
    and persistent scoreboard. Press q to stop.
    """
    from ultralytics import YOLO

    infer_device = training_device()
    try:
        net, params = load_shot_model(model_path=model_path)
        net = net.to(infer_device)
    except FileNotFoundError:
        net, params = None, None
    detector = YOLO(_resolve_weights(weights))
    pose_model = YOLO(_resolve_weights(pose_weights)) if pose_weights else None
    target_classes = [idx for idx, name in detector.names.items() if name in ("person", "sports ball")] or None
    capture = cv2.VideoCapture(camera)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera {camera}.")
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if width:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    if height:
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
    if target_fps:
        capture.set(cv2.CAP_PROP_FPS, int(target_fps))

    warmup_w = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or int(width or 640)
    warmup_h = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or int(height or 480)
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
    if net is not None:
        dummy_kin = np.zeros(KINEMATIC_DIM, dtype=np.float32) if isinstance(net, ShotVideoNetV5) else None
        predict_clip(
            [np.zeros((CLIP_SIZE, CLIP_SIZE, 3), dtype=np.uint8)],
            net,
            params,
            infer_device,
            kinematics=dummy_kin,
        )

    ball_tracker = BallTracker()
    pose_tracker = PoseTracker()
    rim_tracker = RimTracker()
    points = deque(maxlen=40)
    shot_frames = deque(maxlen=24)
    shot_poses = deque(maxlen=24)
    shot_frame_count = 0
    frame_index = 0
    missed = 0
    upward_streak = 0
    makes = 0
    misses = 0
    unsure = 0
    shot_scored = False
    in_shot = False
    pose = "waiting"
    parts = None
    poses = []
    live_probability = None
    last_call = None
    last_prob = None
    last_call_until = 0.0
    started = cv2.getTickCount() / cv2.getTickFrequency()
    prev_tick = started
    fps = 0.0
    threshold = float(params.get("threshold", 0.5)) if params is not None else 0.5
    window = "Free throw"

    def score_active_shot(now_tick, shot_info, rim_now, frame_shape):
        nonlocal makes, misses, unsure, shot_scored, live_probability, last_call, last_prob, last_call_until
        if shot_scored:
            return None
        shot_scored = True
        if net is not None and len(shot_frames) >= 4:
            kin_vec, _ = summarize_shot_kinematics(
                list(points),
                list(shot_poses),
                rim_now,
                frame_shape,
                max(len(shot_frames), 1),
            )
            vid_prob, _ = predict_clip(list(shot_frames), net, params, infer_device, kinematics=kin_vec)
            live_probability = _blend_live_probability(vid_prob, shot_info)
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
        return outcome

    def reset_shot_state(clear_streak=False):
        nonlocal shot_frame_count, shot_scored, in_shot, live_probability, upward_streak
        points.clear()
        shot_frames.clear()
        shot_poses.clear()
        shot_frame_count = 0
        if clear_streak:
            upward_streak = 0
        shot_scored = False
        in_shot = False
        live_probability = None

    last_shot_info = None
    last_rim = None
    last_shape = None

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                if in_shot and not shot_scored and len(points) >= 5 and last_shape is not None:
                    now_eof = cv2.getTickCount() / cv2.getTickFrequency()
                    score_active_shot(now_eof, last_shot_info, last_rim, last_shape)
                break
            now = cv2.getTickCount() / cv2.getTickFrequency()
            if seconds is not None and now - started >= seconds:
                break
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

            if pose_model is not None and (frame_index < 4 or frame_index % max(1, pose_stride) == 0 or not poses):
                pose_res = pose_model.predict(
                    frame,
                    conf=0.25,
                    imgsz=pose_imgsz,
                    device=infer_device,
                    verbose=False,
                )[0]
                poses = _extract_poses(pose_res)

            center = ball_tracker.update(frame, result, poses=poses, det_people=det_people)
            pose_kin = pose_tracker.update(poses, ball_center=center, det_people=det_people)
            rim = rim_tracker.update(frame, ball_center=center, poses=poses, det_people=det_people)

            shooting, pose_info = pose_tracker.is_shooting(center)
            if shooting is None:
                shooter = pose_tracker.shooter_box or _shooter_box(det_people, center)
                shooting, parts = about_to_shoot(frame, shooter, center)
            else:
                parts = None

            shot = None
            if rim is not None and len(points) >= MIN_POINTS:
                xs, ys = zip(*points)
                shot = trajectory_features(xs, ys, rim)

            if center is None:
                missed += 1
                if in_shot and not shot_scored and missed >= 6 and len(points) >= 5:
                    score_active_shot(now, shot, rim, frame.shape)
                if missed > 12:
                    reset_shot_state(clear_streak=True)
                    shot = None
                    pose = "waiting"
            else:
                if ball_tracker.vy < -2.2:
                    upward_streak += 1
                else:
                    upward_streak = 0
                upper_y = (pose_info["shoulder_y"] + 0.08 * pose_info["body_h"]) if isinstance(pose_info, dict) else (0.50 * frame.shape[0])
                airborne_shot = upward_streak >= 2 and center[1] < upper_y
                if shooting or airborne_shot or in_shot:
                    missed = 0
                    in_shot = True
                    pose = "shooting"
                    points.append(center)
                    shot_frames.append(cv2.resize(frame, (CLIP_SIZE, CLIP_SIZE)))
                    shot_poses.append(pose_kin)
                    shot_frame_count += 1
                    if rim is not None and len(points) >= MIN_POINTS:
                        xs, ys = zip(*points)
                        shot = trajectory_features(xs, ys, rim)
                else:
                    missed = 0
                    if in_shot and not shot_scored and len(points) >= 5:
                        score_active_shot(now, shot, rim, frame.shape)
                    reset_shot_state()
                    shot = None
                    pose = "dribbling" if (pose_tracker.shooter_box is not None or det_people) else "waiting"

            last_shot_info = shot
            last_rim = rim
            last_shape = frame.shape

            if net is not None and in_shot and shot_frame_count >= 4 and shot_frame_count % 4 == 0:
                kin_vec, _ = summarize_shot_kinematics(
                    list(points),
                    list(shot_poses),
                    rim,
                    frame.shape,
                    max(len(shot_frames), 1),
                )
                vid_prob, _ = predict_clip(list(shot_frames), net, params, infer_device, kinematics=kin_vec)
                live_probability = _blend_live_probability(vid_prob, shot)

            call = None
            if in_shot and (live_probability is not None or shot is not None):
                call, live_probability = _classify_shot(
                    live_probability,
                    threshold=threshold,
                    margin=uncertain_margin,
                    shot_info=shot,
                )

            if shot is not None and points:
                _draw_parabola(frame, shot["coef"], rim, points[-1][0])

            if in_shot and not shot_scored and len(points) >= 6:
                min_y = min(p[1] for p in points)
                reached_rim = rim is not None and min_y <= rim["cy"] + max(24.0, rim["radius"] * 1.2)
                crossed_rim = (
                    rim is not None
                    and reached_rim
                    and len(points) >= 8
                    and points[-1][1] >= rim["cy"] - 0.3 * rim["radius"]
                    and ball_tracker.vy > 0.8
                )
                fell_after_apex = (
                    len(points) >= 8
                    and (points[-1][1] - min_y) > max(24.0, 0.04 * frame.shape[0])
                    and ball_tracker.vy > 1.2
                )
                if crossed_rim or fell_after_apex:
                    call = score_active_shot(now, shot, rim, frame.shape)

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
                pose_kin=pose_info if isinstance(pose_info, dict) else pose_kin,
                rim_locked=rim is not None,
                last_call=show_last_call,
                last_prob=show_last_prob,
            )
            cv2.imshow(window, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            frame_index += 1
    finally:
        capture.release()
        cv2.destroyAllWindows()
    return {"makes": makes, "misses": misses, "unsure": unsure}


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
