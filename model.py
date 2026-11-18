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

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data" / "raw" / "Basketball_51 dataset"
MODEL_PATH = ROOT / "models" / "model.pt"
PARAMS_PATH = ROOT / "models" / "shot_params.npz"
EVAL_DIR = ROOT / "data" / "processed" / "shot_model"
CLIP_FRAMES = 8
CLIP_SIZE = 160
CLIP_MEAN = 0.5
CLIP_STD = 0.5

FEATURE_NAMES = (
    "poly_a",
    "apex_y",
    "arrival_offset",
    "inlier_fraction",
)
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


def load_shot_model(model_path=MODEL_PATH, params_path=PARAMS_PATH):
    if not model_path.is_file() or not params_path.is_file():
        raise FileNotFoundError("Train the shot model first. Run the Train cell in main.ipynb.")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", {})
    if not any(key.startswith("backbone.") for key in state):
        raise FileNotFoundError(
            "models/model.pt is the small 705-parameter network from the fast run, "
            "not ShotVideoNet. Run the Train cell. The video checkpoint is about 45 MB."
        )
    net = ShotVideoNet()
    net.load_state_dict(state)
    net.eval()
    params = np.load(params_path, allow_pickle=False)
    return net, {key: params[key] for key in params.files}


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


def frames_to_clip(frames):
    """Turn recent BGR camera frames into the network's clip tensor layout."""
    size = CLIP_SIZE
    chosen = frames if len(frames) <= CLIP_FRAMES else [frames[int(i)] for i in np.linspace(0, len(frames) - 1, CLIP_FRAMES)]
    images = []
    for frame in chosen:
        image = cv2.cvtColor(cv2.resize(frame, (size, size)), cv2.COLOR_BGR2RGB)
        images.append(image.astype(np.float32) / 255.0)
    while len(images) < CLIP_FRAMES:
        images.append(images[-1])
    clip = np.stack(images[:CLIP_FRAMES])
    clip = (clip - CLIP_MEAN) / CLIP_STD
    return np.transpose(clip, (0, 3, 1, 2))


def predict_clip(frames, net, params, device=None):
    """Return P(make) and whether that probability clears the threshold."""
    if device is None:
        device = training_device()
    net = net.to(device)
    clip = torch.tensor(frames_to_clip(frames), device=device).unsqueeze(0)
    with torch.no_grad():
        probability = float(torch.sigmoid(net(clip)).item())
    return probability, probability >= float(params["threshold"])


def locate_rim(frame):
    """Lock onto an orange ring in the upper part of the frame."""
    height, width = frame.shape[:2]
    roi = frame[: int(height * 0.75)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (4, 90, 70), (28, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 60:
            continue
        (x, y), radius = cv2.minEnclosingCircle(contour)
        if radius < 8 or radius > 0.18 * width:
            continue
        score = area - 0.2 * abs(x - width / 2)
        if best is None or score > best[0]:
            best = (score, float(x), float(y), float(radius))
    if best is None:
        return None
    _, x, y, radius = best
    return {"cx": x, "cy": y, "radius": radius}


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


def run_live(camera=0, seconds=30, weights="yolov8s.pt"):
    """Plot the parabola only after OpenCV sees a shooting pose.

    Dribbles are ignored. Press q to stop. `seconds` caps the run; pass None
    to run until q. The on-screen percentage is the model's make confidence.
    """
    from ultralytics import YOLO

    try:
        net, params = load_shot_model()
    except FileNotFoundError:
        net, params = None, None
    infer_device = training_device()
    detector = YOLO(weights)
    capture = cv2.VideoCapture(camera)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera {camera}.")

    points = deque(maxlen=40)
    shot_frames = deque(maxlen=24)
    missed = 0
    rim = None
    makes = 0
    misses = 0
    accuracies = []
    shot_open = False
    in_shot = False
    pose = "waiting"
    parts = None
    live_probability = None
    live_accuracy = None
    started = cv2.getTickCount() / cv2.getTickFrequency()
    window = "Free throw"

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            now = cv2.getTickCount() / cv2.getTickFrequency()
            if seconds is not None and now - started >= seconds:
                break

            found = locate_rim(frame)
            if found is not None:
                rim = found
            result = detector.predict(frame, conf=0.15, imgsz=640, verbose=False)[0]
            last = points[-1] if points else None
            center = _ball_center(result, last)
            shooter = _shooter_box(_people(result), center)
            shooting, parts = about_to_shoot(frame, shooter, center)
            if center is None:
                missed += 1
                if missed > 20:
                    points.clear()
                    shot_frames.clear()
                    shot_open = False
                    in_shot = False
                    pose = "waiting"
                    live_probability = None
                    live_accuracy = None
            elif shooting or in_shot:
                missed = 0
                in_shot = True
                pose = "shooting"
                points.append(center)
                shot_frames.append(frame.copy())
            else:
                missed = 0
                pose = "dribbling" if shooter is not None else "waiting"
                points.clear()
                shot_frames.clear()
                shot_open = False
                live_probability = None
                live_accuracy = None

            if net is not None and in_shot and len(shot_frames) >= 4 and len(shot_frames) % 6 == 0:
                live_probability, called_now = predict_clip(list(shot_frames), net, params, infer_device)
                live_accuracy = live_probability if called_now else 1.0 - live_probability
            probability = live_probability
            call = None
            if probability is not None and params is not None:
                call = "MAKE" if probability >= float(params["threshold"]) else "MISS"
            if rim is not None and len(points) >= MIN_POINTS:
                xs, ys = zip(*points)
                shot = trajectory_features(xs, ys, rim)
                if shot is not None:
                    _draw_parabola(frame, shot["coef"], rim, xs[-1])
                    crossed = ys[-1] > rim["cy"] and len(points) >= 8
                    if crossed and not shot_open:
                        shot_open = True
                        if net is not None and len(shot_frames) >= 4:
                            probability, called_make = predict_clip(list(shot_frames), net, params, infer_device)
                            live_probability = probability
                            live_accuracy = probability if called_make else 1.0 - probability
                        else:
                            called_make = is_make(shot["offset"])
                            probability = None
                            live_accuracy = None
                        call = "MAKE" if called_make else "MISS"
                        if live_accuracy is not None:
                            accuracies.append(live_accuracy)
                        if called_make:
                            makes += 1
                        else:
                            misses += 1
                    if ys[-1] < rim["cy"] - rim["radius"]:
                        shot_open = False

            if rim is not None:
                center_px = (int(rim["cx"]), int(rim["cy"]))
                cv2.circle(frame, center_px, int(rim["radius"]), (0, 180, 255), 2, cv2.LINE_AA)
            if shooter is not None:
                cv2.rectangle(frame, (int(shooter[0]), int(shooter[1])), (int(shooter[2]), int(shooter[3])), (180, 180, 180), 1, cv2.LINE_AA)
            if parts is not None:
                cv2.circle(frame, (int(parts["face"]["cx"]), int(parts["face"]["cy"])), 4, (255, 200, 0), -1, cv2.LINE_AA)
                for hand in parts["hands"]:
                    cv2.circle(frame, (int(hand["cx"]), int(hand["cy"])), 4, (0, 140, 255), -1, cv2.LINE_AA)
            for point in points:
                cv2.circle(frame, (int(point[0]), int(point[1])), 3, (0, 220, 255), -1, cv2.LINE_AA)
            if call is None or probability is None:
                label = pose if call is None else call
            else:
                label = f"{call}   chance {probability:.0%}"
            cv2.putText(frame, label, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            if live_accuracy is None:
                detail = f"session calls  make {makes}   miss {misses}"
            else:
                average = sum(accuracies) / len(accuracies) if accuracies else live_accuracy
                detail = f"predicted accuracy {live_accuracy:.0%}    session avg {average:.0%}"
            cv2.putText(frame, detail, (16, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(window, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
    return {"makes": makes, "misses": misses}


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
