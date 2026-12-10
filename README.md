# Basketball-Trajectory-Predictor
CIS5810 Final Project 
- Willard Sun, Ethan Xia, Riju Pant

Our project is to build a vision model that predicts the movement of basketball players and the trajectory of the basketball on a real time video feed. We want to identify if a basketball will go into the basket, based on player positioning and body shot form. The vision model will use object detection and image segmentation to identify the different targets. We will use vision transformers and/or world models to predict the direction of movement. The system will be trained on existing / previous basketball clips. In deployment, we will also use data from previous existing frames to generate a prediction of trajectory and direction.

## Running Iteration 6

### 1. Environment Setup

Run from the repository root using Python 3.12 (`.venv`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision
pip install -r requirements.txt
```

**Weights & data notes:**
- `yolo26n.pt` is tracked in git; `yolo26s.pt` and `yolo26n-pose.pt` are auto-downloaded by Ultralytics on first run if missing.
- `models/` and `data/` are excluded by `.gitignore`. For full Iteration 6 live prediction, ensure `models/model_v6_cut80.pt` (`ShotVideoNetV6`), `models/rim_yolo26n.pt` (custom `YOLO26n` rim detector), and `models/ncaa_jumpshot_heatmap.npz` (filtered minimaxir NCAA jump-shot prior) are present locally. `data/raw/Basketball_51 dataset*` is only needed to re-evaluate or retrain `ShotVideoNetV6`.

### 2. Run the Full Iteration 6 Live Predictor (`model.run_live`)

Runs YOLO26 detection + 17-keypoint pose tracking, custom `YOLO26n` rim locking, `ShotVideoNetV6` + RANSAC trajectory physics fusion, court-line homography, and the live `MAKE` / `MISS` / `DON'T KNOW` HUD (`press q` to quit):

```bash
# Live webcam (camera=0)
.venv/bin/python -c "import model; print(model.run_live(camera=0, seconds=30, show_court_map=True, show_court_lines=True))"
```

To run on a recorded gym clip and optionally save an annotated video:

```bash
.venv/bin/python -c "import model; print(model.run_live(camera='data/test/Copy of IMG_9595.MOV', seconds=None, show_court_map=True, show_court_lines=True, out_video='outputs/iter6_demo.mp4'))"
```

*(Pass `show_window=False` for headless execution when only generating `out_video` and summary counts.)*

### 3. Run Standalone Court Line Homography & Jump-Shot Heatmap (`court_homography.py`)

Runs court line segmentation, `50x47 ft` half-court homography registration, live shooter dot tracking, and the filtered minimaxir NCAA jump-shot heatmap minimap independently of shot classification (`press q` to quit):

```bash
# Live webcam
.venv/bin/python -c "import court_homography as ch; ch.run_court_homography(source=0, seconds=30.0, display=True)"

# Saved video clip with optional output video
.venv/bin/python -c "import court_homography as ch; ch.run_court_homography(source='data/test/Copy of IMG_9595.MOV', seconds=None, out_video='outputs/homography_demo.mp4', display=True)"
```

### 4. Evaluate or Retrain `ShotVideoNetV6` (Optional)

Re-score `models/model_v6_cut80.pt` on the `1,548`-clip held-out Basketball-51 split and `514`-clip V5 subset at the `80%` early-clip cutoff:

```bash
.venv/bin/python -c "import model; print(model.evaluate_v6(model_path='models/model_v6_cut80.pt', cutoff=0.80, kinematics_path='models/v6_kinematics_cut80.npz'))"
```

Retrain `ShotVideoNetV6` from scratch across all `10,311` Basketball-51 clips (cleans up the temporary binary cache afterward):

```bash
.venv/bin/python -c "import model; print(model.train_v6(cutoff=0.80, epochs=8, batch_size=16, lr=1.2e-4, kinematics_path='models/v6_kinematics_cut80.npz', model_path='models/model_v6_cut80.pt', clean_cache_after=True))"
```

### 5. Run from `main.ipynb`

Open `main.ipynb` with the `.venv` Python kernel and execute the Iteration 6 cells at the bottom of the notebook (`iter6_homography`, `iter6_eval_plot`, and `iter6_live`). By default, `RETRAIN_V6 = False` and `REEVAL_V6 = False` load the saved metrics in `data/processed/shot_model_v6/metrics_cut80.json` before displaying the plots; toggle `RUN_LIVE_HOMOGRAPHY = True` or run the final cell to open a live camera window.
