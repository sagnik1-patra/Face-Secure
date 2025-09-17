FaceSecure — Liveness & Face Anti-Spoofing (Dataset → Features → Metrics → Prediction)

A compact, reproducible pipeline to:

Index your dataset (images/videos across classes like real, print, mask, silicone, etc.)

Build ML artifacts (H5/PKL/YAML/JSON) with robust LBP features

Train & evaluate (5-fold CV accuracy graph + confusion-matrix heatmap)

Predict on a new image/video with inline preview and saved JSON result

Optimized for Windows paths and Jupyter use, with graceful handling for video/GIF previews.

![Confusion Matrix Heatmap](facesecure_confusion_matrix_heatmap.png)
📁 Project Layout (local)
C:\Users\sagni\Downloads\Face Secure\
│
├─ archive (1)\files\
│   ├─ silicone\   # videos/images
│   ├─ monitor\
│   ├─ outline\
│   ├─ print\
│   ├─ print_cut\
│   ├─ real\
│   └─ mask\
│
├─ build_facesecure_artifacts.py                    # 1) dataset → features/artifacts
├─ facesecure_accuracy_and_heatmap.py              # 2) save graphs/metrics (CLI)
├─ facesecure_show_accuracy_and_heatmap.py         # 2') show+save graphs (Jupyter)
├─ facesecure_predict.py                           # 3) CLI prediction
└─ (Jupyter cell) predict_video_and_save()         # 3') Jupyter prediction with preview

🔧 Requirements

Install once (recommended: a clean virtual environment):

pip install numpy pandas scikit-learn matplotlib h5py pyyaml tqdm scikit-image opencv-python-headless
# Optional, for GIF previews in prediction:
pip install imageio


Why opencv-python-headless? Fewer GUI dependencies; perfect for servers and notebooks.
If you need OpenCV’s GUI windows (cv2.imshow), switch to opencv-python.

1) Build Artifacts (dataset → features)

Script: build_facesecure_artifacts.py
What it does:

Recursively scans your 7 folders:
silicone, monitor, outline, print, print_cut, real, mask

Extracts LBP texture features

Images → 59-D histogram (uniform LBP, P=8, R=1)

Videos → mean+std pooled histograms across sampled frames (≈118-D)

Makes a stratified train/val split

Saves:

facesecure_index.h5 (X, y, filenames, media_type, split, attrs)

facesecure_index.pkl (DataFrame with features + meta)

facesecure_index.yaml (label map + stats)

facesecure_index.json (compact index for tooling)

Run:

python build_facesecure_artifacts.py


Outputs (saved to):

C:\Users\sagni\Downloads\Face Secure\
  facesecure_index.h5
  facesecure_index.pkl
  facesecure_index.yaml
  facesecure_index.json

2) Accuracy Graph & Confusion-Matrix Heatmap
Option A — CLI (save images only)

Script: facesecure_accuracy_and_heatmap.py
Outputs:

facesecure_accuracy_curve.png (5-fold CV)

facesecure_confusion_matrix_heatmap.png (held-out validation)

facesecure_cv_scores.csv

facesecure_classification_report.txt

Run:

python facesecure_accuracy_and_heatmap.py

Option B — Jupyter (show + save)

Script: facesecure_show_accuracy_and_heatmap.py
Run inside your notebook:

# Will display plots inline and also save to the Face Secure folder
%run facesecure_show_accuracy_and_heatmap.py


By default we use an SVM (RBF) + StandardScaler.
Change MODEL_CHOICE to "logreg" in the CLI script for Logistic Regression, or ask me to add RandomForest/XGBoost.

3) Prediction & Result
Option A — CLI

Script: facesecure_predict.py
Usage:

python facesecure_predict.py --input "C:\Users\sagni\Downloads\Face Secure\archive (1)\files\real\sample1.jpg"
# or a video:
python facesecure_predict.py --input "C:\Users\sagni\Downloads\Face Secure\archive (1)\files\silicone\6.mp4"


Output (printed & saved):

Prints JSON to console

Saves facesecure_prediction.json in Face Secure folder

Option B — Jupyter with Preview (recommended)

Use the Jupyter-friendly version (what you just ran). It:

Trains on artifacts

Predicts on your fixed video (example path below)

Displays a tiled frame preview inline

Saves:

facesecure_prediction.json

facesecure_pred_preview.png

facesecure_pred_preview.gif (if imageio is installed and frames are valid)

Example cell (already provided in our last step):

# Executes immediately on:
#   C:\Users\sagni\Downloads\Face Secure\archive (1)\files\silicone\6.mp4
res = predict_video_and_save()
res


You can also call:

res = predict_video_and_save(r"C:\Users\sagni\Downloads\Face Secure\archive (1)\files\monitor\video2.mp4")


Result JSON (example):

{
  "input": "C:\\Users\\sagni\\Downloads\\Face Secure\\archive (1)\\files\\silicone\\6.mp4",
  "prediction": "silicone",
  "class_id": 0,
  "confidence": 0.93,
  "topk": [
    {"label": "silicone", "prob": 0.93},
    {"label": "print", "prob": 0.04},
    {"label": "mask", "prob": 0.02}
  ],
  "saved_media": "C:\\Users\\sagni\\Downloads\\Face Secure\\facesecure_pred_preview.png"
}

⚙️ How It Works (Under the Hood)

LBP Features:

Good for spoof texture cues (paper/monitor/3D mask artifacts)

Cheap & fast; portable across CPU-only machines

Videos:

Sample every Nth frame (VIDEO_FRAME_STEP)

Compute LBP per frame → aggregate mean & std

Classifier:

StandardScaler → SVC(RBF, C=10, gamma='scale', probability=True)

Probability outputs used for confidence & top-k

🧪 Repro Tips

Keep folder names lowercase and consistent; label IDs follow folder order.

If some videos don’t open, re-encode to H.264 MP4 (e.g., with HandBrake or ffmpeg).

To speed up:

Increase VIDEO_FRAME_STEP (fewer frames)

Reduce VIDEO_MAX_FRAMES

To improve accuracy later:

Replace LBP with CNN embeddings (e.g., MobileNetV3)

Add temporal signals (blink/head movement) as extra features

Cross-dataset validation (train on CelebA-Spoof, test on SiW, etc.)

🛠 Troubleshooting

KeyError ((1, 1, 3), '<f4') / TypeError Cannot handle this data type during GIF
Cause: A frame arrives as float32 or tiny size; Pillow can’t encode it.
Fix: The Jupyter prediction script normalizes to uint8 and forces size for GIF frames, and falls back to PNG if GIF fails. You’re covered.

No artifacts found
Run build_facesecure_artifacts.py first and check paths. Artifacts are expected at:

C:\Users\sagni\Downloads\Face Secure\facesecure_index.(pkl|h5|yaml|json)


Video too short for reliable feature extraction.
The script needs at least a few sampled frames. Reduce VIDEO_FRAME_STEP or set a lower VIDEO_MIN_FRAMES_OK.

🔄 Configuration (quick knobs)

Open the scripts and edit:

# Feature sizes (all scripts)
IMG_SIZE = (128, 128)
LBP_P, LBP_R, LBP_METHOD = 8, 1, "uniform"

# Video sampling (builder & prediction)
VIDEO_FRAME_STEP = 8
VIDEO_MAX_FRAMES = 40
VIDEO_MIN_FRAMES_OK = 6

# Classifier (accuracy scripts & prediction)
SVC(C=10.0, kernel="rbf", probability=True)

📦 Outputs Summary

After running all steps, you’ll have:

C:\Users\sagni\Downloads\Face Secure\
├─ facesecure_index.h5
├─ facesecure_index.pkl
├─ facesecure_index.yaml
├─ facesecure_index.json
├─ facesecure_accuracy_curve.png
├─ facesecure_confusion_matrix_heatmap.png
├─ facesecure_cv_scores.csv
├─ facesecure_classification_report.txt
├─ facesecure_prediction.json
├─ facesecure_pred_preview.png
└─ facesecure_pred_preview.gif   (optional)

▶️ Next Steps (optional)

Streamlit demo: webcam/upload → live classification, per-frame flags, and exportable report

Explainability: highlight suspicious regions (texture/reflectance) with Grad-CAM-like maps (if using CNN)

Productionization: FastAPI endpoint, model persistence (joblib/ONNX), simple auth, and logging
Author
SAGNIK PATRA
