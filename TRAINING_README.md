Deepfake Detection — Training Guide
=================================

This README explains how to run training for both PyTorch (FaceForensics code) and
TensorFlow (ResNet50 + LSTM) pipelines included in this repository.

Important notes
---------------
- Full training requires a GPU (NVIDIA recommended) with >=6GB VRAM.
- PyTorch FaceForensics scripts are designed to work with older torch versions
  (see classification/requirements.txt in the FaceForensics download). You may
  prefer to create a new conda environment for that.
- TensorFlow pipeline uses `tensorflow` and `keras` and is compatible with TF 2.x.

Files added
-----------
- `integrations/faceforensics_adapter.py` — helper to add the FaceForensics folder to `sys.path`.
- `scripts/train_pytorch_faceforensics.py` — PyTorch-based fine-tuning wrapper (expects `data_dir` with `real/` and `fake/`).
- `scripts/train_resnet_lstm.py` — TensorFlow pipeline: ResNet50 backbone + LSTM head. Expects frames per-video folders.
- `scripts/train_adapter_smoke.py` — smoke-test (already executed) that builds a TF backbone + LSTM and runs one synthetic step.

PyTorch training (recommended to directly use FaceForensics models)
-----------------------------------------------------------------
1. Create a virtual environment (recommended: conda)

PowerShell (conda):
```powershell
conda create -n ff_py torch torchvision cudatoolkit=11.3 python=3.8 -y
conda activate ff_py
pip install pretrainedmodels tqdm dlib opencv-python
```

2. Prepare data
- Arrange a folder with `real/` and `fake/` subfolders containing images.
- Example structure:
  C:\datasets\face_local\real\*.jpg
  C:\datasets\face_local\fake\*.jpg

3. Run training (example):
```powershell
cd C:\Users\User\Desktop\DeepFakeDetection\deepfake-detection-main
.\.venv\Scripts\python.exe scripts\train_pytorch_faceforensics.py --data-dir C:\datasets\face_local --epochs 10 --batch-size 16 --cuda --model resnet18
```

Notes:
- To use the FaceForensics Xception model, pass `--model xception` and ensure
  the FaceForensics repo is present at the default path `C:\Users\User\Downloads\FaceForensics-master`.
- The script is a wrapper and uses PyTorch's `TransferModel` when available.

TensorFlow training (ResNet50 + LSTM)
------------------------------------
1. Install dependencies in your TF venv
```powershell
.\.venv\Scripts\pip.exe install tensorflow pillow numpy opencv-python
```

2. Prepare frame folders
- Create a parent folder where each video has its own folder of frames:
  data_dir/video_001/*.jpg
  data_dir/video_002/*.jpg

- Add `labels.csv` with columns: `video_id,label`

3. Run a small validation/short-run:
```powershell
cd C:\Users\User\Desktop\DeepFakeDetection\deepfake-detection-main
.\.venv\Scripts\python.exe scripts\train_resnet_lstm.py --data-dir C:\path\to\frames --labels-csv C:\path\to\labels.csv --seq-len 16 --batch-size 4 --epochs 1
```

4. For full training, build a TF `tf.data.Dataset` pipeline with caching and prefetching and use model.fit with callbacks (ModelCheckpoint, EarlyStopping).

Recommendations to improve accuracy
-----------------------------------
- Use the FaceForensics pre-trained Xception weights (provided by the FaceForensics authors); fine-tune on your dataset.
- Data augmentation: random crops, color jitter, Gaussian blur, compression artifacts.
- Use a larger sequence length (25-30 frames) for better temporal modeling.
- Use mixed precision training (TF: `tf.keras.mixed_precision`, PyTorch: `torch.cuda.amp`) to increase batch size on limited GPUs.
- Hyperparameters: start with lr=1e-4 (Adam), batch=32 (if GPU allows), epochs 30-50, early stopping patience=5.

Next steps I can take for you now
---------------------------------
1. Copy selective files from FaceForensics `classification/` into `deepfake-detection-main/faceforensics/` and prepare a runnable PyTorch training script customized to your dataset (I will not run heavy training without confirmation).
2. Implement the TF `tf.data.Dataset` pipeline for frames and run a small training job on subset (I can run a small test here).
3. Prepare an automated training pipeline (scripts + SLURM/batch configs) and Dockerfile.

Tell me which immediate action you want me to run next (I can start with 1 or 2).