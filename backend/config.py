import os
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "temp_uploads")
LOG_DIR = os.path.join(BASE_DIR, "logs")
LOG_FILE = os.path.join(LOG_DIR, "system_logs.csv")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Pre-trained Hugging Face deepfake checkpoints
IMAGE_MODEL_ID = "prithivMLmods/Deep-Fake-Detector-v2-Model"
AUDIO_MODEL_ID = "Bgeorge/deepfake-audio-detector-wav2vec2"

# Video sampling parameters for responsive real-time inference
VIDEO_MAX_FRAMES = 8
AUDIO_SAMPLE_RATE = 16000
MAX_CONTENT_LENGTH_MB = 50