import os

# Base directory of this stage
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# -----------------------------
# Dataset split JSONL paths
# -----------------------------
# Default: Twitter-GMNER gold_data JSONL files bundled in this repo.
# If you want FMNERG, switch to:
# - input_data/gold_data/fmnerg/third_output_fmnerg_train.jsonl
# - input_data/gold_data/fmnerg/third_output_fmnerg_dev.jsonl
# - input_data/gold_data/fmnerg/third_output_fmnerg_test.jsonl
train_json = os.path.join(BASE_DIR, "input_data", "gold_data", "gmner", "output_train.jsonl")
dev_json = os.path.join(BASE_DIR, "input_data", "gold_data", "gmner", "output_dev.jsonl")
test_json = os.path.join(BASE_DIR, "input_data", "gold_data", "gmner", "output_test.jsonl")

# -----------------------------
# Image / region feature paths
# -----------------------------
# IMPORTANT:
# - img_dir should contain raw image files referenced by JSONL, e.g., "xxxx.jpg"
# - npz_dir should contain VinVL features, e.g., "xxxx.jpg.npz"
#
# Update these two paths to your local dataset locations before training.
img_dir = "/workspace/image_data/IJCAI2019_data/twitter2015_images"
npz_dir = "/workspace/image_data/root/data2/twitter_images/twitter2015_vinvl_extract36"

# Optional: paths for inference script (main_inference.py)
model_path = os.path.join(BASE_DIR, "best_model_2.pt")
save_path = os.path.join(BASE_DIR, "inference_results.jsonl")

