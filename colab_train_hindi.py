"""
============================================================
  COLAB NOTEBOOK: Train Hindi Transformer LM
============================================================

HOW TO USE ON GOOGLE COLAB:
  1. Upload your project folder to Google Drive
  2. Open a new Colab notebook (Runtime → Change runtime type → GPU)
  3. Copy each section below into separate Colab cells
  4. Run them in order

Each section is marked with:
  # ===== CELL 1: ... =====
Copy everything between CELL markers into one Colab cell.
"""

# ===== CELL 1: Mount Google Drive and Install Dependencies =====
# (Copy this into the first Colab cell)

"""
# Mount Google Drive — this gives you access to your project files
from google.colab import drive
drive.mount('/content/drive')

# Install required packages
!pip install sentencepiece torch

# Set the project path — change this to match YOUR Drive path
import os
PROJECT_DIR = '/content/drive/MyDrive/SLM_project'
os.chdir(PROJECT_DIR)

# Verify files are there
!ls hindi/data/
!ls hindi/tokenizer/
!ls hindi/model/
"""


# ===== CELL 2: Check GPU and Print Config =====

"""
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

import sys
sys.path.insert(0, PROJECT_DIR)
from hindi.configs.model_config import ModelConfig
config = ModelConfig()
print(f"\\nModel config: {config}")
"""


# ===== CELL 3: Prepare Data (skip if already done) =====
# Only run this once — it downloads datasets and creates train/val/test.txt

"""
# If you've already prepared data, SKIP this cell.
# Check if data exists:
import os
data_dir = os.path.join(PROJECT_DIR, 'hindi', 'data')
if os.path.exists(os.path.join(data_dir, 'train.txt')):
    print("Data already prepared! Skipping.")
    print(f"  train.txt size: {os.path.getsize(os.path.join(data_dir, 'train.txt'))/1e9:.2f} GB")
else:
    print("Preparing data...")
    !pip install datasets
    %run hindi/data/prepare_data.py
"""


# ===== CELL 4: Train Tokenizer (skip if already done) =====

"""
import os
tok_dir = os.path.join(PROJECT_DIR, 'hindi', 'tokenizer')
if os.path.exists(os.path.join(tok_dir, 'hindi_sp.model')):
    print("Tokenizer already trained! Skipping.")
else:
    print("Training tokenizer...")
    %run hindi/tokenizer/train_tokenizer.py
"""


# ===== CELL 5: Run Training =====
# This is the main training cell. If Colab disconnects, just re-run this
# cell — it will auto-resume from the last checkpoint.

"""
import sys
import os
sys.path.insert(0, PROJECT_DIR)

from hindi.train.train import train

# Paths
data_dir = os.path.join(PROJECT_DIR, 'hindi', 'data')
tokenizer_path = os.path.join(PROJECT_DIR, 'hindi', 'tokenizer', 'hindi_sp.model')
checkpoint_dir = os.path.join(PROJECT_DIR, 'hindi', 'train', 'checkpoints')
log_dir = os.path.join(PROJECT_DIR, 'hindi', 'train', 'logs')

# Start training!
# For a QUICK TEST first: set max_tokens=100000
# For REAL training: set max_tokens=None
train(
    data_dir=data_dir,
    tokenizer_path=tokenizer_path,
    checkpoint_dir=checkpoint_dir,
    log_dir=log_dir,
    device='cuda',
    max_tokens=None,  # Change to 100000 for quick test
)
"""


# ===== CELL 6: Plot Training Loss Curve =====

"""
import json
import matplotlib.pyplot as plt

log_path = os.path.join(PROJECT_DIR, 'hindi', 'train', 'logs', 'training_log.json')
with open(log_path) as f:
    logs = json.load(f)

# Separate train and val logs
train_logs = [l for l in logs if 'train_loss' in l]
val_logs = [l for l in logs if 'val_loss' in l]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Training loss
ax1.plot([l['step'] for l in train_logs], [l['train_loss'] for l in train_logs])
ax1.set_xlabel('Step')
ax1.set_ylabel('Training Loss')
ax1.set_title('Hindi Model — Training Loss')
ax1.grid(True)

# Validation loss
if val_logs:
    ax2.plot([l['step'] for l in val_logs], [l['val_loss'] for l in val_logs], 'r-o')
    ax2.set_xlabel('Step')
    ax2.set_ylabel('Validation Loss')
    ax2.set_title('Hindi Model — Validation Loss')
    ax2.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(PROJECT_DIR, 'report', 'hindi_loss_curve.png'), dpi=150)
plt.show()
print("Loss curve saved to report/hindi_loss_curve.png")
"""


# ===== CELL 7: Generate Sample Text =====

"""
import torch
import sentencepiece as spm
import sys, os
sys.path.insert(0, PROJECT_DIR)

from hindi.configs.model_config import ModelConfig
from hindi.model.transformer import build_model_from_config

# Load model from best checkpoint
config = ModelConfig()
model = build_model_from_config(config)
best_ckpt = os.path.join(PROJECT_DIR, 'hindi', 'train', 'checkpoints', 'best', 'latest.pt')
ckpt = torch.load(best_ckpt, map_location='cuda', weights_only=False)
model.load_state_dict(ckpt['model_state_dict'])
model = model.to('cuda')
model.eval()

# Load tokenizer
sp = spm.SentencePieceProcessor()
sp.load(os.path.join(PROJECT_DIR, 'hindi', 'tokenizer', 'hindi_sp.model'))

# Generate from different prompts
prompts = [
    "भारत एक",
    "आज का मौसम",
    "प्रधानमंत्री ने",
]

for prompt in prompts:
    input_ids = sp.encode(prompt)
    input_tensor = torch.tensor([input_ids], device='cuda')

    for temp in [0.0, 0.5, 1.0]:
        output = model.generate(input_tensor, max_new_tokens=50, temperature=temp)
        text = sp.decode(output[0].tolist())
        print(f"\\nPrompt: {prompt}")
        print(f"Temp={temp}: {text}")
    print("-" * 60)
"""
