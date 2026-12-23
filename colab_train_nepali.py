"""
============================================================
  COLAB NOTEBOOK: Train Nepali Transformer LM
============================================================

Same structure as colab_train_hindi.py — see that file for detailed
comments on each step. This one trains the NEPALI model independently.

HOW TO USE: Same as Hindi — copy each CELL section into a Colab cell.
Run AFTER the Hindi model, or in a SEPARATE Colab session.
"""

# ===== CELL 1: Mount Drive and Install =====

"""
from google.colab import drive
drive.mount('/content/drive')

!pip install sentencepiece torch

import os
PROJECT_DIR = '/content/drive/MyDrive/SLM_project'
os.chdir(PROJECT_DIR)

!ls nepali/data/
!ls nepali/tokenizer/
"""


# ===== CELL 2: Check GPU =====

"""
import torch
print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name()}")

import sys
sys.path.insert(0, PROJECT_DIR)
from nepali.configs.model_config import ModelConfig
print(ModelConfig())
"""


# ===== CELL 3: Prepare Data (skip if done) =====

"""
import os
data_dir = os.path.join(PROJECT_DIR, 'nepali', 'data')
if os.path.exists(os.path.join(data_dir, 'train.txt')):
    print("Data already prepared!")
else:
    !pip install datasets
    %run nepali/data/prepare_data.py
"""


# ===== CELL 4: Train Tokenizer (skip if done) =====

"""
import os
tok_dir = os.path.join(PROJECT_DIR, 'nepali', 'tokenizer')
if os.path.exists(os.path.join(tok_dir, 'nepali_sp.model')):
    print("Tokenizer already trained!")
else:
    %run nepali/tokenizer/train_tokenizer.py
"""


# ===== CELL 5: Run Training =====

"""
import sys, os
sys.path.insert(0, PROJECT_DIR)

from nepali.train.train import train

data_dir = os.path.join(PROJECT_DIR, 'nepali', 'data')
tokenizer_path = os.path.join(PROJECT_DIR, 'nepali', 'tokenizer', 'nepali_sp.model')
checkpoint_dir = os.path.join(PROJECT_DIR, 'nepali', 'train', 'checkpoints')
log_dir = os.path.join(PROJECT_DIR, 'nepali', 'train', 'logs')

train(
    data_dir=data_dir,
    tokenizer_path=tokenizer_path,
    checkpoint_dir=checkpoint_dir,
    log_dir=log_dir,
    device='cuda',
    max_tokens=None,  # 100000 for quick test
)
"""


# ===== CELL 6: Plot Loss Curve =====

"""
import json
import matplotlib.pyplot as plt

log_path = os.path.join(PROJECT_DIR, 'nepali', 'train', 'logs', 'training_log.json')
with open(log_path) as f:
    logs = json.load(f)

train_logs = [l for l in logs if 'train_loss' in l]
val_logs = [l for l in logs if 'val_loss' in l]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.plot([l['step'] for l in train_logs], [l['train_loss'] for l in train_logs])
ax1.set_xlabel('Step')
ax1.set_ylabel('Training Loss')
ax1.set_title('Nepali Model — Training Loss')
ax1.grid(True)

if val_logs:
    ax2.plot([l['step'] for l in val_logs], [l['val_loss'] for l in val_logs], 'r-o')
    ax2.set_xlabel('Step')
    ax2.set_ylabel('Validation Loss')
    ax2.set_title('Nepali Model — Validation Loss')
    ax2.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(PROJECT_DIR, 'report', 'nepali_loss_curve.png'), dpi=150)
plt.show()
"""


# ===== CELL 7: Generate Sample Text =====

"""
import torch
import sentencepiece as spm
import sys, os
sys.path.insert(0, PROJECT_DIR)

from nepali.configs.model_config import ModelConfig
from nepali.model.transformer import build_model_from_config

config = ModelConfig()
model = build_model_from_config(config)
best_ckpt = os.path.join(PROJECT_DIR, 'nepali', 'train', 'checkpoints', 'best', 'latest.pt')
ckpt = torch.load(best_ckpt, map_location='cuda', weights_only=False)
model.load_state_dict(ckpt['model_state_dict'])
model = model.to('cuda')
model.eval()

sp = spm.SentencePieceProcessor()
sp.load(os.path.join(PROJECT_DIR, 'nepali', 'tokenizer', 'nepali_sp.model'))

prompts = [
    "नेपाल एक",
    "आज मौसम",
    "काठमाडौंमा",
]

for prompt in prompts:
    input_ids = sp.encode(prompt)
    input_tensor = torch.tensor([input_ids], device='cuda')
    for temp in [0.0, 0.5, 1.0]:
        output = model.generate(input_tensor, max_new_tokens=50, temperature=temp)
        text = sp.decode(output[0].tolist())
        print(f"Prompt: {prompt} | Temp={temp}: {text}")
    print("-" * 60)
"""
