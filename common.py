import random
import numpy as np
import torch
from pathlib import Path
from config import SEED, OUTPUT_DIR

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def make_output_dir():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

def save_csv(df, filename):
    make_output_dir()
    path = Path(OUTPUT_DIR) / filename
    df.to_csv(path, index=False)
    print(f"Saved: {path.resolve()}")
    return path
