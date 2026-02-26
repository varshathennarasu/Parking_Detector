import pickle
from pathlib import Path

MODEL_PATH = Path("model.p")
OUT_PATH = Path("model_py312.p")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(OUT_PATH, "wb") as f:
    pickle.dump(model, f)

print("Saved:", OUT_PATH)
