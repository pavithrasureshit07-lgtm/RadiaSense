from pathlib import Path
from src.model import train_model

ROOT = Path(__file__).resolve().parent
(ROOT / "models").mkdir(exist_ok=True)
score = train_model(ROOT / "models/radiasense_demo.joblib")
print(f"Toy pattern classifier trained. Holdout accuracy: {score:.3f}")
