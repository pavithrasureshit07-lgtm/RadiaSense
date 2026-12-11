# RadiaSense — Synthetic Imaging Pattern Demo

A minimal classification project inspired by explainable diagnostic-imaging workflows. To keep it safe and lightweight, it uses generated grayscale patterns rather than real X-ray/MRI scans.

## Structure
- `src/`: synthetic data generation, feature extraction, training, prediction
- `data/`: data note; patterns are generated in memory
- `models/`: saved classifier after training
- `train.py`: trains a Random Forest classifier
- `app.py`: Streamlit demo interface

## Run
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train.py
streamlit run app.py
```

**Important:** This is not a medical device, does not interpret medical images, and must not be used for diagnosis or treatment.
