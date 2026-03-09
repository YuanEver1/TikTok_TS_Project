# Real-time Content Moderation Dashboard (MVP)

This project trains a lightweight toxicity classifier using the Kaggle Toxic Comment dataset and serves interactive predictions with Streamlit.

## Project Structure

- `train_model.py`: trains TF-IDF + Logistic Regression on a 20,000-row subset.
- `app.py`: Streamlit UI for real-time text moderation predictions.
- `requirements.txt`: Python dependencies.
- `models/toxicity_tfidf_lr.pkl`: trained sklearn pipeline (generated after training).
- `models/model_metadata.json`: training metadata and validation metrics (generated after training).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train Model

```bash
python train_model.py
```

Optional overrides:

```bash
python train_model.py --sample-size 20000 --random-state 42
```

## Run Streamlit App

```bash
streamlit run app.py
```

## MVP Notes

- Target is binary: `is_toxic = 1` if any toxic label is positive.
- `test.csv`, `test_labels.csv`, and `sample_submission.csv` are not used in this MVP.
