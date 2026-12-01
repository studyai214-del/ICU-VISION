# Respiratory Care Triage

A simple Streamlit web app that classifies a patient as **Normal / Warning / Emergency**
from 5 vital signs (SpO2, respiratory rate, heart rate, systolic BP, temperature).

## Files
- `app.py` – the website (login, new patient form, shared log)
- `recommendations.py` – the advice shown for each result
- `knn_model.pkl` / `scaler.pkl` – the trained KNN model and its scaler
- `app.db` – the database (users and records)
- `requirements.txt` – the libraries
- `.streamlit/config.toml` – the colors of the website

## Run on your computer
    pip install -r requirements.txt
    streamlit run app.py

Educational project with synthetic data. Not for real clinical use.
