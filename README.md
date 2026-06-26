# 🏦 Bank Server Monitor — ML Predictor

## Quick Start

```bash
cd bank_monitor/
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501 in your browser.

## Files
| File | Description |
|------|-------------|
| `app.py` | Streamlit UI (3 tabs: prediction, batch, analysis) |
| `best_model.pkl` | Trained AdaBoost model (ROC-AUC: 0.9944) |
| `scaler.pkl` | StandardScaler for feature preprocessing |
| `model_meta.json` | Model metadata, all results, feature importances |
| `requirements.txt` | Python dependencies |

## Model Results
| Model | Accuracy | F1 | ROC-AUC |
|-------|----------|-----|---------|
| AdaBoost ✅ | 0.979 | 0.8478 | **0.9944** |
| Gradient Boosting | 0.979 | 0.8456 | 0.9919 |
| Random Forest | 0.975 | 0.8148 | 0.9917 |
| Decision Tree | 0.956 | 0.7471 | 0.9514 |
| Logistic Regression | 0.899 | 0.5653 | 0.9771 |

## Features
- CPU_Usage, Memory_Usage, Disk_Usage, Network_Latency
- Active_Connections, Error_Rate, Requests_per_sec
- Response_Time, Temperature
- **Target:** Server_Status (0=Healthy, 1=Critical)
