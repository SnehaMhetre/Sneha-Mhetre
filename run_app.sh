#!/bin/bash
echo "Installing dependencies..."
pip install streamlit pandas numpy scikit-learn matplotlib seaborn joblib

echo ""
echo "Starting Bank Server Monitor Streamlit App..."
echo "Open: http://localhost:8501"
streamlit run app.py
