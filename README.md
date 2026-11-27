# 🎓 Student Performance Prediction System

An AI-powered education analytics web application built with **Python** and **Streamlit** to predict whether a secondary school student is likely to **Pass** (`G3 >= 10`) or **Fail** (`G3 < 10`) using a pre-trained **Decision Tree Classifier**.

---

## Key Features

1. **Dashboard**
   - Total dataset records, Pass percentage, Fail percentage, and ML algorithm overview computed directly from `student-por.csv`.
   - Interactive visual analytics: Pass vs Fail distribution chart, Study Time vs Average Final Grade, Previous Failures vs Average Final Grade, and Absences vs Final Grade trend analysis.
2. **Student Prediction**
   - Complete 32-feature input form cleanly organized into **Academic Information** (15 features including `G1` and `G2`) and **Personal Information** (17 features).
   - Safe input validation, one-hot encoding (`pd.get_dummies`), and exact alignment with `feature_columns.pkl` (58 encoded columns).
3. **Prediction Result**
   - Clear **PASS** / **FAIL** outcome cards with class probabilities, key academic snapshot, submitted student details, and a clear disclaimer that predictions are model estimates rather than guaranteed outcomes.
4. **Model Performance**
   - Real evaluation metrics computed directly from `student_performance_model.pkl` on the stratified 80/20 hold-out test split (130 test records): Accuracy, Precision, Recall, F1-score, Confusion Matrix heatmap, Classification Report, and Decision Tree feature importances.
5. **About Project**
   - Project overview, dataset details, machine learning pipeline, Decision Tree configuration, and technology stack.

---

## Project Structure

```text
Student_Performance_Prediction/
├── .streamlit/
│   └── config.toml                 # White & light-green Streamlit theme
├── src/
│   ├── __init__.py
│   ├── charts.py                   # Matplotlib & Seaborn analytics charts
│   ├── model_utils.py              # Asset loading, preprocessing, inference & metrics
│   └── sections.py                 # 5-section Streamlit UI pages
├── app.py                          # Main Streamlit application entry point
├── feature_columns.pkl             # Saved 58 encoded feature column names
├── student_performance_model.pkl   # Pre-trained DecisionTreeClassifier
├── student-por.csv                 # Portuguese Student Performance dataset (649 rows, 33 cols)
├── requirements.txt                # Python dependencies
├── .gitignore
└── README.md
```

---

## Local Setup & Running

1. **Clone the repository**
   ```bash
   git clone <your-github-repo-url>
   cd Student_Performance_Prediction
   ```

2. **Create and activate a virtual environment (recommended)**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Streamlit app**
   ```bash
   streamlit run app.py
   ```

---

## Deploying to Streamlit Community Cloud

1. Push this repository (including `app.py`, `src/`, `student_performance_model.pkl`, `feature_columns.pkl`, `student-por.csv`, `.streamlit/config.toml`, and `requirements.txt`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app**, select your repository and branch, and set **Main file path** to `app.py`.
4. Click **Deploy**.
