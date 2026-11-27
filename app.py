"""Main entry point for the Student Performance Prediction System."""

from __future__ import annotations

import streamlit as st

from src.model_utils import load_dataset, load_model_and_features
from src.sections import (
    render_about_project,
    render_dashboard,
    render_model_performance,
    render_prediction_result,
    render_student_prediction,
)

st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    "Dashboard",
    "Student Prediction",
    "Prediction Result",
    "Model Performance",
    "About Project",
]


def inject_custom_css() -> None:
    """Apply clean white & light-green theme and light input styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F5F8F5;
            color: #263238;
        }

        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2rem;
            max-width: 1240px;
        }

        h1, h2, h3, h4 {
            color: #234B3A !important;
        }

        .stApp p, .stApp li, .stApp label, .stApp .stCaption,
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stWidgetLabel"] p {
            color: #263238 !important;
            font-size: 0.96rem;
        }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background-color: #E8F1E9;
            border-right: 1px solid #D3E4D6;
        }

        [data-testid="stSidebar"] * {
            color: #234B3A;
        }

        /* Cards & metrics */
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            padding: 16px 18px;
            border-radius: 12px;
            border: 1px solid #DCE9DE;
            box-shadow: 0 2px 6px rgba(35, 75, 58, 0.04);
        }

        div[data-testid="stMetricValue"] {
            color: #234B3A !important;
            font-weight: 700 !important;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border-radius: 12px !important;
            border: 1px solid #DCE9DE !important;
        }

        .hero-banner {
            background-color: #FFFFFF;
            border: 1px solid #DCE9DE;
            border-left: 6px solid #39845B;
            border-radius: 12px;
            padding: 18px 22px;
            margin-bottom: 16px;
            box-shadow: 0 2px 8px rgba(35, 75, 58, 0.05);
        }

        .result-card-pass {
            background-color: #EAF6EE;
            border: 2px solid #39845B;
            border-radius: 14px;
            padding: 22px 26px;
        }

        .result-card-fail {
            background-color: #FDF0ED;
            border: 2px solid #D96B52;
            border-radius: 14px;
            padding: 22px 26px;
        }

        .disclaimer-box {
            background-color: #FFFFFF;
            border: 1px solid #DCE9DE;
            border-left: 4px solid #39845B;
            border-radius: 10px;
            padding: 12px 16px;
            margin-top: 12px;
            font-size: 0.92rem;
            color: #263238;
        }

        /* Form & inputs: ensure crisp light backgrounds everywhere */
        [data-testid="stForm"] {
            background-color: #FFFFFF;
            border: 1px solid #DCE9DE;
            border-radius: 14px;
            padding: 20px 22px;
        }

        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        div[data-baseweb="base-input"] {
            background-color: #FFFFFF !important;
            color: #263238 !important;
            border-color: #C7DDD0 !important;
            border-radius: 8px !important;
        }

        input, textarea {
            background-color: #FFFFFF !important;
            color: #263238 !important;
            -webkit-text-fill-color: #263238 !important;
        }

        [data-baseweb="select"] span,
        [data-baseweb="select"] div,
        ul[role="listbox"],
        ul[role="listbox"] li {
            background-color: #FFFFFF !important;
            color: #263238 !important;
        }

        ul[role="listbox"] li:hover {
            background-color: #E8F1E9 !important;
        }

        [data-testid="stNumberInput"] button {
            background-color: #F5F8F5 !important;
            color: #234B3A !important;
            border-color: #C7DDD0 !important;
        }

        /* Buttons */
        .stButton > button,
        [data-testid="stFormSubmitButton"] > button {
            background-color: #39845B !important;
            color: #FFFFFF !important;
            border-radius: 8px !important;
            border: none !important;
            font-weight: 600 !important;
            padding: 10px 20px !important;
        }

        .stButton > button:hover,
        [data-testid="stFormSubmitButton"] > button:hover {
            background-color: #234B3A !important;
            color: #FFFFFF !important;
        }

        .stButton > button p,
        [data-testid="stFormSubmitButton"] > button p {
            color: #FFFFFF !important;
        }

        /* Progress bar accent */
        div[data-testid="stProgress"] > div > div > div > div {
            background-color: #39845B !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_model_assets():
    """Cache loaded model and feature columns across reruns."""
    return load_model_and_features()


@st.cache_data
def get_dataset():
    """Cache dataset loading across reruns."""
    return load_dataset()


def main() -> None:
    inject_custom_css()

    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Dashboard"
    if "pending_nav" in st.session_state:
        st.session_state["nav_page"] = st.session_state.pop("pending_nav")

    try:
        model, feature_columns = get_model_assets()
        df = get_dataset()
    except FileNotFoundError as exc:
        st.error(f"Required project asset missing: {exc}")
        st.stop()
    except Exception as exc:
        st.error(f"Failed to initialize application assets: {exc}")
        st.stop()

    with st.sidebar:
        st.title("🎓 Student Analytics")
        st.caption("Student Performance Prediction System")
        st.divider()

        selected_page = st.radio(
            "Navigation",
            options=PAGES,
            key="nav_page",
        )

        st.divider()
        st.subheader("Model Summary")
        st.markdown(
            f"""
            - **Algorithm:** Decision Tree
            - **Dataset:** `student-por.csv` ({len(df)} rows)
            - **Raw Inputs:** 32 features
            - **Encoded Features:** {len(feature_columns)}
            - **Classes:** Pass (`G3 >= 10`) / Fail (`G3 < 10`)
            """
        )

        st.divider()
        if st.session_state.get("latest_prediction"):
            latest_pred = st.session_state["latest_prediction"]
            st.success(
                f"Latest Prediction: **{latest_pred['prediction']}** "
                f"({latest_pred['confidence'] * 100:.1f}%)"
            )
        else:
            st.caption("No prediction submitted yet in this session.")

    if selected_page == "Dashboard":
        render_dashboard(df)
    elif selected_page == "Student Prediction":
        render_student_prediction(model, feature_columns)
    elif selected_page == "Prediction Result":
        render_prediction_result()
    elif selected_page == "Model Performance":
        render_model_performance(df, model, feature_columns)
    elif selected_page == "About Project":
        render_about_project(df, model, feature_columns)


if __name__ == "__main__":
    main()
