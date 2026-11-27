"""UI rendering functions for each section of the Student Performance Prediction System."""

from __future__ import annotations

import html
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.charts import (
    plot_absences_vs_grade,
    plot_confusion_matrix,
    plot_failures_vs_grade,
    plot_pass_fail_pie,
    plot_studytime_vs_grade,
)
from src.model_utils import (
    compute_dataset_summary,
    compute_model_evaluation,
    predict_student_performance,
)

SCHOOL_LABELS = {"GP": "GP - Gabriel Pereira", "MS": "MS - Mousinho da Silveira"}
SEX_LABELS = {"F": "Female (F)", "M": "Male (M)"}
ADDRESS_LABELS = {"U": "Urban (U)", "R": "Rural (R)"}
FAMSIZE_LABELS = {"GT3": "Greater than 3 (GT3)", "LE3": "3 or fewer (LE3)"}
PSTATUS_LABELS = {"T": "Living together (T)", "A": "Apart (A)"}
JOB_LABELS = {
    "at_home": "At home",
    "health": "Health care",
    "other": "Other",
    "services": "Civil services",
    "teacher": "Teacher",
}
REASON_LABELS = {
    "course": "Course preference",
    "home": "Close to home",
    "reputation": "School reputation",
    "other": "Other",
}
GUARDIAN_LABELS = {"mother": "Mother", "father": "Father", "other": "Other"}
YES_NO_LABELS = {"yes": "Yes", "no": "No"}
EDU_LABELS = {
    0: "0 - None",
    1: "1 - Primary (4th grade)",
    2: "2 - 5th to 9th grade",
    3: "3 - Secondary education",
    4: "4 - Higher education",
}
TRAVEL_LABELS = {
    1: "1 - <15 min",
    2: "2 - 15 to 30 min",
    3: "3 - 30 min to 1 hour",
    4: "4 - >1 hour",
}
STUDY_LABELS = {
    1: "1 - <2 hours/week",
    2: "2 - 2 to 5 hours/week",
    3: "3 - 5 to 10 hours/week",
    4: "4 - >10 hours/week",
}
SCALE_5_LABELS = {
    1: "1 - Very Low",
    2: "2 - Low",
    3: "3 - Moderate",
    4: "4 - High",
    5: "5 - Very High",
}
HEALTH_LABELS = {
    1: "1 - Very Bad",
    2: "2 - Bad",
    3: "3 - Fair",
    4: "4 - Good",
    5: "5 - Very Good",
}


def _render_hero_banner(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
            <h1 style="margin:0 0 6px 0; font-size:1.75rem; font-weight:700; color:#234B3A;">
                {html.escape(title)}
            </h1>
            <p style="margin:0; font-size:1rem; color:#455A64;">
                {html.escape(subtitle)}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dashboard(df: pd.DataFrame) -> None:
    """Section 1: Analytics Dashboard computed from student-por.csv."""
    _render_hero_banner(
        "Welcome to the Student Performance Prediction System",
        "Explore Portuguese secondary school performance trends and AI-powered Pass/Fail analytics.",
    )

    summary = compute_dataset_summary(df)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric(
            "Total Dataset Records",
            f"{summary['total_records']:,}",
            f"{summary['input_features']} input features",
        )
    with k2:
        st.metric(
            "Pass Percentage (G3 >= 10)",
            f"{summary['pass_pct']:.2f}%",
            f"{summary['pass_count']} students",
        )
    with k3:
        st.metric(
            "Fail Percentage (G3 < 10)",
            f"{summary['fail_pct']:.2f}%",
            f"{summary['fail_count']} students",
        )
    with k4:
        st.metric(
            "ML Algorithm",
            "Decision Tree",
            f"Avg Final Grade: {summary['avg_g3']:.2f} / 20",
        )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            fig1 = plot_pass_fail_pie(summary["pass_count"], summary["fail_count"])
            st.pyplot(fig1, use_container_width=True)
            plt.close(fig1)
            st.caption(
                f"{summary['pass_count']} students ({summary['pass_pct']:.1f}%) passed with G3 >= 10, "
                f"while {summary['fail_count']} students ({summary['fail_pct']:.1f}%) scored below 10."
            )

    with c2:
        with st.container(border=True):
            fig2 = plot_studytime_vs_grade(df)
            st.pyplot(fig2, use_container_width=True)
            plt.close(fig2)
            study_means = df.groupby("studytime")["G3"].mean()
            best_study = int(study_means.idxmax())
            st.caption(
                f"Highest average final grade occurs at Study Time level {best_study} "
                f"({study_means.loc[best_study]:.2f}/20), compared to {study_means.loc[1]:.2f}/20 for <2 hrs/week."
            )

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        with st.container(border=True):
            fig3 = plot_failures_vs_grade(df)
            st.pyplot(fig3, use_container_width=True)
            plt.close(fig3)
            zero_fail_avg = df.loc[df["failures"] == 0, "G3"].mean()
            with_fail_avg = df.loc[df["failures"] > 0, "G3"].mean()
            st.caption(
                f"Students with 0 prior failures average {zero_fail_avg:.2f}/20, "
                f"whereas students with 1+ prior failures average {with_fail_avg:.2f}/20."
            )

    with c4:
        with st.container(border=True):
            fig4 = plot_absences_vs_grade(df)
            st.pyplot(fig4, use_container_width=True)
            plt.close(fig4)
            corr = df["absences"].corr(df["G3"])
            zero_abs_avg = df.loc[df["absences"] == 0, "G3"].mean()
            high_abs_avg = df.loc[df["absences"] >= 10, "G3"].mean()
            st.caption(
                f"Absences correlate negatively with G3 (r = {corr:.2f}). "
                f"0 absences avg: {zero_abs_avg:.2f}/20 vs 10+ absences avg: {high_abs_avg:.2f}/20."
            )


def render_student_prediction(model: Any, feature_columns: list[str]) -> None:
    """Section 2: Complete 32-feature Student Input Form."""
    _render_hero_banner(
        "Student Performance Prediction",
        "Complete all 32 Academic and Personal attributes below to predict whether a student will Pass or Fail.",
    )

    st.info(
        "The model uses prior term grades (G1 and G2) alongside academic and personal factors. "
        "All 32 input features are passed through the exact training preprocessing pipeline."
    )

    with st.form("student_prediction_form", clear_on_submit=False):
        st.subheader("Academic Information")
        a1, a2, a3 = st.columns(3, gap="medium")
        with a1:
            school = st.selectbox(
                "School",
                options=["GP", "MS"],
                format_func=lambda x: SCHOOL_LABELS[x],
            )
            reason = st.selectbox(
                "Reason for Choosing School",
                options=["course", "home", "reputation", "other"],
                format_func=lambda x: REASON_LABELS[x],
            )
            studytime = st.selectbox(
                "Weekly Study Time",
                options=[1, 2, 3, 4],
                index=1,
                format_func=lambda x: STUDY_LABELS[x],
            )
            traveltime = st.selectbox(
                "Home-to-School Travel Time",
                options=[1, 2, 3, 4],
                format_func=lambda x: TRAVEL_LABELS[x],
            )
            failures = st.selectbox(
                "Previous Class Failures",
                options=[0, 1, 2, 3],
                format_func=lambda x: f"{x} failure{'s' if x != 1 else ''}",
            )

        with a2:
            G1 = st.number_input("First Period Grade (G1: 0-20)", min_value=0, max_value=20, value=12, step=1)
            G2 = st.number_input("Second Period Grade (G2: 0-20)", min_value=0, max_value=20, value=12, step=1)
            absences = st.number_input("Number of Absences (0-93)", min_value=0, max_value=93, value=2, step=1)
            schoolsup = st.selectbox(
                "Extra Educational Support",
                options=["yes", "no"],
                index=1,
                format_func=lambda x: YES_NO_LABELS[x],
            )
            famsup = st.selectbox(
                "Family Educational Support",
                options=["yes", "no"],
                index=0,
                format_func=lambda x: YES_NO_LABELS[x],
            )

        with a3:
            paid = st.selectbox(
                "Extra Paid Classes",
                options=["yes", "no"],
                index=1,
                format_func=lambda x: YES_NO_LABELS[x],
            )
            activities = st.selectbox(
                "Extra-Curricular Activities",
                options=["yes", "no"],
                index=0,
                format_func=lambda x: YES_NO_LABELS[x],
            )
            nursery = st.selectbox(
                "Attended Nursery School",
                options=["yes", "no"],
                index=0,
                format_func=lambda x: YES_NO_LABELS[x],
            )
            higher = st.selectbox(
                "Wants Higher Education",
                options=["yes", "no"],
                index=0,
                format_func=lambda x: YES_NO_LABELS[x],
            )
            internet = st.selectbox(
                "Internet Access at Home",
                options=["yes", "no"],
                index=0,
                format_func=lambda x: YES_NO_LABELS[x],
            )

        st.divider()
        st.subheader("Personal Information")
        p1, p2, p3 = st.columns(3, gap="medium")
        with p1:
            sex = st.selectbox(
                "Gender",
                options=["F", "M"],
                format_func=lambda x: SEX_LABELS[x],
            )
            age = st.number_input("Age (15-22)", min_value=15, max_value=22, value=17, step=1)
            address = st.selectbox(
                "Home Address Type",
                options=["U", "R"],
                format_func=lambda x: ADDRESS_LABELS[x],
            )
            famsize = st.selectbox(
                "Family Size",
                options=["GT3", "LE3"],
                format_func=lambda x: FAMSIZE_LABELS[x],
            )
            Pstatus = st.selectbox(
                "Parents' Cohabitation Status",
                options=["T", "A"],
                format_func=lambda x: PSTATUS_LABELS[x],
            )
            guardian = st.selectbox(
                "Primary Guardian",
                options=["mother", "father", "other"],
                format_func=lambda x: GUARDIAN_LABELS[x],
            )

        with p2:
            Medu = st.selectbox(
                "Mother's Education",
                options=[0, 1, 2, 3, 4],
                index=2,
                format_func=lambda x: EDU_LABELS[x],
            )
            Fedu = st.selectbox(
                "Father's Education",
                options=[0, 1, 2, 3, 4],
                index=2,
                format_func=lambda x: EDU_LABELS[x],
            )
            Mjob = st.selectbox(
                "Mother's Job",
                options=["at_home", "health", "other", "services", "teacher"],
                index=2,
                format_func=lambda x: JOB_LABELS[x],
            )
            Fjob = st.selectbox(
                "Father's Job",
                options=["at_home", "health", "other", "services", "teacher"],
                index=2,
                format_func=lambda x: JOB_LABELS[x],
            )
            romantic = st.selectbox(
                "In a Romantic Relationship",
                options=["yes", "no"],
                index=1,
                format_func=lambda x: YES_NO_LABELS[x],
            )

        with p3:
            famrel = st.selectbox(
                "Family Relationship Quality",
                options=[1, 2, 3, 4, 5],
                index=3,
                format_func=lambda x: SCALE_5_LABELS[x],
            )
            freetime = st.selectbox(
                "Free Time After School",
                options=[1, 2, 3, 4, 5],
                index=2,
                format_func=lambda x: SCALE_5_LABELS[x],
            )
            goout = st.selectbox(
                "Going Out with Friends",
                options=[1, 2, 3, 4, 5],
                index=2,
                format_func=lambda x: SCALE_5_LABELS[x],
            )
            Dalc = st.selectbox(
                "Workday Alcohol Consumption",
                options=[1, 2, 3, 4, 5],
                index=0,
                format_func=lambda x: SCALE_5_LABELS[x],
            )
            Walc = st.selectbox(
                "Weekend Alcohol Consumption",
                options=[1, 2, 3, 4, 5],
                index=0,
                format_func=lambda x: SCALE_5_LABELS[x],
            )
            health = st.selectbox(
                "Current Health Status",
                options=[1, 2, 3, 4, 5],
                index=2,
                format_func=lambda x: HEALTH_LABELS[x],
            )

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        submitted = st.form_submit_button("Predict Result", use_container_width=True, type="primary")

    if submitted:
        raw_input = {
            "school": school,
            "sex": sex,
            "age": age,
            "address": address,
            "famsize": famsize,
            "Pstatus": Pstatus,
            "Medu": Medu,
            "Fedu": Fedu,
            "Mjob": Mjob,
            "Fjob": Fjob,
            "reason": reason,
            "guardian": guardian,
            "traveltime": traveltime,
            "studytime": studytime,
            "failures": failures,
            "schoolsup": schoolsup,
            "famsup": famsup,
            "paid": paid,
            "activities": activities,
            "nursery": nursery,
            "higher": higher,
            "internet": internet,
            "romantic": romantic,
            "famrel": famrel,
            "freetime": freetime,
            "goout": goout,
            "Dalc": Dalc,
            "Walc": Walc,
            "health": health,
            "absences": absences,
            "G1": G1,
            "G2": G2,
        }
        try:
            result = predict_student_performance(raw_input, model, feature_columns)
        except ValueError as err:
            st.error(f"Invalid student input: {err}")
            return

        st.session_state["latest_prediction"] = result
        st.session_state["pending_nav"] = "Prediction Result"
        st.rerun()


def render_prediction_result() -> None:
    """Section 3: Display latest Prediction Result, probabilities, and submitted details."""
    _render_hero_banner(
        "Prediction Result",
        "Real-time Pass/Fail classification generated by the trained Decision Tree Classifier.",
    )

    latest = st.session_state.get("latest_prediction")
    if not latest:
        with st.container(border=True):
            st.subheader("No Prediction Submitted Yet")
            st.write(
                "Submit a student profile on the **Student Prediction** page to view the live "
                "PASS/FAIL outcome, class probabilities, and submitted details."
            )
            if st.button("Go to Student Prediction", type="primary"):
                st.session_state["pending_nav"] = "Student Prediction"
                st.rerun()
        return

    pred = latest["prediction"]
    probs = latest["probabilities"]
    pass_prob = probs.get("Pass", 0.0)
    fail_prob = probs.get("Fail", 0.0)
    confidence = latest["confidence"]
    data = latest["submitted_data"]

    is_pass = pred == "Pass"
    card_class = "result-card-pass" if is_pass else "result-card-fail"
    badge_text = "PASS — Likely to Succeed (G3 >= 10)" if is_pass else "FAIL — At Academic Risk (G3 < 10)"
    accent_color = "#234B3A" if is_pass else "#8B2E1E"

    st.markdown(
        f"""
        <div class="{card_class}">
            <div style="font-size:0.9rem; font-weight:600; text-transform:uppercase; letter-spacing:0.05em; color:{accent_color};">
                Predicted Final Outcome
            </div>
            <div style="font-size:2rem; font-weight:800; color:{accent_color}; margin:4px 0;">
                {html.escape(pred.upper())}
            </div>
            <div style="font-size:1.02rem; color:#263238;">
                {html.escape(badge_text)} &nbsp;|&nbsp; Model Confidence: <strong>{confidence * 100:.2f}%</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    p_col1, p_col2 = st.columns(2, gap="medium")
    with p_col1:
        with st.container(border=True):
            st.subheader("Prediction Probabilities")
            st.write(f"**Pass Probability:** `{pass_prob * 100:.2f}%`")
            st.progress(min(max(pass_prob, 0.0), 1.0))
            st.write(f"**Fail Probability:** `{fail_prob * 100:.2f}%`")
            st.progress(min(max(fail_prob, 0.0), 1.0))

    with p_col2:
        with st.container(border=True):
            st.subheader("Key Academic Snapshot")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("G1 Grade", f"{data['G1']}/20")
            m2.metric("G2 Grade", f"{data['G2']}/20")
            m3.metric("Failures", f"{data['failures']}")
            m4.metric("Absences", f"{data['absences']}")
            st.caption(
                f"School: {SCHOOL_LABELS[data['school']]} | "
                f"Weekly Study: {STUDY_LABELS[data['studytime']]} | "
                f"Higher Ed Goal: {YES_NO_LABELS[data['higher']]}"
            )

    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Model Estimate Disclaimer:</strong> This prediction is a statistical estimate produced
            by a Decision Tree Classifier trained on historical student records (<code>student-por.csv</code>).
            It is intended for early academic support and decision assistance, not as a guaranteed outcome.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    st.subheader("Submitted Student Details")

    academic_rows = [
        ("School", SCHOOL_LABELS[data["school"]]),
        ("Reason for School", REASON_LABELS[data["reason"]]),
        ("First Period Grade (G1)", f"{data['G1']} / 20"),
        ("Second Period Grade (G2)", f"{data['G2']} / 20"),
        ("Previous Failures", str(data["failures"])),
        ("Absences", str(data["absences"])),
        ("Weekly Study Time", STUDY_LABELS[data["studytime"]]),
        ("Travel Time", TRAVEL_LABELS[data["traveltime"]]),
        ("Extra School Support", YES_NO_LABELS[data["schoolsup"]]),
        ("Family Support", YES_NO_LABELS[data["famsup"]]),
        ("Paid Extra Classes", YES_NO_LABELS[data["paid"]]),
        ("Extra-Curricular Activities", YES_NO_LABELS[data["activities"]]),
        ("Nursery School", YES_NO_LABELS[data["nursery"]]),
        ("Wants Higher Education", YES_NO_LABELS[data["higher"]]),
        ("Home Internet Access", YES_NO_LABELS[data["internet"]]),
    ]
    personal_rows = [
        ("Gender", SEX_LABELS[data["sex"]]),
        ("Age", str(data["age"])),
        ("Address Type", ADDRESS_LABELS[data["address"]]),
        ("Family Size", FAMSIZE_LABELS[data["famsize"]]),
        ("Parents' Status", PSTATUS_LABELS[data["Pstatus"]]),
        ("Primary Guardian", GUARDIAN_LABELS[data["guardian"]]),
        ("Mother's Education", EDU_LABELS[data["Medu"]]),
        ("Father's Education", EDU_LABELS[data["Fedu"]]),
        ("Mother's Job", JOB_LABELS[data["Mjob"]]),
        ("Father's Job", JOB_LABELS[data["Fjob"]]),
        ("Romantic Relationship", YES_NO_LABELS[data["romantic"]]),
        ("Family Relationship", SCALE_5_LABELS[data["famrel"]]),
        ("Free Time", SCALE_5_LABELS[data["freetime"]]),
        ("Going Out", SCALE_5_LABELS[data["goout"]]),
        ("Workday Alcohol", SCALE_5_LABELS[data["Dalc"]]),
        ("Weekend Alcohol", SCALE_5_LABELS[data["Walc"]]),
        ("Health Status", HEALTH_LABELS[data["health"]]),
    ]

    d1, d2 = st.columns(2, gap="medium")
    with d1:
        with st.container(border=True):
            st.markdown("**Academic Information (15 Features)**")
            st.dataframe(
                pd.DataFrame(academic_rows, columns=["Attribute", "Submitted Value"]),
                use_container_width=True,
                hide_index=True,
            )
    with d2:
        with st.container(border=True):
            st.markdown("**Personal Information (17 Features)**")
            st.dataframe(
                pd.DataFrame(personal_rows, columns=["Attribute", "Submitted Value"]),
                use_container_width=True,
                hide_index=True,
            )

    if st.button("Predict Another Student", type="primary"):
        st.session_state["pending_nav"] = "Student Prediction"
        st.rerun()


def render_model_performance(df: pd.DataFrame, model: Any, feature_columns: list[str]) -> None:
    """Section 4: Actual Model Evaluation Metrics, Confusion Matrix, and Classification Report."""
    _render_hero_banner(
        "Model Performance & Evaluation",
        "Live evaluation of the pre-trained Decision Tree Classifier on the stratified 20% hold-out test split.",
    )

    eval_data = compute_model_evaluation(df, model, feature_columns)

    st.info(
        f"Evaluated using the exact pre-trained `student_performance_model.pkl` on the stratified 80/20 "
        f"hold-out test set ({eval_data['test_samples']} test students; {eval_data['train_samples']} training samples)."
    )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Accuracy", f"{eval_data['accuracy'] * 100:.2f}%", f"{eval_data['test_samples']} test records")
    with m2:
        st.metric(
            "Precision (Pass)",
            f"{eval_data['precision_pass'] * 100:.2f}%",
            f"Weighted: {eval_data['precision_weighted'] * 100:.2f}%",
        )
    with m3:
        st.metric(
            "Recall (Pass)",
            f"{eval_data['recall_pass'] * 100:.2f}%",
            f"Weighted: {eval_data['recall_weighted'] * 100:.2f}%",
        )
    with m4:
        st.metric(
            "F1-Score (Pass)",
            f"{eval_data['f1_pass'] * 100:.2f}%",
            f"Weighted: {eval_data['f1_weighted'] * 100:.2f}%",
        )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1, 1.2], gap="medium")
    with col_left:
        with st.container(border=True):
            fig_cm = plot_confusion_matrix(eval_data["confusion_matrix"], eval_data["labels"])
            st.pyplot(fig_cm, use_container_width=True)
            plt.close(fig_cm)
            tn, fp, fn, tp = eval_data["confusion_matrix"].ravel()
            st.caption(
                f"True Fail: {tn} | False Pass: {fp} | False Fail: {fn} | True Pass: {tp}"
            )

    with col_right:
        with st.container(border=True):
            st.subheader("Classification Report")
            report = eval_data["classification_report"]
            report_rows = []
            for key in ["Fail", "Pass", "macro avg", "weighted avg"]:
                entry = report[key]
                report_rows.append(
                    {
                        "Class / Average": key,
                        "Precision": f"{entry['precision']:.4f}",
                        "Recall": f"{entry['recall']:.4f}",
                        "F1-Score": f"{entry['f1-score']:.4f}",
                        "Support": int(entry["support"]),
                    }
                )
            st.dataframe(pd.DataFrame(report_rows), use_container_width=True, hide_index=True)

            st.subheader("Top Decision Tree Features")
            top_feats = eval_data["feature_importances"]
            top_feats = top_feats[top_feats["Importance"] > 0].head(8).copy()
            top_feats["Importance (%)"] = (top_feats["Importance"] * 100).map(lambda v: f"{v:.2f}%")
            st.dataframe(
                top_feats[["Feature", "Importance (%)"]],
                use_container_width=True,
                hide_index=True,
            )


def render_about_project(df: pd.DataFrame, model: Any, feature_columns: list[str]) -> None:
    """Section 5: Project Overview, Dataset, Workflow, Algorithm, and Tech Stack."""
    _render_hero_banner(
        "About Project",
        "Architecture, dataset specifications, machine learning workflow, and technology stack.",
    )

    params = model.get_params() if hasattr(model, "get_params") else {}

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            st.subheader("Project Overview")
            st.write(
                "The **Student Performance Prediction System** is an AI-powered education analytics "
                "dashboard built to identify students at risk of failing early enough for targeted "
                "academic intervention. Using historical academic, demographic, and lifestyle attributes, "
                "the application classifies whether a student is likely to **Pass** (`G3 >= 10`) or "
                "**Fail** (`G3 < 10`) and presents transparent probability estimates."
            )

        with st.container(border=True):
            st.subheader("Dataset Information")
            st.markdown(
                f"""
                - **Dataset:** Portuguese Student Performance Dataset (`student-por.csv`)
                - **Records & Columns:** {len(df)} student records, {df.shape[1]} total columns (32 input features + `G3` target)
                - **Target Definition:** Binary outcome derived from final grade `G3` (0–20 scale)
                  - **Pass:** `G3 >= 10` ({int((df['G3'] >= 10).sum())} students)
                  - **Fail:** `G3 < 10` ({int((df['G3'] < 10).sum())} students)
                - **Feature Groups:** 15 academic attributes (including `G1`, `G2`, `studytime`, `failures`, `absences`) and 17 personal/family attributes.
                """
            )

    with c2:
        with st.container(border=True):
            st.subheader("Machine Learning Workflow")
            st.markdown(
                """
                1. **Data Preparation:** Load `student-por.csv` and convert `G3` into binary `Pass` / `Fail` classes.
                2. **Feature Encoding:** One-hot encode categorical variables (`pd.get_dummies(..., drop_first=False)`), expanding 32 raw features into **58 aligned model features**.
                3. **Train / Test Split:** Stratified 80/20 split (`519` training samples, `130` test samples, `random_state=42`).
                4. **Model Inference:** Load pre-trained `student_performance_model.pkl` and align user submissions to `feature_columns.pkl` in exact order.
                5. **Evaluation & Reporting:** Compute accuracy, precision, recall, F1-score, and confusion matrix directly on the hold-out test split.
                """
            )

        with st.container(border=True):
            st.subheader("Algorithm Information")
            st.markdown(
                f"""
                - **Algorithm:** `DecisionTreeClassifier` (Scikit-learn)
                - **Criterion:** `{params.get('criterion', 'gini')}`
                - **Max Depth:** `{params.get('max_depth', 'None')}`
                - **Class Weight:** `{params.get('class_weight', 'None')}`
                - **Random State:** `{params.get('random_state', 'None')}`
                - **Encoded Feature Count:** `{len(feature_columns)}`
                """
            )

    with st.container(border=True):
        st.subheader("Technologies Used")
        t1, t2, t3, t4 = st.columns(4)
        t1.markdown("**Core Language**\n- Python 3")
        t2.markdown("**Web Framework**\n- Streamlit")
        t3.markdown("**Data & ML**\n- Pandas, NumPy, Scikit-learn")
        t4.markdown("**Visualization**\n- Matplotlib, Seaborn")
