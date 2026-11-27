"""Matplotlib and Seaborn visualizations styled for the green & white analytics theme."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PRIMARY_GREEN = "#39845B"
DARK_GREEN = "#234B3A"
LIGHT_GREEN = "#A7D3B8"
SOFT_BG = "#FFFFFF"
GRID_COLOR = "#E2ECE4"
TEXT_COLOR = "#263238"
FAIL_CORAL = "#D96B52"

sns.set_theme(style="whitegrid")


def _apply_clean_axes_style(ax: plt.Axes) -> None:
    """Apply consistent typography, gridlines, and spine cleanup."""
    ax.set_facecolor(SOFT_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#C9DCD0")
    ax.spines["bottom"].set_color("#C9DCD0")
    ax.tick_params(colors=TEXT_COLOR, labelsize=9.5)
    ax.xaxis.label.set_color(DARK_GREEN)
    ax.yaxis.label.set_color(DARK_GREEN)
    ax.title.set_color(DARK_GREEN)
    ax.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)


def plot_pass_fail_pie(pass_count: int, fail_count: int) -> plt.Figure:
    """Render a compact Pass vs Fail donut/pie distribution chart."""
    fig, ax = plt.subplots(figsize=(5.0, 3.6), dpi=140)
    fig.patch.set_facecolor(SOFT_BG)

    values = [pass_count, fail_count]
    labels = [f"Pass ({pass_count})", f"Fail ({fail_count})"]
    colors = [PRIMARY_GREEN, FAIL_CORAL]

    wedges, texts, autotexts = ax.pie(
        values,
        labels=labels,
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
        pctdistance=0.72,
        wedgeprops={"edgecolor": "#FFFFFF", "linewidth": 2.2, "width": 0.48},
        textprops={"color": TEXT_COLOR, "fontsize": 10},
    )
    for autotext in autotexts:
        autotext.set_color("#FFFFFF")
        autotext.set_fontweight("bold")
        autotext.set_fontsize(10)

    ax.text(
        0,
        0,
        f"{pass_count + fail_count}\nStudents",
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color=DARK_GREEN,
    )
    ax.set_title("Pass vs Fail Distribution", fontsize=11.5, fontweight="bold", pad=10, color=DARK_GREEN)
    ax.axis("equal")
    fig.tight_layout()
    return fig


def plot_studytime_vs_grade(df: pd.DataFrame) -> plt.Figure:
    """Render Study Time vs Average Final Grade (G3) bar chart."""
    study_labels = {
        1: "1 (<2 hrs)",
        2: "2 (2-5 hrs)",
        3: "3 (5-10 hrs)",
        4: "4 (>10 hrs)",
    }
    grouped = df.groupby("studytime")["G3"].mean().reindex([1, 2, 3, 4])

    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=140)
    fig.patch.set_facecolor(SOFT_BG)
    _apply_clean_axes_style(ax)

    x_labels = [study_labels[idx] for idx in grouped.index]
    bar_colors = ["#79B794", "#58A079", PRIMARY_GREEN, DARK_GREEN]
    bars = ax.bar(x_labels, grouped.values, color=bar_colors, width=0.55, edgecolor="none")

    ax.axhline(10, color=FAIL_CORAL, linestyle="--", linewidth=1.1, label="Pass Threshold (10)")
    for bar, val in zip(bars, grouped.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.3,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=DARK_GREEN,
        )

    ax.set_ylim(0, max(grouped.max() + 2.5, 16))
    ax.set_xlabel("Weekly Study Time", fontsize=10, fontweight="bold")
    ax.set_ylabel("Average Final Grade (G3)", fontsize=10, fontweight="bold")
    ax.set_title("Study Time vs Average Final Grade", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    return fig


def plot_failures_vs_grade(df: pd.DataFrame) -> plt.Figure:
    """Render Previous Failures vs Average Final Grade (G3) bar chart."""
    grouped = df.groupby("failures")["G3"].mean().sort_index()

    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=140)
    fig.patch.set_facecolor(SOFT_BG)
    _apply_clean_axes_style(ax)

    x_labels = [f"{int(idx)} failure{'s' if idx != 1 else ''}" for idx in grouped.index]
    bar_colors = [PRIMARY_GREEN if val >= 10 else FAIL_CORAL for val in grouped.values]
    bars = ax.bar(x_labels, grouped.values, color=bar_colors, width=0.52)

    ax.axhline(10, color=DARK_GREEN, linestyle="--", linewidth=1.1, label="Pass Threshold (10)")
    for bar, val in zip(bars, grouped.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.25,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=TEXT_COLOR,
        )

    ax.set_ylim(0, max(grouped.max() + 2.5, 15))
    ax.set_xlabel("Previous Class Failures", fontsize=10, fontweight="bold")
    ax.set_ylabel("Average Final Grade (G3)", fontsize=10, fontweight="bold")
    ax.set_title("Previous Failures vs Average Final Grade", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    return fig


def plot_absences_vs_grade(df: pd.DataFrame) -> plt.Figure:
    """Render Absences vs Final Grade (G3) scatter & trend analysis."""
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=140)
    fig.patch.set_facecolor(SOFT_BG)
    _apply_clean_axes_style(ax)
    ax.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.8)

    pass_df = df[df["G3"] >= 10]
    fail_df = df[df["G3"] < 10]

    ax.scatter(
        pass_df["absences"],
        pass_df["G3"],
        color=PRIMARY_GREEN,
        alpha=0.55,
        s=26,
        label="Pass (G3 >= 10)",
        edgecolors="none",
    )
    ax.scatter(
        fail_df["absences"],
        fail_df["G3"],
        color=FAIL_CORAL,
        alpha=0.7,
        s=30,
        label="Fail (G3 < 10)",
        edgecolors="none",
    )

    # Linear trend line
    x_vals = df["absences"].to_numpy(dtype=float)
    y_vals = df["G3"].to_numpy(dtype=float)
    if len(x_vals) > 1 and np.std(x_vals) > 0:
        slope, intercept = np.polyfit(x_vals, y_vals, 1)
        x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
        ax.plot(
            x_line,
            slope * x_line + intercept,
            color=DARK_GREEN,
            linewidth=1.8,
            linestyle="-",
            label="Trend Line",
        )

    ax.axhline(10, color=FAIL_CORAL, linestyle="--", linewidth=1.0, alpha=0.85)
    ax.set_ylim(-0.5, 20.5)
    ax.set_xlabel("Number of Absences", fontsize=10, fontweight="bold")
    ax.set_ylabel("Final Grade (G3)", fontsize=10, fontweight="bold")
    ax.set_title("Absences vs Final Grade Analysis", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=8.2, loc="lower right")
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm: np.ndarray, labels: list[str]) -> plt.Figure:
    """Render a clean confusion matrix heatmap using the green palette."""
    fig, ax = plt.subplots(figsize=(4.6, 3.6), dpi=140)
    fig.patch.set_facecolor(SOFT_BG)

    cmap = sns.light_palette(PRIMARY_GREEN, as_cmap=True)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=cmap,
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        linewidths=1.5,
        linecolor="#FFFFFF",
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Class", fontsize=10, fontweight="bold", color=DARK_GREEN)
    ax.set_ylabel("Actual Class", fontsize=10, fontweight="bold", color=DARK_GREEN)
    ax.set_title("Confusion Matrix (Hold-out Test Set)", fontsize=11.5, fontweight="bold", color=DARK_GREEN, pad=10)
    ax.tick_params(colors=TEXT_COLOR, labelsize=10)
    fig.tight_layout()
    return fig
