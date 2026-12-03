from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

DEFAULT_CSV = Path(__file__).resolve().parent / "Dataset" / "semester_results_clean.csv"

REQUIRED_COLUMNS = [
    "student_id", "batch", "semester_no",
    "result", "percentage", "failed_subjects",
]
NUMERIC_COLUMNS = ["batch", "semester_no", "percentage", "failed_subjects"]
RESULT_ORDER = ["FCD", "FC", "SC", "FAIL"]
RESULT_COLORS = {
    "FCD": "#2a9d8f", "FC": "#e9c46a", "SC": "#f4a261", "FAIL": "#e76f51",
}

sns.set_theme(style="whitegrid", context="notebook")


@st.cache_data(show_spinner="Loading dataset...")
def load_clean_data(csv_path: str):
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    raw = pd.read_csv(path)

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    quality = {
        "raw_shape": raw.shape,
        "missing": raw.isnull().sum().rename("Missing values").to_frame(),
        "duplicates": int(raw.duplicated().sum()),
    }

    df = raw.copy()
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["student_id", "batch", "semester_no", "result"]).copy()
    df["batch"] = df["batch"].astype(int)
    df["semester_no"] = df["semester_no"].astype(int)
    df["result"] = df["result"].astype(str).str.strip().str.upper()
    df["pass_status"] = np.where(df["result"] == "FAIL", "Fail", "Pass")

    quality["clean_shape"] = df.shape
    return df, quality


def result_table(df):
    counts = df["result"].value_counts()
    out = pd.DataFrame({
        "Count": counts,
        "Percent": (counts / len(df) * 100).round(2),
    })
    return out.reindex([r for r in RESULT_ORDER if r in out.index])


def pass_fail_table(df):
    counts = df["pass_status"].value_counts()
    return pd.DataFrame({
        "Count": counts,
        "Percent": (counts / len(df) * 100).round(2),
    })


def fig_batch_semester(df):
    ct = pd.crosstab(df["batch"], df["semester_no"])
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(ct, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title("Student Records per Batch and Semester")
    ax.set_xlabel("Semester Number")
    ax.set_ylabel("Batch")
    fig.tight_layout()
    return fig


def fig_result_distribution(df):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(
        data=df, x="result", order=RESULT_ORDER, hue="result",
        palette=RESULT_COLORS, legend=False, ax=ax,
    )
    ax.set_title("Distribution of Student Results")
    ax.set_xlabel("Result Category")
    ax.set_ylabel("Number of Records")
    fig.tight_layout()
    return fig


def fig_pass_fail(df):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(
        data=df, x="pass_status", hue="pass_status",
        palette={"Pass": "#2a9d8f", "Fail": "#e76f51"},
        legend=False, ax=ax,
    )
    ax.set_title("Pass and Fail Distribution")
    ax.set_xlabel("Status")
    ax.set_ylabel("Number of Records")
    fig.tight_layout()
    return fig


def fig_percentage_distribution(df):
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=df, x="percentage", bins=30, kde=True,
                 color="#457b9d", ax=ax)
    ax.set_title("Distribution of Semester Percentage")
    ax.set_xlabel("Percentage")
    ax.set_ylabel("Number of Records")
    fig.tight_layout()
    return fig


def fig_failed_subjects(df):
    d = df.dropna(subset=["failed_subjects"]).copy()
    d["failed_subjects"] = d["failed_subjects"].astype(int)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=d, x="failed_subjects", color="#e76f51", ax=ax)
    ax.set_title("Failed Subjects per Semester Record")
    ax.set_xlabel("Number of Failed Subjects")
    ax.set_ylabel("Number of Records")
    fig.tight_layout()
    return fig


def fig_backlogs_vs_performance(df):
    d = df.dropna(subset=["failed_subjects", "percentage"]).copy()
    d["failed_subjects"] = d["failed_subjects"].astype(int)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=d, x="failed_subjects", y="percentage",
                color="#a8dadc", ax=ax)
    ax.set_title("Percentage by Number of Failed Subjects")
    ax.set_xlabel("Number of Failed Subjects")
    ax.set_ylabel("Semester Percentage")
    fig.tight_layout()
    return fig


def fig_semester_performance(df):
    trend = df.groupby("semester_no")["percentage"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.lineplot(data=trend, x="semester_no", y="percentage",
                 marker="o", linewidth=2.5, color="#2a9d8f", ax=ax)
    ax.set_xticks(sorted(df["semester_no"].unique()))
    ax.set_title("Average Percentage Across Semesters")
    ax.set_xlabel("Semester Number")
    ax.set_ylabel("Average Percentage")
    fig.tight_layout()
    return fig


def fig_batch_performance(df):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(data=df, x="batch", y="percentage", hue="batch",
                estimator="mean", errorbar=None, palette="viridis",
                legend=False, ax=ax)
    ax.set_title("Average Performance by Batch")
    ax.set_xlabel("Batch")
    ax.set_ylabel("Average Percentage")
    fig.tight_layout()
    return fig


def fig_correlation(df):
    cols = ["semester_no", "batch", "percentage", "failed_subjects"]
    corr = df[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, vmin=-1, vmax=1, ax=ax)
    ax.set_title("Spearman Correlation")
    fig.tight_layout()
    return fig, corr


def show_fig(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def render_eda_tab(csv_path=DEFAULT_CSV):
    st.header("Exploratory Data Analysis")
    st.caption("Student semester results: patterns in performance, backlogs and trends.")

    try:
        df, quality = load_clean_data(str(csv_path))
    except (FileNotFoundError, ValueError) as e:
        st.error(str(e))
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Students", f"{df['student_id'].nunique():,}")
    c2.metric("Total Records", f"{len(df):,}")
    c3.metric("Batches", df["batch"].nunique())
    c4.metric("Semesters", df["semester_no"].nunique())

    with st.expander("Data quality and coverage"):
        q1, q2, q3 = st.columns(3)
        q1.metric("Raw shape", f"{quality['raw_shape'][0]} x {quality['raw_shape'][1]}")
        q2.metric("After cleaning", f"{quality['clean_shape'][0]} x {quality['clean_shape'][1]}")
        q3.metric("Duplicate rows", quality["duplicates"])

        st.markdown("**Missing values (raw data)**")
        st.dataframe(quality["missing"], use_container_width=True)

        st.markdown("**Records per batch and semester**")
        show_fig(fig_batch_semester(df))

    with st.expander("Preview data"):
        st.dataframe(df.head(20), use_container_width=True)

    st.divider()

    st.subheader("Results")
    left, right = st.columns(2)
    with left:
        show_fig(fig_result_distribution(df))
        st.dataframe(result_table(df), use_container_width=True)
    with right:
        show_fig(fig_pass_fail(df))
        st.dataframe(pass_fail_table(df), use_container_width=True)

    st.divider()

    st.subheader("Performance")
    left, right = st.columns([2, 1])
    with left:
        show_fig(fig_percentage_distribution(df))
    with right:
        st.markdown("**Percentage summary**")
        st.dataframe(df["percentage"].describe().round(2).to_frame("percentage"),
                     use_container_width=True)

    st.divider()

    st.subheader("Backlogs")
    left, right = st.columns(2)
    with left:
        show_fig(fig_failed_subjects(df))
    with right:
        show_fig(fig_backlogs_vs_performance(df))
    avg_by_fail = (
        df.groupby("failed_subjects")["percentage"].mean().round(2)
        .rename("Avg percentage").to_frame()
    )
    with st.expander("Average percentage by failed subjects"):
        st.dataframe(avg_by_fail, use_container_width=True)

    st.divider()

    st.subheader("Trends")
    left, right = st.columns(2)
    with left:
        show_fig(fig_semester_performance(df))
    with right:
        show_fig(fig_batch_performance(df))

    st.divider()

    st.subheader("Correlation")
    fig, corr = fig_correlation(df)
    left, right = st.columns([1, 1])
    with left:
        show_fig(fig)
    with right:
        st.dataframe(corr.round(2), use_container_width=True)
        st.caption(
            "Spearman correlation. Note: batch and semester_no are labels "
            "rather than true measurements, so read those two rows with care."
        )