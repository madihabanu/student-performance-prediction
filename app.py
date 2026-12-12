import streamlit as st
import pandas as pd
from pathlib import Path
from eda_tab import render_eda_tab
import joblib

st.set_page_config(page_title="Student Performance Prediction", layout="wide")

DATA_DIR = Path(__file__).parent / "dataset"

@st.cache_data
def load_semester_data():
    return pd.read_csv(DATA_DIR / "semester_results_clean.csv")

@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "Models" / "model.pkl")
semester_df = load_semester_data()

def load_css(file_name):
    css = (Path(__file__).parent / file_name).read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
load_css("styles.css")

SCORE = {"FCD": 3, "FC": 2, "SC": 1, "Fail": 0}
GROUP_LETTER = {"Doing well": "A", "Needs attention": "B", "Needs support": "C"}

def get_group(scores):
    if min(scores) == 0:
        return "Needs support"
    elif min(scores) >= 2:
        return "Doing well"
    else:
        return "Needs attention"

def show_result_legend():
    st.caption(
        "**FCD** = First Class with Distinction · **FC** = First Class · "
        "**SC** = Second Class · **Fail** = failed at least one subject"
    )

st.title("Student Performance Prediction")

LOGO_PATH = Path(__file__).parent / "assets" / "mitlogo.png"

if LOGO_PATH.exists():
    st.sidebar.image(str(LOGO_PATH), width=120,output_format="PNG")

st.sidebar.markdown(
    "<div class='college-name'>MIT Mysore</div>"
    "<div class='college-dept'>Department of CSE (Data Science)</div>",
    unsafe_allow_html=True,
)

page = st.sidebar.radio("", ["Overview", "EDA", "Model Results", "Predict","Batch Prediction"])

if page == "Overview":
    st.header("Overview")

    st.write(
        "An overview of student academic performance "
        "based on previous semester results."
    )

    # Use all semester records
    academic_df = semester_df.copy()

    # Count unique students
    total_students = academic_df["student_id"].nunique()

    # Count semester records
    total_records = len(academic_df)

    # Identify students with at least one failed semester
    student_risk = (
        academic_df.groupby("student_id")["at_risk"]
        .max()
    )

    students_at_risk = int(student_risk.sum())

    risk_percentage = (
        students_at_risk / total_students * 100
    )

    # Display metrics
    c1, c2, c3 = st.columns(3)

    c1.metric("Total Students", total_students)
    c2.metric("Students At-Risk", students_at_risk)
    c3.metric("At-Risk Percentage", f"{risk_percentage:.1f}%")

    result_counts = (
    academic_df["result"]
    .value_counts()
    .rename_axis("Result")
    .reset_index(name="Count")
)

    score_map = {"FCD": 3, "FC": 2, "SC": 1, "PASS": 1, "FAIL": 0}
    label_map = {3: "FCD", 2: "FC", 1: "SC", 0: "Fail"}

    lowest_score = (
        academic_df.assign(
            score=academic_df["result"].astype(str).str.strip().str.upper().map(score_map)
        )
        .groupby("student_id")["score"]
        .min()
    )

    student_counts = (
        lowest_score.map(label_map)
        .value_counts()
        .reindex(["FCD", "FC", "SC", "Fail"], fill_value=0)
        .rename_axis("Result")
        .reset_index(name="Students")
    )

    st.subheader("Students by lowest result")
    st.bar_chart(
        student_counts,
        x="Result",
        y="Students",
        x_label="Lowest result in any semester",
        y_label="Number of Students",
    )
    st.caption(
        f"Each of the {total_students} students is counted once, by their lowest result "
        "in any semester. A student who failed even one semester is counted under Fail."
    )
    show_result_legend()

    with st.expander(f"Semester results (all {total_records} records)"):
        result_counts = (
            academic_df["result"]
            .value_counts()
            .rename_axis("Result")
            .reset_index(name="Count")
        )
        st.bar_chart(
            result_counts,
            x="Result",
            y="Count",
            x_label="Result Category",
            y_label="Number of Semester Results",
        )
        st.caption("This chart counts semester results. One student has one result per semester.")

    st.subheader("Student Academic Records")

    with st.expander("View All Records"):

        filtered_df = academic_df.copy()

        # Student ID search
        search_id = st.text_input(
            "Search by Student ID",
            placeholder="Enter Student ID"
        )

        if search_id:
            filtered_df = filtered_df[
                filtered_df["student_id"]
                .astype(str)
                .str.contains(search_id, case=False, na=False)
            ]

        # Semester filter
        semesters = sorted(academic_df["semester_no"].dropna().unique())

        selected_semester = st.selectbox(
            "Filter by Semester",
            ["All Semesters"] + semesters
        )

        if selected_semester != "All Semesters":
            filtered_df = filtered_df[
                filtered_df["semester_no"] == selected_semester
            ]

        # Result filter
        results = sorted(academic_df["result"].dropna().unique())

        selected_result = st.selectbox(
            "Filter by Result",
            ["All Results"] + results
        )

        if selected_result != "All Results":
            filtered_df = filtered_df[
                filtered_df["result"] == selected_result
            ]

        # Display filtered records
        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            f"Showing {len(filtered_df)} of {len(academic_df)} records"
        )

        # Download filtered records
        csv = filtered_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Filtered Records",
            data=csv,
            file_name="filtered_student_records.csv",
            mime="text/csv"
        )
    with st.expander("Future scope"):
        st.markdown(
            "- Department-wide upload with mentor filters\n"
            "- Models trained for each department\n"
            "- Teacher login and access by role\n"
            "- Database storage and yearly retraining"
        )
        
elif page == "EDA":
    render_eda_tab(DATA_DIR / "semester_results_clean.csv")

elif page == "Model Results":
    st.header("Model Results")
    st.caption("Tested on unseen batches (2024 and 2025). This is an estimate, not a guarantee.")

    metrics_path = Path(__file__).parent / "Models" / "metrics.csv"

    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)

        best = metrics[metrics["model"] == "Logistic Regression"].iloc[0]

        st.subheader("Chosen model: Logistic Regression")

        c1, c2, c3 = st.columns(3)
        c1.metric("Fails caught", f"{best['caught']} of {best['caught'] + best['missed']}")
        c2.metric("Fail recall", f"{best['fail_recall']:.0%}")
        c3.metric("Fail precision", f"{best['fail_precision']:.0%}")

        st.subheader("What happened on the test batches")
        matrix = pd.DataFrame(
            [
                [int(best["correct_passes"]), int(best["false_alarms"])],
                [int(best["missed"]), int(best["caught"])],
            ],
            index=["Really passed", "Really failed"],
            columns=["Predicted pass", "Predicted fail"],
        )
        st.table(matrix)
        st.caption("Logistic Regression on 211 unseen records from batches 2024 and 2025.")

        st.subheader("Model comparison")
        st.dataframe(metrics, hide_index=True)
    else:
        st.info("The model has not been trained yet. Results will appear here once Models/metrics.csv is added.")


elif page == "Batch Prediction":
    st.header("Batch Prediction")
    st.caption("Upload results for a department or batch so mentors can check the students most at risk first. This is an estimate, not a guarantee.")
    st.info("The model was trained on CS&E (Data Science) results. For other departments, treat the risk as a rough guide only.")

    template = pd.DataFrame({
        "student_id": ["2022_001", "2022_001", "2022_002", "2022_002"],
        "semester_no": [1, 2, 1, 2],
        "result": ["Fail", "FCD", "FC", "SC"],
        "percentage": [62.5, 70.0, 68.0, 55.0],
        "failed_subjects": [1, 0, 0, 0],
    })

    st.download_button(
        label="Download CSV template",
        data=template.to_csv(index=False).encode("utf-8"),
        file_name="batch_template.csv",
        mime="text/csv",
    )
    show_result_legend()
    uploaded = st.file_uploader("Upload batch CSV", type="csv")

    if uploaded is not None:
        batch_df = pd.read_csv(uploaded, encoding="utf-8-sig")
        batch_df.columns = batch_df.columns.str.strip().str.lower()

        required = ["student_id", "semester_no", "result", "percentage", "failed_subjects"]
        missing = [c for c in required if c not in batch_df.columns]

        private_words = ["name", "usn"]
        private_cols = [
            c for c in batch_df.columns
            if any(word in c.lower() for word in private_words)
        ]

        if private_cols:
            st.error(f"This file has columns that may hold private data: {private_cols}. Remove them and upload again.")
        elif missing:
            st.error(f"Missing columns: {missing}. Columns found in your file: {list(batch_df.columns)}. Please use the template.")
        else:
            st.success(f"File accepted: {batch_df['student_id'].nunique()} students, {len(batch_df)} rows.")
            st.write("Preview of your file (first 5 rows):")
            st.dataframe(batch_df.head(), hide_index=True)

            for col in ["percentage", "failed_subjects"]:
                batch_df[col] = pd.to_numeric(batch_df[col], errors="coerce")

            batch_df["result"] = batch_df["result"].astype(str).str.strip().str.upper()
            score_map = {"FCD": 3, "FC": 2, "SC": 1, "PASS": 1, "FAIL": 0}
            score_label = {3: "FCD", 2: "FC", 1: "SC", 0: "Fail"}
            batch_df["score"] = batch_df["result"].map(score_map)

            rows = []
            skipped = []
            for student, g in batch_df.groupby("student_id"):
                g = g.sort_values("semester_no")
                last = g.iloc[-1]
                target = int(last["semester_no"]) + 1

                if target > 8:
                    skipped.append({"student_id": student, "reason": "Already finished semester 8"})
                    continue
                if g["score"].isna().any():
                    skipped.append({"student_id": student, "reason": "A result is not FCD, FC, SC, Pass or Fail"})
                    continue
                if g["percentage"].isna().any() or pd.isna(last["failed_subjects"]):
                    skipped.append({"student_id": student, "reason": "A percentage or failed-subjects value is missing"})
                    continue

                rows.append({
                    "student_id": student,
                    "target_sem": target,
                    "n_prev_sems": len(g),
                    "prev_pct": last["percentage"],
                    "prev_score": last["score"],
                    "prev_failed_subjects": last["failed_subjects"],
                    "avg_prev_pct": g["percentage"].mean(),
                    "min_prev_pct": g["percentage"].min(),
                    "prev_fail_count": (g["result"] == "FAIL").sum(),
                    "group": get_group(g["score"].tolist()),
                })

            if skipped:
                st.warning(f"{len(skipped)} student(s) could not be predicted and are not in the ranked list.")
                st.dataframe(pd.DataFrame(skipped), hide_index=True)

            features_df = pd.DataFrame(rows)

            if features_df.empty:
                st.warning("No students could be predicted. Check the results and percentages in your file.")
            else:
                features_df = features_df.dropna()

                display = features_df.drop(columns=["group"]).copy()
                display["prev_score"] = display["prev_score"].astype(int).map(score_label)
                display = display.round(1).rename(columns={
                    "student_id": "Student ID",
                    "target_sem": "Semester being predicted",
                    "n_prev_sems": "Earlier semesters entered",
                    "prev_pct": "Last semester percentage",
                    "prev_score": "Last semester result",
                    "prev_failed_subjects": "Subjects failed last semester",
                    "avg_prev_pct": "Average percentage",
                    "min_prev_pct": "Lowest percentage",
                    "prev_fail_count": "Earlier semesters failed",
                })

                with st.expander("Details used for the prediction"):
                    st.dataframe(display, hide_index=True)

                model = load_model()
                X = features_df[list(model.feature_names_in_)]
                features_df["risk"] = model.predict_proba(X)[:, 1]

                ranked = features_df[["student_id", "target_sem", "group", "risk"]].copy()
                ranked["group"] = ranked["group"].map(lambda x: f"{GROUP_LETTER[x]} - {x}")
                ranked["risk"] = (ranked["risk"] * 100).round(0)
                ranked = ranked.sort_values("risk", ascending=False)
                ranked = ranked.rename(columns={
                    "target_sem": "Predicting semester",
                    "group": "Group",
                    "risk": "Estimated risk (%)",
                })

                counts = ranked["Group"].str[0].value_counts()
                a, b, c = st.columns(3)
                a.metric("Group A - Doing well", int(counts.get("A", 0)))
                b.metric("Group B - Needs attention", int(counts.get("B", 0)))
                c.metric("Group C - Needs support", int(counts.get("C", 0)))

                st.subheader("Students by group")
                tab_a, tab_b, tab_c = st.tabs(["Group A", "Group B", "Group C"])
                for tab, letter, label in [
                    (tab_a, "A", "Doing well"),
                    (tab_b, "B", "Needs attention"),
                    (tab_c, "C", "Needs support"),
                ]:
                    with tab:
                        group_df = ranked[ranked["Group"].str.startswith(letter)]
                        st.write(f"Group {letter} - {label}: {len(group_df)} students")
                        st.dataframe(group_df, hide_index=True)
                        st.download_button(
                            label=f"Download Group {letter} list",
                            data=group_df.to_csv(index=False).encode("utf-8"),
                            file_name=f"group_{letter}.csv",
                            mime="text/csv",
                            key=f"download_{letter}",
                        )

                st.subheader("All students ranked by estimated risk")
                st.dataframe(ranked, hide_index=True)
                st.caption("Highest risk first. This is an estimate, not a guarantee.")

                st.download_button(
                    label="Download full risk list",
                    data=ranked.to_csv(index=False).encode("utf-8"),
                    file_name="risk_list.csv",
                    mime="text/csv",
                    key="download_all",
                )
                st.subheader("All students ranked by estimated risk")
                st.dataframe(ranked, hide_index=True)
                st.caption("Highest risk first. This is an estimate, not a guarantee.")

                st.download_button(
                    label="Download full risk list",
                    data=ranked.to_csv(index=False).encode("utf-8"),
                    file_name="risk_list.csv",
                    mime="text/csv",
                    key="download_all",
                )
else:
    st.header("Predict")
    st.caption("This is an estimate, not a guarantee.")

    target = st.selectbox("Which semester do you want to predict?", [2, 3, 4, 5, 6, 7, 8])
    st.write(f"Enter the results for semesters 1 to {target - 1}:")
    show_result_legend()

    with st.form("predict_form"):
        results = []
        percentages = []

        for i in range(1, target):
            col1, col2 = st.columns(2)
            results.append(
                col1.selectbox(f"Semester {i} result", ["FCD", "FC", "SC", "Fail"], key=f"res_{i}")
            )
            percentages.append(
                col2.number_input(f"Semester {i} percentage", min_value=0.0, max_value=100.0,
                                  value=60.0, step=0.5, key=f"pct_{i}")
            )

        last_failed = st.number_input(
            f"Subjects failed in semester {target - 1} (most recent semester only)",
            min_value=0, max_value=10, value=0, step=1, key="failed_last"
        )

        submitted = st.form_submit_button("Predict")

    if submitted:
        last_result = results[-1]

        if last_result == "Fail" and last_failed == 0:
            st.warning("The last semester is marked Fail, but 0 failed subjects were entered. Please correct one of them.")
            st.stop()

        if last_result != "Fail" and last_failed > 0:
            st.warning("Failed subjects were entered, but the last semester is not marked Fail. A student who fails any subject is marked Fail. Please correct one of them.")
            st.stop()

        features = {
            "target_sem": target,
            "n_prev_sems": target - 1,
            "prev_pct": percentages[-1],
            "prev_score": SCORE[results[-1]],
            "prev_failed_subjects": last_failed,
            "avg_prev_pct": sum(percentages) / len(percentages),
            "min_prev_pct": min(percentages),
            "prev_fail_count": results.count("Fail"),
        }

        readable = {
            "target_sem": "Semester being predicted",
            "n_prev_sems": "Earlier semesters entered",
            "prev_pct": "Last semester percentage",
            "prev_score": "Last semester result",
            "prev_failed_subjects": "Subjects failed last semester",
            "avg_prev_pct": "Average percentage",
            "min_prev_pct": "Lowest percentage",
            "prev_fail_count": "Earlier semesters failed",
        }
        display = pd.DataFrame([features]).round(1).rename(columns=readable)
        display["Last semester result"] = results[-1]

        with st.expander("Details used for the prediction"):
            st.dataframe(display, hide_index=True)

        scores = [SCORE[r] for r in results]
        group = get_group(scores)

        st.subheader(f"This student belongs to Group {GROUP_LETTER[group]}: {group}")

        if group == "Needs support":
            st.error("This student may need early help, such as mentoring or extra classes.")
        elif group == "Needs attention":
            st.warning("This student is worth keeping an eye on. Extra practice may help.")
        else:
            st.success("This student is doing well. No special action needed.")

        st.caption("Groups are estimates to help teachers give support. They are not a judgment of the student.")

        model = load_model()
        X = pd.DataFrame([features])[list(model.feature_names_in_)]
        risk = model.predict_proba(X)[0, 1]

        st.metric(f"Estimated risk of failing semester {target}", f"{risk:.0%}")
        st.progress(float(risk))