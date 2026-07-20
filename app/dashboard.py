import streamlit as st
from pathlib import Path
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO
from utils.ppe_analyzer import analyze_ppe, create_annotated_image


st.set_page_config(
    page_title="AI PPE Compliance Monitoring",
    page_icon="🦺",
    layout="wide"
)


@st.cache_resource
def load_model():
    model_path = (
        PROJECT_ROOT
        / "notebooks"
        / "runs"
        / "outputs"
        / "ppe_detection_v1"
        / "weights"
        / "best.pt"
    )

    return YOLO(str(model_path))


model = load_model()


st.title("AI-Based PPE Compliance Monitoring")

st.write(
    "Upload a construction-site image to analyze worker PPE compliance."
)


uploaded_file = st.file_uploader(
    "Upload construction image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    st.image(
        uploaded_file,
        caption="Uploaded Image",
        width="stretch"
    )

    if st.button("Analyze PPE Compliance"):

        with st.spinner("Running AI PPE analysis..."):

            suffix = Path(uploaded_file.name).suffix

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp_file:

                temp_file.write(uploaded_file.getbuffer())

                image_path = Path(temp_file.name)


            result = analyze_ppe(
                image_path=image_path,
                model=model
            )


            output_path = create_annotated_image(
                image_path=image_path,
                analysis_result=result
            )


        st.success("PPE analysis completed")


        col1, col2 = st.columns(2)


        with col1:

            st.subheader("Original Image")

            st.image(
                str(image_path),
                width="stretch"
            )


        with col2:

            st.subheader("Compliance Result")

            st.image(
                str(output_path),
                width="stretch"
            )
            
            # ==========================================================
            # COMPLIANCE DASHBOARD
            # ==========================================================

            workers = result["workers"]

            total_workers = len(workers)
            compliant = sum(
                1 for w in workers
                if w["status"] == "COMPLIANT"
            )
            review = total_workers - compliant

            compliance_rate = (
                (compliant / total_workers) * 100
                if total_workers > 0 else 0
            )

            st.header("Compliance Dashboard")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Workers", total_workers)
            c2.metric("Compliant", compliant)
            c3.metric("Review Required", review)
            c4.metric(
                "Compliance Rate",
                f"{compliance_rate:.1f}%"
            )


            # ==========================================================
            # MISSING PPE SUMMARY
            # ==========================================================

            missing_counts = {
                "helmet": 0,
                "vest": 0,
                "gloves": 0,
                "boots": 0,
            }

            for worker in workers:

                for item in worker["missing_ppe"]:

                    if item in missing_counts:
                        missing_counts[item] += 1

            st.subheader("Missing PPE Summary")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Helmet", missing_counts["helmet"])
            col2.metric("Vest", missing_counts["vest"])
            col3.metric("Gloves", missing_counts["gloves"])
            col4.metric("Boots", missing_counts["boots"])


            # ==========================================================
            # WORKER COMPLIANCE TABLE
            # ==========================================================

            import pandas as pd

            table = []

            for worker in workers:

                table.append({

                    "Worker": worker["worker_id"],

                    "Helmet":
                        "✅"
                        if "helmet" in worker["present_ppe"]
                        else "❌",

                    "Vest":
                        "✅"
                        if "vest" in worker["present_ppe"]
                        else "❌",

                    "Gloves":
                        "✅"
                        if "gloves" in worker["present_ppe"]
                        else "❌",

                    "Boots":
                        "✅"
                        if "boots" in worker["present_ppe"]
                        else "❌",

                    "Status": worker["status"]

                })

            df = pd.DataFrame(table)

            st.subheader("Worker Compliance Report")

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )


            # ==========================================================
            # DOWNLOAD CSV REPORT
            # ==========================================================

            csv = df.to_csv(index=False)

            st.download_button(
                label="Download Compliance Report",
                data=csv,
                file_name="ppe_compliance_report.csv",
                mime="text/csv"
            )