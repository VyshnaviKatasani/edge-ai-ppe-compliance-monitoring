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


        st.subheader("Worker PPE Analysis")


        for worker in result["workers"]:

            st.markdown(
                f"### Worker {worker['worker_id']}"
            )

            st.write(
                "Present PPE:",
                worker["present_ppe"]
            )

            st.write(
                "Uncertain PPE:",
                worker["uncertain_ppe"]
            )

            st.write(
                "Missing PPE:",
                worker["missing_ppe"]
            )


            if worker["status"] == "COMPLIANT":

                st.success("COMPLIANT")

            else:

                st.warning("REVIEW REQUIRED")


            st.write(
                "PPE Confidence:",
                worker["ppe_confidence"]
            )

            st.divider()