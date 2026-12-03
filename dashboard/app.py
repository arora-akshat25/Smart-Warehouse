import streamlit as st
import cv2
import numpy as np
import pandas as pd

from PIL import Image
from ultralytics import YOLO
from pathlib import Path
from collections import Counter


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Warehouse Vision System",
    page_icon="🏭",
    layout="wide"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "warehouse_training"
    / "warehouse_yolo11"
    / "weights"
    / "best.pt"
)

# Actual test results from your completed training
MODEL_METRICS = {
    "mAP50": 52.28,
    "mAP50-95": 36.33,
    "Precision": 70.40,
    "Recall": 53.14
}


# ============================================================
# CUSTOM STYLING
# ============================================================

st.markdown("""
<style>

.main {
    background-color: #0e1117;
}

.block-container {
    padding-top: 2rem;
}

[data-testid="stMetric"] {
    background-color: #1c2333;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #30394d;
}

h1, h2, h3 {
    color: #ffffff;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# LOAD CUSTOM TRAINED MODEL
# ============================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at: {MODEL_PATH}"
        )

    return YOLO(str(MODEL_PATH))


# ============================================================
# SESSION STATE
# ============================================================

if "detection_history" not in st.session_state:
    st.session_state.detection_history = []


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🏭 Warehouse AI")

st.sidebar.caption(
    "Deep Learning Based Computer Vision System"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "System Overview",
        "Object Detection Studio",
        "Model Performance"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Custom-trained YOLO11 warehouse object detection model"
)


# ============================================================
# SYSTEM OVERVIEW
# ============================================================

if page == "System Overview":

    st.title("AI-Powered Intelligent Warehouse Vision System")

    st.markdown(
        "### Deep Learning Based Warehouse Object Detection and Monitoring"
    )

    st.write(
        """
        This system uses a custom-trained YOLO11 deep learning model
        to detect, classify and localize warehouse objects.
        """
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Supported Classes", "25")
    col2.metric("Model Architecture", "YOLO11n")
    col3.metric("Detection Framework", "Ultralytics")

    st.divider()

    st.subheader("Model Test Performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("mAP50", "52.28%")
    c2.metric("mAP50-95", "36.33%")
    c3.metric("Precision", "70.40%")
    c4.metric("Recall", "53.14%")

    st.caption(
        "These are the actual test-set results from the completed model evaluation."
    )

    st.divider()

    st.subheader("System Capabilities")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **Computer Vision**
        - Warehouse object detection
        - Object classification
        - Bounding-box localization
        - Object counting
        """)

    with col2:
        st.markdown("""
        **Planned Extensions**
        - Video object tracking
        - Warehouse analytics
        - Obstacle identification
        - AMR simulation integration
        """)

    st.divider()

    st.subheader("Recent Detection Activity")

    history = st.session_state.detection_history

    if history:

        df = pd.DataFrame(history)

        st.dataframe(
            df,
            use_container_width=True
        )

    else:

        st.info(
            "No detections yet. Visit Object Detection Studio to get started."
        )


# ============================================================
# OBJECT DETECTION STUDIO
# ============================================================

elif page == "Object Detection Studio":

    st.title("Object Detection Studio")

    st.write(
        "Upload a warehouse image and run inference using your custom-trained YOLO11 model."
    )

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload Warehouse Image",
        type=["jpg", "jpeg", "png", "bmp"]
    )

    confidence = st.slider(
        "Detection Confidence Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Image")
            st.image(
                image,
                use_container_width=True
            )

        if st.button(
            "🚀 Run Object Detection",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Loading model and detecting warehouse objects..."
                ):

                    model = load_model()

                    image_array = np.array(image)

                    results = model.predict(
                        source=image_array,
                        conf=confidence,
                        verbose=False
                    )

                    result = results[0]

                    # YOLO annotated image is BGR
                    annotated_image = result.plot()

                    annotated_image = cv2.cvtColor(
                        annotated_image,
                        cv2.COLOR_BGR2RGB
                    )

                    detections = []

                    for box in result.boxes:

                        class_id = int(box.cls[0])

                        class_name = model.names[class_id]

                        score = float(box.conf[0])

                        x1, y1, x2, y2 = (
                            box.xyxy[0].cpu().numpy().tolist()
                        )

                        detections.append({
                            "Object": class_name,
                            "Confidence": round(score * 100, 2),
                            "X1": round(x1, 2),
                            "Y1": round(y1, 2),
                            "X2": round(x2, 2),
                            "Y2": round(y2, 2)
                        })

                with col2:

                    st.subheader("Detection Results")

                    st.image(
                        annotated_image,
                        use_container_width=True
                    )

                st.divider()

                st.subheader("Detection Summary")

                total_objects = len(detections)

                counts = Counter(
                    item["Object"] for item in detections
                )

                avg_confidence = (
                    np.mean([
                        item["Confidence"]
                        for item in detections
                    ])
                    if detections else 0
                )

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Total Objects",
                    total_objects
                )

                c2.metric(
                    "Unique Classes",
                    len(counts)
                )

                c3.metric(
                    "Average Confidence",
                    f"{avg_confidence:.2f}%"
                )

                st.divider()

                st.subheader("Detected Object Categories")

                if counts:

                    count_df = pd.DataFrame(
                        list(counts.items()),
                        columns=["Object", "Count"]
                    )

                    st.bar_chart(
                        count_df.set_index("Object")
                    )

                    st.dataframe(
                        count_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.subheader("Individual Detection Details")

                    detection_df = pd.DataFrame(detections)

                    st.dataframe(
                        detection_df,
                        use_container_width=True,
                        hide_index=True
                    )

                else:

                    st.warning(
                        "No objects detected. Try lowering the confidence threshold."
                    )

                st.session_state.detection_history.append({
                    "Image": uploaded_file.name,
                    "Total Objects": total_objects,
                    "Unique Classes": len(counts),
                    "Average Confidence": round(
                        avg_confidence, 2
                    )
                })

            except Exception as e:

                st.error(
                    f"Detection failed: {str(e)}"
                )

    else:

        st.info(
            "Upload an image to begin warehouse object detection."
        )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.title("Deep Learning Model Performance")

    st.write(
        "Evaluation results of the custom-trained YOLO11 warehouse detection model."
    )

    st.divider()

    st.subheader("Test Dataset Evaluation")

    c1, c2 = st.columns(2)

    c1.metric(
        "Test mAP50",
        "52.28%"
    )

    c2.metric(
        "Test mAP50-95",
        "36.33%"
    )

    c3, c4 = st.columns(2)

    c3.metric(
        "Test Precision",
        "70.40%"
    )

    c4.metric(
        "Test Recall",
        "53.14%"
    )

    st.divider()

    st.subheader("Understanding the Metrics")

    st.markdown("""
    | Metric | Meaning |
    |---|---|
    | mAP50 | Mean Average Precision at IoU 0.50 |
    | mAP50-95 | Average mAP across IoU thresholds 0.50 to 0.95 |
    | Precision | Proportion of predicted detections that are correct |
    | Recall | Proportion of ground-truth objects successfully detected |
    """)

    st.divider()

    st.subheader("Training Results")

    results_image = (
        PROJECT_ROOT
        / "experiments"
        / "warehouse_training"
        / "warehouse_yolo11"
        / "results.png"
    )

    confusion_image = (
        PROJECT_ROOT
        / "experiments"
        / "warehouse_training"
        / "warehouse_yolo11"
        / "confusion_matrix.png"
    )

    if results_image.exists():

        st.markdown("#### Training and Validation Curves")

        st.image(
            str(results_image),
            use_container_width=True
        )

    else:

        st.warning(
            "Training results graph not found at the expected location."
        )

    if confusion_image.exists():

        st.markdown("#### Confusion Matrix")

        st.image(
            str(confusion_image),
            use_container_width=True
        )

    else:

        st.warning(
            "Confusion matrix not found at the expected location."
        )

    st.caption(
        "Performance values shown above are from the completed test evaluation, not live calculations."
    )


# ============================================================
# FOOTER
# ============================================================

st.sidebar.divider()

st.sidebar.caption(
    "AI-Powered Intelligent Warehouse Vision System"
)

st.sidebar.caption(
    "Deep Learning | Computer Vision | YOLO11"
)