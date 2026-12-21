

import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from ultralytics import YOLO

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="AI Road Damage Detection",
    page_icon="🚧",
    layout="wide"
)

# ---------------- LOAD YOLO MODEL ----------------

@st.cache_resource
def load_model():
    return YOLO("models/best.pt")

model = load_model()

# ---------------- TITLE ----------------

st.title("🚧 AI-Based Road Damage Detection")

st.write(
    "Detect road damages using Python, OpenCV and YOLO11."
)

st.markdown("---")

# ---------------- SIDEBAR ----------------

st.sidebar.title("Detection Menu")

option = st.sidebar.radio(
    "Select Detection Mode",
    [
        "Home",
        "Image Detection",
        "Video Detection",
        "Live Camera"
    ]
)

# ---------------- HOME ----------------

if option == "Home":

    st.header("Welcome to AI Road Damage Detection")

    st.write(
        "This application detects road damages automatically "
        "using a trained YOLO11 model."
    )

    st.subheader("Supported Road Damage Classes")

    col1, col2 = st.columns(2)

    with col1:
        st.info("1. Longitudinal Crack")
        st.info("2. Transverse Crack")

    with col2:
        st.info("3. Alligator Crack")
        st.info("4. Pothole")

    st.success("YOLO11 model loaded successfully!")

# ---------------- IMAGE DETECTION ----------------

elif option == "Image Detection":

    st.header("🖼️ Road Image Detection")

    uploaded_file = st.file_uploader(
        "Upload a road image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        file_bytes = np.frombuffer(
            uploaded_file.getvalue(),
            np.uint8
        )

        image = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

        if image is None:

            st.error("Unable to read the uploaded image.")

        else:

            st.subheader("Original Image")

            st.image(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                use_container_width=True
            )

            if st.button("Detect Road Damage"):

                with st.spinner("Detecting road damage..."):

                    results = model.predict(
                        source=image,
                        conf=0.01,
                        imgsz=640,
                        verbose=False
                    )

                    result = results[0]

                    detected_image = result.plot()

                    detected_image = cv2.cvtColor(
                        detected_image,
                        cv2.COLOR_BGR2RGB
                    )

                st.subheader("Detection Result")

                st.image(
                    detected_image,
                    caption="Road Damage Detection Output",
                    use_container_width=True
                )

                total = len(result.boxes)

                st.success(
                    f"Total detections: {total}"
                )

                if total > 0:

                    st.subheader("Damage Details")

                    for box in result.boxes:

                        class_id = int(box.cls[0])
                        confidence = float(box.conf[0])

                        st.write(
                            f"Damage: {model.names[class_id]}"
                        )

                        st.write(
                            f"Confidence: {confidence:.3f}"
                        )

                        st.markdown("---")

                else:

                    st.warning(
                        "No road damage detected. Try another image."
                    )

# ---------------- VIDEO DETECTION ----------------

elif option == "Video Detection":

    st.header("🎥 Road Video Detection")

    uploaded_video = st.file_uploader(
        "Upload a road video",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_video is not None:

        if st.button("Start Video Detection"):

            temp_input = tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp4"
            )

            temp_output = tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp4"
            )

            input_path = temp_input.name
            output_path = temp_output.name

            temp_input.write(uploaded_video.read())

            temp_input.close()
            temp_output.close()

            cap = cv2.VideoCapture(input_path)

            fps = cap.get(cv2.CAP_PROP_FPS)

            if fps <= 0:
                fps = 25

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            out = cv2.VideoWriter(
                output_path,
                fourcc,
                fps,
                (width, height)
            )

            frame_placeholder = st.empty()
            progress = st.progress(0)

            total_frames = int(
                cap.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            frame_count = 0
            total_detections = 0

            while cap.isOpened():

                ret, frame = cap.read()

                if not ret:
                    break

                results = model.predict(
                    source=frame,
                    conf=0.05,
                    imgsz=640,
                    verbose=False
                )

                result = results[0]

                total_detections += len(result.boxes)

                annotated = result.plot()

                out.write(annotated)

                frame_rgb = cv2.cvtColor(
                    annotated,
                    cv2.COLOR_BGR2RGB
                )

                frame_placeholder.image(
                    frame_rgb,
                    channels="RGB",
                    use_container_width=True
                )

                frame_count += 1

                if total_frames > 0:
                    progress.progress(
                        min(frame_count / total_frames, 1.0)
                    )

            cap.release()
            out.release()

            os.remove(input_path)

            st.success("Video detection completed!")

            st.write(
                "Total frames processed:",
                frame_count
            )

            st.write(
                "Total detections across frames:",
                total_detections
            )

            with open(output_path, "rb") as video_file:

                st.download_button(
                    "Download Detected Video",
                    data=video_file,
                    file_name="road_damage_detected.mp4",
                    mime="video/mp4"
                )

            os.remove(output_path)

# ---------------- LIVE CAMERA ----------------


elif option == "Live Camera":
    st.header("Live Camera Road Damage Detection")

    st.write("Click the button below to start live camera detection.")

    if st.button("Start Live Camera"):
        st.info("Live camera detection started. Press Q in the camera window to stop.")

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st.error("Camera could not be opened.")
        else:
            camera_display = st.empty()
            stop_camera = st.button("Stop Camera")

            while cap.isOpened():
                ret, frame = cap.read()

                if not ret:
                    st.error("Unable to read camera frame.")
                    break

                results = model.predict(
                    source=frame,
                    conf=0.01,
                    imgsz=640,
                    verbose=False
                )

                annotated_frame = results[0].plot()
                annotated_frame = cv2.cvtColor(
                    annotated_frame,
                    cv2.COLOR_BGR2RGB
                )

                camera_display.image(
                    annotated_frame,
                    channels="RGB"
                )

            cap.release()


# ---------------- FOOTER ----------------

st.sidebar.markdown("---")

st.sidebar.caption(
    "AI Road Damage Detection | YOLO11 | OpenCV"
)
