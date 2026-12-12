
import streamlit as st
from ultralytics import YOLO
from PIL import Image

st.set_page_config(page_title="YOLO COCO Visual Search")

st.title("YOLO COCO Visual Search")
st.write("Upload an image to detect objects using YOLO.")

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image",
             use_container_width=True)

    if st.button("Detect Objects"):
        results = model.predict(image)

        result_image = results[0].plot()

        st.image(
            result_image,
            caption="Detection Result",
            channels="BGR",
            use_container_width=True
        )

        st.subheader("Detected Objects")

        if results[0].boxes is not None:
            for box in results[0].boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                name = model.names[class_id]

                st.write(
                    f"{name} - Confidence: {confidence:.2f}"
                )
