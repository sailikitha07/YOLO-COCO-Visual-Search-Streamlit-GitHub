# YOLO-COCO-Visual-Search-Streamlit-GitHub
YOLO COCO Visual Search is an AI-based application that detects multiple objects in images using Python, YOLO, and the COCO dataset. Streamlit provides an interactive interface to display detected objects with labels and bounding boxes, while GitHub is used for code management and project sharing.

## 1. Introduction
This project uses YOLO object detection with the COCO dataset to identify objects in uploaded images.

## 2. Technologies Used
- Python
- YOLOv8
- COCO Dataset
- Streamlit
- OpenCV
- VS Code
- Conda

## 3. Environment Setup
```bash
conda create -n yolo_env python=3.10 -y
conda activate yolo_env
```

## 4. Install Libraries
```bash
pip install -r requirements.txt
```
## Python program
```python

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

```
## 5. Run Application
```bash
streamlit run app.py
```

## 6. CPU/GPU Support
The application can run using CPU. NVIDIA GPU acceleration can also be configured on supported systems.

## 7. Results
The application detects objects and displays their names, confidence scores, and bounding boxes.

## 8. Output and Terminal Screenshots
<img width="787" height="1005" alt="image" src="https://github.com/user-attachments/assets/8c93dad5-53b6-44c9-8f0e-386edfe574e7" />
<img width="721" height="703" alt="image" src="https://github.com/user-attachments/assets/052dfd2c-3b0b-4881-b191-efd1b4ede7bc" />
<img width="676" height="472" alt="image" src="https://github.com/user-attachments/assets/719d6b62-bc07-4f7b-8180-6dd9c401595a" />
<img width="830" height="32" alt="image" src="https://github.com/user-attachments/assets/9538d438-8f26-4a49-b8aa-5aaa55dca296" />
<img width="462" height="81" alt="image" src="https://github.com/user-attachments/assets/4d6ee919-730b-42e6-a7e7-07d3516d8e70" />


## 9. Conclusion
This project demonstrates real-time image-based object detection through a Streamlit interface using a pretrained YOLO model.
