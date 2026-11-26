
import streamlit as st
import torch
import timm
import cv2
import numpy as np

from PIL import Image
from torchvision import transforms
import torch.nn.functional as F

# Page settings
st.set_page_config(
    page_title="Lightweight ViT - FER",
    page_icon="😊",
    layout="centered"
)

st.title("😊 Facial Expression Recognition")
st.subheader("Lightweight Vision Transformer")

st.write(
    "Recognize seven facial expression categories "
    "using a trained Vision Transformer model."
)

# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Expression classes
class_names = [
    "angry", "disgust", "fear", "happy",
    "neutral", "sad", "surprise"
]

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])

# Load trained model
@st.cache_resource
def load_model():

    model = timm.create_model(
        "vit_tiny_patch16_224",
        pretrained=False,
        num_classes=7
    )

    checkpoint = torch.load(
        "facial_expression_vit.pth",
        map_location=device
    )

    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()

    return model

# Face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Prediction function
def predict_expression(image):

    model = load_model()

    input_tensor = transform(image)
    input_tensor = input_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        probabilities = F.softmax(output, dim=1)

    confidence, predicted = torch.max(
        probabilities, dim=1
    )

    return (
        class_names[predicted.item()],
        confidence.item() * 100,
        probabilities[0].cpu().numpy()
    )

# Face detection function
def detect_face(image):

    image_array = np.array(image.convert("RGB"))

    gray = cv2.cvtColor(
        image_array, cv2.COLOR_RGB2GRAY
    )

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(50, 50)
    )

    if len(faces) == 0:
        return None, image_array

    # Select largest detected face
    x, y, w, h = max(
        faces,
        key=lambda face: face[2] * face[3]
    )

    face_crop = image_array[y:y+h, x:x+w]

    # Draw rectangle around detected face
    display_image = image_array.copy()

    cv2.rectangle(
        display_image,
        (x, y),
        (x+w, y+h),
        (0, 255, 0),
        3
    )

    return face_crop, display_image


# Application options
tab1, tab2 = st.tabs([
    "Upload Image",
    "Use Webcam"
])

# Image upload
with tab1:

    st.header("Upload a Facial Image")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

        if st.button("Predict Expression", key="upload"):

            with st.spinner("Analyzing face..."):

                face, display = detect_face(image)

                if face is None:
                    st.warning(
                        "No face detected. "
                        "Trying prediction on the full image."
                    )
                    face_image = image
                else:
                    face_image = Image.fromarray(face)
                    st.image(
                        display,
                        caption="Detected Face",
                        use_container_width=True
                    )

                expression, confidence, probabilities = (
                    predict_expression(face_image)
                )

                st.success(
                    "Predicted Expression: " +
                    expression.upper()
                )

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

                st.bar_chart({
                    class_names[i]: float(probabilities[i])
                    for i in range(7)
                })


# Webcam capture
with tab2:

    st.header("Webcam Expression Recognition")

    st.write(
        "Allow camera access and capture a picture "
        "of your face."
    )

    camera_image = st.camera_input(
        "Take a picture using your webcam"
    )

    if camera_image is not None:

        image = Image.open(camera_image).convert("RGB")

        face, display = detect_face(image)

        if face is None:

            st.warning(
                "No face detected. Please try again "
                "with your face clearly visible."
            )

        else:

            st.image(
                display,
                caption="Face Detected",
                use_container_width=True
            )

            if st.button(
                "Recognize Expression",
                key="webcam"
            ):

                face_image = Image.fromarray(face)

                expression, confidence, probabilities = (
                    predict_expression(face_image)
                )

                st.success(
                    "Predicted Expression: " +
                    expression.upper()
                )

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

                st.bar_chart({
                    class_names[i]: float(probabilities[i])
                    for i in range(7)
                })


st.divider()

st.caption(
    "B.Tech CSE Project | Lightweight Vision Transformer FER"
)
