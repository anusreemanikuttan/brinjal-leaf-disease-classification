import streamlit as st
import tensorflow as tf
import cv2
import numpy as np
from keras.applications.mobilenet_v2 import preprocess_input

model = tf.keras.models.load_model("brinjal_disease_model.keras")

class_names = [
    "Diseased Brinjal Leaf",
    "Fresh Brinjal Leaf"
]

st.set_page_config(
    page_title="Brinjal Leaf Disease Prediction",
    page_icon="🌿",
    layout="centered"
)

st.title("Brinjal Leaf Disease Prediction 🌿")
st.write("Upload or capture a brinjal leaf image to predict its condition.")

option = st.radio(
    "Choose image input method:",
    ["Upload Image", "Capture Image"]
)

image_file = None

if option == "Upload Image":
    image_file = st.file_uploader(
        "Upload a leaf image",
        type=["jpg", "jpeg", "png"]
    )

else:
    image_file = st.camera_input("Capture a leaf image")

if image_file is not None:

    file_bytes = np.asarray(
        bytearray(image_file.read()),
        dtype=np.uint8
    )

    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    st.image(img, caption="Selected Leaf Image", use_container_width=True)

    if st.button("Predict"):

        img = cv2.resize(img, (224, 224))

        img = preprocess_input(img.astype(np.float32))

        img = np.expand_dims(img, axis=0)

        prediction = model.predict(img)

        predicted_class = np.argmax(prediction)

        st.subheader("Prediction Result")

        st.success(class_names[predicted_class])
