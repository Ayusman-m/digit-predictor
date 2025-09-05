import streamlit as st
import numpy as np
import cv2
from tensorflow import keras

# Load the trained model once at startup
@st.cache_resource
def load_model():
    return keras.models.load_model("mnist_cnn.h5")

model = load_model()

# Function to preprocess image
def preprocess_image(image):
    # Convert to grayscale
    img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Threshold to make it binary (digits more MNIST-like)
    _, img = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY_INV)

    # Resize to 28x28
    img = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)

    # Normalize
    img = img.astype("float32") / 255.0

    # Reshape for model input
    img = img.reshape(1, 28, 28, 1)
    return img

# Streamlit UI
st.title("✍️ Handwritten Digit Recognition (MNIST CNN)")
st.write("Upload an image of a handwritten digit (0–9) to get prediction.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Read the file
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)  # Read as BGR

    # Show original image
    st.image(img, channels="BGR", caption="Uploaded Image", use_column_width=True)

    # Preprocess & predict
    processed = preprocess_image(img)
    preds = model.predict(processed)
    digit = np.argmax(preds)
    confidence = np.max(preds)

    st.subheader(f"🔢 Predicted Digit: {digit}")
    st.write(f"📊 Confidence: {confidence:.2f}")
