import streamlit as st
import os
import gdown
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten
from tensorflow.keras.layers import Dense, BatchNormalization, Dropout

# Build the same CNN architecture
model = Sequential([
    tf.keras.Input(shape=(256, 256, 3)),

    Conv2D(32, (3,3), activation='relu', padding='valid'),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2,2), strides=2),

    Conv2D(64, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2,2), strides=2),

    Conv2D(128, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2,2), strides=2),

    Flatten(),

    Dense(128, activation='relu'),
    Dropout(0.1),

    Dense(64, activation='relu'),
    Dropout(0.1),

    Dense(1, activation='sigmoid')
])
WEIGHTS_PATH = "weights.weights.h5"
FILE_ID = "1j8O6f0NRtG9b39040MN4XsRplSwBI5cD"

if not os.path.exists(WEIGHTS_PATH):
    st.info("Downloading model weights...")
    url = f"https://drive.google.com/uc?id={FILE_ID}"
    gdown.download(url, WEIGHTS_PATH, quiet=False)

model.load_weights(WEIGHTS_PATH)
st.set_page_config(page_title="Cat vs Dog Classifier", page_icon="🐶")

st.title("🐱🐶 Cat vs Dog Image Classifier")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    img = image.resize((256,256))
    img = np.array(img, dtype=np.float32) / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)[0][0]

    if prediction > 0.5:
        st.success(f"🐶 Dog ({prediction*100:.2f}% confidence)")
    else:
        st.success(f"🐱 Cat ({(1-prediction)*100:.2f}% confidence)")