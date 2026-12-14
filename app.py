import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="RecycleVision", page_icon="♻️")

@st.cache_resource
def load_model_and_classes():
    model = tf.keras.models.load_model("models/best_model.keras")
    with open("models/class_names.json") as f:
        class_names = json.load(f)
    return model, class_names

model, class_names = load_model_and_classes()

st.title("♻️ RecycleVision")
st.write("Kachre ki photo upload karo, model batayega ye kis category ka hai.")

uploaded = st.file_uploader("Image upload karo", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    img = image.resize((224, 224))
    arr = np.expand_dims(np.array(img, dtype=np.float32), axis=0)

    probs = model.predict(arr, verbose=0)[0]
    top3 = np.argsort(probs)[::-1][:3]

    best = top3[0]
    st.success(f"Prediction: **{class_names[best].upper()}** ({probs[best]*100:.2f}% confidence)")

    st.subheader("Top 3 predictions")
    for i in top3:
        st.write(f"{class_names[i]}: {probs[i]*100:.2f}%")
        st.progress(float(probs[i]))