import streamlit as st
from PIL import Image
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import load_model
import numpy as np
import os

# -----------------------------
# Load the trained model safely
# -----------------------------
@st.cache_resource
def load_trained_model():
    model_path = os.path.join("models", "BC.h5")
    try:
        # Normal loading (ignore training config)
        model = load_model(model_path, compile=False)
        print("✅ Model loaded successfully with standard loader")
    except Exception as e:
        print("⚠️ Standard load_model failed:", e)
        try:
            # Legacy loader for compatibility
            from keras.saving.legacy.save import load_model as legacy_load_model
            model = legacy_load_model(model_path, compile=False)
            print("✅ Model loaded successfully with legacy loader")
        except Exception as e2:
            print("❌ Both loaders failed:", e2)
            raise e2
    return model


model = load_trained_model()

# -----------------------------
# Label dictionary
# -----------------------------
lab = {
    0: 'ABBOTTS BABBLER', 1: 'ABBOTTS BOOBY', 2: 'ABYSSINIAN GROUND HORNBILL',
    3: 'AFRICAN CROWNED CRANE', 4: 'AFRICAN EMERALD CUCKOO', 5: 'AFRICAN FIREFINCH',
    6: 'AFRICAN OYSTER CATCHER', 7: 'AFRICAN PIED HORNBILL', 8: 'AFRICAN PYGMY GOOSE',
    9: 'ALBATROSS', 10: 'ALBERTS TOWHEE', 11: 'ALEXANDRINE PARAKEET',
    12: 'ALPINE CHOUGH', 13: 'ALTAMIRA YELLOWTHROAT', 14: 'AMERICAN AVOCET',
    15: 'AMERICAN BITTERN', 16: 'AMERICAN COOT', 17: 'AMERICAN FLAMINGO',
    18: 'AMERICAN GOLDFINCH', 19: 'AMERICAN KESTREL'
}

# -----------------------------
# Image preprocessing
# -----------------------------
def processed_img(img_path):
    img = load_img(img_path, target_size=(224, 224))  # resize
    img = img_to_array(img)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    preds = model.predict(img)
    y_class = np.argmax(preds, axis=1)[0]
    res = lab[y_class]
    confidence = float(np.max(preds)) * 100  # top confidence %

    return res, confidence

# -----------------------------
# Streamlit UI
# -----------------------------
def run():
    st.title("🐦 Bird Species Classification")
    st.markdown(
        "<h4 style='color: #d73b5c;'>Classify an image into one of 20 bird species</h4>",
        unsafe_allow_html=True
    )

    img_file = st.file_uploader("Upload an image of a bird", type=["jpg", "png", "jpeg"])

    if img_file is not None:
        # Show uploaded image
        st.image(img_file, caption="Uploaded Image", width="content")

        # Save temporarily
        save_dir = "upload_images"
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, img_file.name)

        with open(save_path, "wb") as f:
            f.write(img_file.getbuffer())

        # Prediction button
        if st.button("Predict"):
            result, conf = processed_img(save_path)
            st.success(f"✅ Predicted Bird: **{result}** ({conf:.2f}% confidence)")


if __name__ == "__main__":
    run()