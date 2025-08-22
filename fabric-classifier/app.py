import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import io
import json
import pandas as pd   # for CSV export

# -------------------- STREAMLIT CONFIG --------------------
st.set_page_config(page_title="AI Fabric Classifier", layout="centered")

# -------------------- LOAD MODEL & LABELS --------------------
@st.cache_resource
def load_trained_model():
    model = load_model("cnn_cotton_fabric_model.keras", compile=False)
    return model

@st.cache_data
def load_labels():
    with open("class_labels.json", "r") as f:
        return json.load(f)

model = load_trained_model()
class_labels = load_labels()

# -------------------- MAIN APP --------------------
st.title("🧵 AI Fabric Classifier")
st.markdown("### Advanced fabric recognition powered by Machine Learning")

uploaded_file = st.file_uploader(
    "📤 Upload a fabric image (JPG/PNG/WebP up to 5MB)",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
    # Load and display image
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="📸 Uploaded Fabric Image", use_column_width=False)
    img_resized = img.resize((400, 400))


    # Preprocess image
    img = img.resize((224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = x / 255.0  # normalize

    # Prediction
    pred = model.predict(x)
    pred_class_idx = np.argmax(pred)
    pred_class_label = class_labels[pred_class_idx]
    confidence = float(np.max(pred)) * 100

    # Display results
    st.success(f"✅ Predicted Fabric Type: **{pred_class_label}**")
    st.info(f"Confidence: **{confidence:.2f}%**")
    st.progress(int(confidence))

    # ✅ Download result as TXT
    result_text = f"AI Fabric Classifier Result\n\nPredicted Fabric Type: {pred_class_label}\nConfidence: {confidence:.2f}%"
    result_bytes = io.BytesIO(result_text.encode("utf-8"))
    st.download_button(
        label="📥 Download Result (TXT)",
        data=result_bytes,
        file_name="fabric_prediction.txt",
        mime="text/plain"
    )

    # ✅ Download result as CSV
    df = pd.DataFrame(
        {"File Name": [uploaded_file.name], "Predicted Class": [pred_class_label], "Confidence %": [confidence]}
    )
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📊 Download Result (CSV)",
        data=csv_bytes,
        file_name="fabric_prediction.csv",
        mime="text/csv"
    )

# -------------------- SIDEBAR --------------------
st.sidebar.header("ℹ️ About the App")
st.sidebar.write(
    """
    This AI-powered tool classifies **cotton fabric images** into predefined categories.  
    Upload an image, and the trained deep learning model will predict its type.  

    ### How to Use:
    1. Upload a fabric image (JPG/PNG/WebP).  
    2. Wait for the model to analyze.  
    3. View the predicted fabric type and confidence.  
    4. Download the result as **TXT** or **CSV**.  

    ### Dataset Info:
    📂 Trained on **Cotton Fabric Image BD** dataset  
    🎯 Multiple fabric Cotton classes  

    ---
    🔬 **AI-Powered** · ⚡ Fast Analysis · 🎯 High Accuracy
    """
)