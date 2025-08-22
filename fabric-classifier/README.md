# 🧵 AI Fabric Classifier

This is a Streamlit-based web app that classifies cotton fabric images using a trained MobileNet model.

## Features
- Upload fabric images (JPG/PNG/WebP)
- Predict fabric type and confidence
- Download prediction results (TXT & CSV)
- Trained with Cotton Fabric Image BD dataset

## How to Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deployment
You can deploy this app easily using:
- [Streamlit Cloud](https://share.streamlit.io/)
- [Hugging Face Spaces](https://huggingface.co/spaces)

## Files
- `app.py`: Main Streamlit app
- `mobilenet_cotton_fabric_model.keras`: Pre-trained model
- `class_labels.json`: Fabric class labels
- `class_indices.json`: Fabric class indices
- `Train_AI_Fab.ipynb`: Training notebook
