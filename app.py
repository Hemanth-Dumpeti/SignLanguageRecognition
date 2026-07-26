import streamlit as st
import torch
from torchvision import transforms
from PIL import Image

from src.model import SignLanguageCNN
from src.config import IMAGE_SIZE, MODEL_SAVE_PATH

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Sign Language Recognition",
    page_icon="🤟",
    layout="centered"
)

st.title("🤟 Sign Language Recognition")
st.write("Upload an ASL hand sign image to get the prediction.")

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("About")

st.sidebar.info("""
**AI Sign Language Recognition**

Model: CNN

Framework: PyTorch

Developer: Hemanth
""")

# -----------------------------
# Class Names
# -----------------------------
classes = [
    'A','B','C','D','E','F','G','H','I','J',
    'K','L','M','N','O','P','Q','R','S','T',
    'U','V','W','X','Y','Z',
    'del','nothing','space'
]

# -----------------------------
# Load Model
# -----------------------------
@st.cache_resource
def load_model():
    model = SignLanguageCNN()
    model.load_state_dict(
        torch.load(
            MODEL_SAVE_PATH,
            map_location=torch.device("cpu")
        )
    )
    model.eval()
    return model

model = load_model()

# -----------------------------
# Image Transform
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])

# -----------------------------
# Upload Image
# -----------------------------
uploaded_file = st.file_uploader(
    "Choose an Image",
    type=["jpg", "jpeg", "png"]
)

# -----------------------------
# Prediction
# -----------------------------
if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    image_tensor = transform(image)
    image_tensor = image_tensor.unsqueeze(0)

    with torch.no_grad():
        outputs = model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, prediction = torch.max(
            probabilities,
            dim=1
        )

        top_prob, top_class = torch.topk(
            probabilities,
            k=3
        )

    st.success(
        f"Prediction: {classes[prediction.item()]}"
    )

    st.info(
        f"Confidence: {confidence.item()*100:.2f}%"
    )

    st.subheader("Top 3 Predictions")

    for i in range(3):
        st.write(
            f"{classes[top_class[0][i].item()]} : "
            f"{top_prob[0][i].item()*100:.2f}%"
        )