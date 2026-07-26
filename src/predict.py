import torch
from torchvision import transforms
from PIL import Image

from model import SignLanguageCNN
from config import IMAGE_SIZE, MODEL_SAVE_PATH

# Class labels
classes = [
    'A','B','C','D','E','F','G','H','I','J','K',
    'L','M','N','O','P','Q','R','S','T','U','V',
    'W','X','Y','Z','del','nothing','space'
]

# Load model
model = SignLanguageCNN()
model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location="cpu"))
model.eval()

# Image transform
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])

# Image path
image_path = "A_test.jpg"

# Load image
image = Image.open(image_path).convert("RGB")
image = transform(image)
image = image.unsqueeze(0)

# Prediction
with torch.no_grad():
    output = model(image)
    prediction = torch.argmax(output, dim=1).item()

print(f"Predicted Sign: {classes[prediction]}")