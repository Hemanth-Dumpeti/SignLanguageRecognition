import cv2
import torch
from torchvision import transforms
from PIL import Image

from model import SignLanguageCNN
from config import IMAGE_SIZE, MODEL_SAVE_PATH

# -------------------------------
# Class Names
# -------------------------------

classes = [
    'A','B','C','D','E','F','G','H','I','J','K',
    'L','M','N','O','P','Q','R','S','T','U','V',
    'W','X','Y','Z','del','nothing','space'
]

# -------------------------------
# Load Model
# -------------------------------

model = SignLanguageCNN()
model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location="cpu"))
model.eval()

# -------------------------------
# Image Transform
# -------------------------------

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])

# -------------------------------
# Open Webcam
# -------------------------------

cap = cv2.VideoCapture(0)

print("Press 'q' to quit")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Draw ROI (Region of Interest)
    x1, y1 = 100, 100
    x2, y2 = 350, 350

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

    roi = frame[y1:y2, x1:x2]

    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)

    image = Image.fromarray(rgb)

    image = transform(image)

    image = image.unsqueeze(0)

    with torch.no_grad():

        output = model(image)

        pred = torch.argmax(output, 1).item()

    label = classes[pred]

    cv2.putText(
        frame,
        f"Prediction: {label}",
        (20,50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.imshow("Sign Language Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()

cv2.destroyAllWindows()