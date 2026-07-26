import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms

from torch.utils.data import DataLoader, random_split, Subset

from model import SignLanguageCNN
from config import *

# ----------------------------------
# Device
# ----------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using Device:", device)

# ----------------------------------
# Transform
# ----------------------------------

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])

# ----------------------------------
# Load Dataset
# ----------------------------------

dataset = datasets.ImageFolder(
    root=f"{DATASET_PATH}/train",
    transform=transform
)

print("Original Dataset Size:", len(dataset))

# ----------------------------------
# Use only first 10,000 images
# ----------------------------------

subset_size = 87000

dataset = Subset(dataset, range(subset_size))

print("Subset Size:", len(dataset))

# ----------------------------------
# Train Validation Split
# ----------------------------------

train_size = int(0.8 * len(dataset))
valid_size = len(dataset) - train_size

train_dataset, valid_dataset = random_split(
    dataset,
    [train_size, valid_size]
)

# ----------------------------------
# DataLoader
# ----------------------------------

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE
)

# ----------------------------------
# Model
# ----------------------------------

model = SignLanguageCNN().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# ----------------------------------
# Training
# ----------------------------------

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0

    correct = 0

    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total

    print(
        f"Epoch {epoch+1}/{EPOCHS} | "
        f"Loss: {running_loss/len(train_loader):.4f} | "
        f"Accuracy: {accuracy:.2f}%"
    )

# ----------------------------------
# Save Model
# ----------------------------------

torch.save(
    model.state_dict(),
    MODEL_SAVE_PATH
)

print("\nModel Saved Successfully!")