from torchvision import datasets, transforms

from torch.utils.data import DataLoader

from config import IMAGE_SIZE, BATCH_SIZE, DATASET_PATH

# Image transformations

transform = transforms.Compose([

transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

transforms.ToTensor(),

])

# Load training dataset

train_dataset = datasets.ImageFolder(root=f"{DATASET_PATH}/train",

transform=transform

)

# Create DataLoader

train_loader = DataLoader(

train_dataset,

batch_size=BATCH_SIZE,

shuffle=True

)

# Test the loader

if __name__ == "__main__":

    print("Classes:", train_dataset.classes)

    print("Number of classes:",len(train_dataset.classes))

    print("Total images:", len(train_dataset))

    images, labels = next(iter(train_loader))

    print("Batch image shape:", images.shape)

    print("Batch labels shape:", labels.shape)