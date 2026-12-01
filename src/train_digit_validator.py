
import os
import random

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader, random_split

from torchvision import datasets
from torchvision import transforms

from PIL import Image, ImageOps, ImageFilter


# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42

SAMPLES_PER_CLASS = 15000

BATCH_SIZE = 128

EPOCHS = 8

LEARNING_RATE = 0.0005

MODEL_PATH = "models/digit_validator.pth"

DATA_PATH = "data"

PHOTO_FOLDER = "non_digit_images"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Using device:", device)


# ==========================================
# 2. IMAGE PREPROCESSING
# ==========================================

from src.digit_validator import (
    DigitValidator,
    preprocess_image
)


# ==========================================
# 3. LOAD REAL PHOTOGRAPHS
# ==========================================

def load_real_photographs():

    images = []

    supported_formats = (
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp"
    )

    if not os.path.isdir(PHOTO_FOLDER):

        print(
            "Warning: non_digit_images folder not found."
        )

        return images

    filenames = sorted([
        filename
        for filename in os.listdir(PHOTO_FOLDER)
        if filename.lower().endswith(supported_formats)
    ])

    for filename in filenames:

        path = os.path.join(
            PHOTO_FOLDER,
            filename
        )

        try:

            image = Image.open(path).convert("RGB")

            images.append(image)

            print("Loaded photograph:", filename)

        except Exception as error:

            print(
                f"Could not load {filename}: {error}"
            )

    return images


# ==========================================
# 4. AUGMENTATION
# ==========================================

photo_augmentation = transforms.Compose([

    transforms.RandomRotation(
        degrees=20,
        fill=0
    ),

    transforms.RandomAffine(
        degrees=0,
        translate=(0.10, 0.10),
        scale=(0.80, 1.20),
        fill=0
    ),

])


# ==========================================
# 5. DATASET
# ==========================================

class DigitValidatorDataset(Dataset):

    def __init__(
        self,
        mnist_dataset,
        cifar_dataset,
        real_photos
    ):

        self.images = []
        self.labels = []

        print("\nPreparing MNIST digits...")

        generator = torch.Generator().manual_seed(SEED)

        mnist_indices = torch.randperm(
            len(mnist_dataset),
            generator=generator
        )[:SAMPLES_PER_CLASS]

        for count, index in enumerate(mnist_indices):

            image, _ = mnist_dataset[int(index)]

            self.images.append(
                preprocess_image(image)
            )

            # Class 1 = handwritten digit
            self.labels.append(1)

            if (count + 1) % 3000 == 0:

                print(
                    f"MNIST processed: {count + 1}"
                )

        print("\nPreparing CIFAR-10 images...")

        cifar_indices = torch.randperm(
            len(cifar_dataset),
            generator=torch.Generator().manual_seed(SEED)
        )[:SAMPLES_PER_CLASS]

        for count, index in enumerate(cifar_indices):

            image, _ = cifar_dataset[int(index)]

            self.images.append(
                preprocess_image(image)
            )

            # Class 0 = natural image
            self.labels.append(0)

            if (count + 1) % 3000 == 0:

                print(
                    f"CIFAR-10 processed: {count + 1}"
                )

        print("\nPreparing your real photographs...")

        if real_photos:

            # Repeat the photographs with different
            # transformations to provide variety.

            for photo_index, photo in enumerate(real_photos):

                for variation in range(300):

                    transformed = photo_augmentation(
                        photo
                    )

                    tensor = preprocess_image(
                        transformed
                    )

                    self.images.append(tensor)

                    self.labels.append(0)

                print(
                    f"Photograph augmented: {photo_index + 1}"
                )

        else:

            print(
                "No additional photographs were loaded."
            )

        self.images = torch.stack(
            self.images
        )

        self.labels = torch.tensor(
            self.labels,
            dtype=torch.long
        )

        print("\nDataset preparation completed.")

        print(
            "Total images:",
            len(self.images)
        )

        print(
            "Handwritten digits:",
            int((self.labels == 1).sum())
        )

        print(
            "Natural images:",
            int((self.labels == 0).sum())
        )

    def __len__(self):

        return len(self.labels)

    def __getitem__(self, index):

        return (
            self.images[index],
            self.labels[index]
        )


# ==========================================
# 6. LOAD DATASETS
# ==========================================

print("\nDownloading/loading MNIST...")

mnist_dataset = datasets.MNIST(
    root=DATA_PATH,
    train=True,
    download=True
)

print("\nDownloading/loading CIFAR-10...")

cifar_dataset = datasets.CIFAR10(
    root=DATA_PATH,
    train=True,
    download=True
)

real_photos = load_real_photographs()


# ==========================================
# 7. PREPARE TRAINING DATA
# ==========================================

dataset = DigitValidatorDataset(
    mnist_dataset,
    cifar_dataset,
    real_photos
)

train_size = int(
    len(dataset) * 0.80
)

validation_size = (
    len(dataset) - train_size
)

train_dataset, validation_dataset = random_split(
    dataset,
    [train_size, validation_size],
    generator=torch.Generator().manual_seed(SEED)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("\nTraining samples:", len(train_dataset))

print(
    "Validation samples:",
    len(validation_dataset)
)


# ==========================================
# 8. INITIALIZE MODEL
# ==========================================

model = DigitValidator().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==========================================
# 9. TRAINING
# ==========================================

print("\n========================================")
print(" IMPROVED DIGIT VALIDATOR TRAINING")
print("========================================")

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0

    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(
            outputs,
            dim=1
        )

        total += labels.size(0)

        correct += (
            predicted == labels
        ).sum().item()

    training_accuracy = (
        100 * correct / total
    )

    average_loss = (
        running_loss / len(train_loader)
    )

    # --------------------------------------
    # VALIDATION
    # --------------------------------------

    model.eval()

    validation_correct = 0
    validation_total = 0

    with torch.no_grad():

        for images, labels in validation_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _, predicted = torch.max(
                outputs,
                dim=1
            )

            validation_total += labels.size(0)

            validation_correct += (
                predicted == labels
            ).sum().item()

    validation_accuracy = (
        100 * validation_correct / validation_total
    )

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

    print(
        f"Training Loss: {average_loss:.4f}"
    )

    print(
        f"Training Accuracy: {training_accuracy:.2f}%"
    )

    print(
        f"Validation Accuracy: {validation_accuracy:.2f}%"
    )


# ==========================================
# 10. SAVE MODEL
# ==========================================

os.makedirs(
    "models",
    exist_ok=True
)

torch.save(
    model.state_dict(),
    MODEL_PATH
)

print("\n========================================")
print(" IMPROVED TRAINING COMPLETED")
print("========================================")

print("Model saved at:", MODEL_PATH)

print("Class 0: Natural image")

print("Class 1: Handwritten digit")
