
import torch
import torch.nn as nn
import torch.optim as optim

from src.model import DigitCNN
from src.dataset import get_data_loaders


def train_model(epochs=5):

    # Select CPU or GPU
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    # Load datasets
    train_loader, test_loader = get_data_loaders()

    # Initialize CNN
    model = DigitCNN().to(device)

    # Loss function
    criterion = nn.CrossEntropyLoss()

    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001
    )

    # Training loop
    for epoch in range(epochs):

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            # Clear previous gradients
            optimizer.zero_grad()

            # Forward propagation
            outputs = model(images)

            # Calculate loss
            loss = criterion(outputs, labels)

            # Backpropagation
            loss.backward()

            # Update weights
            optimizer.step()

            running_loss += loss.item()

            # Calculate training accuracy
            predictions = outputs.argmax(dim=1)

            total += labels.size(0)
            correct += (predictions == labels).sum().item()

        epoch_loss = running_loss / len(train_loader)
        accuracy = 100 * correct / total

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Loss: {epoch_loss:.4f} "
            f"Accuracy: {accuracy:.2f}%"
        )

    
    # =====================================
    # TESTING / MODEL EVALUATION
    # =====================================

    model.eval()

    test_correct = 0
    test_total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            test_total += labels.size(0)

            test_correct += (
                predictions == labels
            ).sum().item()

    test_accuracy = 100 * test_correct / test_total

    print("\n===== TEST RESULTS =====")
    print(f"Testing Accuracy: {test_accuracy:.2f}%")

    # Save trained model
    torch.save(model.state_dict(), "models/digit_cnn.pth")

    print("\nModel saved successfully!")

    return model


if __name__ == "__main__":
    train_model()
