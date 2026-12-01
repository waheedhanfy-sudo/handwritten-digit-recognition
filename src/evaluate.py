
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.model import DigitCNN


# =====================================================
# 1. SELECT DEVICE
# =====================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nUsing device:", device)


# =====================================================
# 2. LOAD MNIST TEST DATASET
# =====================================================

transform = transforms.ToTensor()

test_dataset = datasets.MNIST(
    root="data",
    train=False,
    download=True,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)

print("\nMNIST test dataset loaded successfully.")
print("Total test images:", len(test_dataset))


# =====================================================
# 3. LOAD TRAINED CNN MODEL
# =====================================================

model = DigitCNN().to(device)

model.load_state_dict(
    torch.load(
        "models/digit_cnn.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

print("\nTrained CNN model loaded successfully.")


# =====================================================
# 4. MAKE PREDICTIONS
# =====================================================

all_predictions = []
all_labels = []
misclassified_images = []

print("\nEvaluating model. Please wait...")

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        predictions_list = predictions.cpu().tolist()
        labels_list = labels.tolist()

        all_predictions.extend(predictions_list)
        all_labels.extend(labels_list)

        # Find incorrectly predicted images
        for i in range(len(labels_list)):

            if predictions_list[i] != labels_list[i]:

                misclassified_images.append(
                    (
                        images[i].cpu().squeeze().numpy(),
                        labels_list[i],
                        predictions_list[i]
                    )
                )


# =====================================================
# 5. CALCULATE PERFORMANCE METRICS
# =====================================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)


# =====================================================
# 6. DISPLAY PERFORMANCE RESULTS
# =====================================================

print("\n" + "=" * 50)
print("       CNN MODEL PERFORMANCE EVALUATION")
print("=" * 50)

print("\nTotal Test Images:", len(all_labels))

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1-Score:  {f1 * 100:.2f}%")


# =====================================================
# 7. CLASSIFICATION REPORT
# =====================================================

print("\n" + "=" * 50)
print("             CLASSIFICATION REPORT")
print("=" * 50)

print(
    classification_report(
        all_labels,
        all_predictions,
        digits=4,
        zero_division=0
    )
)


# =====================================================
# 8. CONFUSION MATRIX
# =====================================================

matrix = confusion_matrix(
    all_labels,
    all_predictions
)

print("\n" + "=" * 50)
print("                CONFUSION MATRIX")
print("=" * 50)

print(matrix)


# =====================================================
# 9. CREATE CONFUSION MATRIX HEATMAP
# =====================================================

fig, ax = plt.subplots(figsize=(11, 8))

heatmap = ax.imshow(
    matrix,
    cmap="Blues"
)

fig.colorbar(
    heatmap,
    ax=ax,
    label="Number of Images"
)

digits = range(10)

ax.set_xticks(digits)
ax.set_yticks(digits)

ax.set_xticklabels(digits)
ax.set_yticklabels(digits)

threshold = matrix.max() / 2

for i in range(10):

    for j in range(10):

        value = matrix[i, j]

        text_color = (
            "white" if value > threshold else "black"
        )

        ax.text(
            j,
            i,
            str(value),
            ha="center",
            va="center",
            color=text_color,
            fontsize=9
        )

ax.set_title(
    "CNN Handwritten Digit Recognition\nConfusion Matrix",
    fontsize=16,
    fontweight="bold",
    pad=15
)

ax.set_xlabel(
    "Predicted Digit",
    fontsize=13,
    fontweight="bold"
)

ax.set_ylabel(
    "Actual Digit",
    fontsize=13,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nConfusion matrix saved as confusion_matrix.png")

plt.show()


# =====================================================
# 10. DISPLAY MISCLASSIFIED IMAGES
# =====================================================

total_wrong = len(misclassified_images)

print("\n" + "=" * 50)
print("          MISCLASSIFIED IMAGE ANALYSIS")
print("=" * 50)

print("Total incorrect predictions:", total_wrong)

print(
    "Total correct predictions:",
    len(all_labels) - total_wrong
)

print("\nDisplaying up to 25 incorrectly predicted images...")


if total_wrong > 0:

    display_count = min(25, total_wrong)

    fig, axes = plt.subplots(
        5,
        5,
        figsize=(12, 12)
    )

    axes = axes.flatten()

    for i in range(25):

        ax = axes[i]

        if i < display_count:

            image, actual, predicted = misclassified_images[i]

            ax.imshow(
                image,
                cmap="gray"
            )

            ax.set_title(
                f"Actual: {actual} | Predicted: {predicted}",
                fontsize=9,
                color="red"
            )

        else:

            ax.axis("off")

        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "Misclassified MNIST Images",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        "misclassified_images.png",
        dpi=300,
        bbox_inches="tight"
    )

    print(
        "\nMisclassified images saved as misclassified_images.png"
    )

    plt.show()

else:

    print("\nNo misclassified images found!")


# =====================================================
# 11. EVALUATION COMPLETED
# =====================================================

print("\n" + "=" * 50)
print("       EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 50)
