
import sys
from pathlib import Path

import torch

from PIL import Image, ImageOps, ImageFilter
from torchvision import transforms

from src.model import DigitCNN


# ==========================================
# 1. FIND APPLICATION RESOURCE DIRECTORY
# ==========================================

if getattr(sys, "frozen", False):

    # Running as a PyInstaller application
    BASE_DIR = Path(sys._MEIPASS)

else:

    # Running normally through Python
    BASE_DIR = Path(__file__).resolve().parent.parent


MODEL_PATH = BASE_DIR / "models" / "digit_cnn.pth"


# ==========================================
# 2. SELECT CPU OR GPU
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==========================================
# 3. LOAD TRAINED CNN MODEL
# ==========================================

model = DigitCNN().to(device)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )
)

model.eval()

print("CNN model loaded successfully!")


# ==========================================
# 4. IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image, verbose=False):

    image = ImageOps.grayscale(image)

    histogram = image.histogram()

    dark_pixels = sum(histogram[:128])
    bright_pixels = sum(histogram[128:])

    if dark_pixels > bright_pixels:

        if verbose:
            print("Detected background: BLACK")

    else:

        if verbose:
            print("Detected background: WHITE")

        image = ImageOps.invert(image)

    image = image.point(
        lambda p: 255 if p > 30 else 0
    )

    bbox = image.getbbox()

    if bbox is None:

        raise ValueError(
            "No digit detected in image!"
        )

    image = image.crop(bbox)

    image = image.filter(
        ImageFilter.MaxFilter(21)
    )

    image.thumbnail(
        (20, 20),
        Image.Resampling.LANCZOS
    )

    canvas = Image.new(
        "L",
        (28, 28),
        0
    )

    x = (28 - image.width) // 2
    y = (28 - image.height) // 2

    canvas.paste(
        image,
        (x, y)
    )

    tensor = transforms.ToTensor()(canvas)

    return tensor.unsqueeze(0).to(device)


# ==========================================
# 5. PREDICT DIGIT AND ALL PROBABILITIES
# ==========================================

def predict_probabilities(image):

    tensor = preprocess_image(image)

    with torch.no_grad():

        outputs = model(tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        all_probabilities = (
            probabilities[0].cpu().tolist()
        )

        all_probabilities = [
            probability * 100
            for probability in all_probabilities
        ]

        confidence, predicted = torch.max(
            probabilities,
            dim=1
        )

    return (
        predicted.item(),
        confidence.item() * 100,
        all_probabilities
    )


# ==========================================
# 6. ORIGINAL PREDICTION FUNCTION
# ==========================================

def predict_digit(image):

    digit, confidence, _ = predict_probabilities(image)

    return digit, confidence


# ==========================================
# 7. TEST PREDICTION ENGINE
# ==========================================

if __name__ == "__main__":

    image_path = BASE_DIR / "test_images" / "digit.png"

    image = Image.open(image_path)

    try:

        digit, confidence, probabilities = (
            predict_probabilities(image)
        )

        print("\n===== PREDICTION RESULTS =====")

        print("Predicted Digit:", digit)

        print(f"Confidence: {confidence:.2f}%")

        print("\n===== ALL DIGIT PROBABILITIES =====")

        for i, probability in enumerate(probabilities):

            print(
                f"Digit {i}: {probability:.2f}%"
            )

        print("\nPrediction engine loaded successfully!")

    except Exception as error:

        print("\nPREDICTION ERROR:")
        print(error)
