
import torch
import torch.nn as nn

from PIL import Image, ImageOps, ImageFilter
from torchvision import transforms


def preprocess_image(image):

    # Convert to grayscale
    image = ImageOps.grayscale(image)

    # Normalize image dimensions while preserving aspect ratio
    image.thumbnail((280, 280), Image.Resampling.LANCZOS)

    # Detect image polarity
    histogram = image.histogram()

    dark_pixels = sum(histogram[:128])
    bright_pixels = sum(histogram[128:])

    if dark_pixels <= bright_pixels:
        image = ImageOps.invert(image)

    # Convert to binary image
    image = image.point(
        lambda p: 255 if p > 30 else 0
    )

    # Find digit or foreground region
    bbox = image.getbbox()

    if bbox is None:
        canvas = Image.new("L", (28, 28), 0)
        return transforms.ToTensor()(canvas)

    image = image.crop(bbox)

    # Apply consistent filtering at normalized scale
    image = image.filter(
        ImageFilter.MaxFilter(21)
    )

    # Fit inside 20 x 20 area
    image.thumbnail(
        (20, 20),
        Image.Resampling.LANCZOS
    )

    # Center on 28 x 28 canvas
    canvas = Image.new(
        "L",
        (28, 28),
        0
    )

    x = (28 - image.width) // 2
    y = (28 - image.height) // 2

    canvas.paste(image, (x, y))

    return transforms.ToTensor()(canvas)


class DigitValidator(nn.Module):

    def __init__(self):

        super().__init__()

        self.conv1 = nn.Conv2d(
            1,
            16,
            kernel_size=3,
            padding=1
        )

        self.conv2 = nn.Conv2d(
            16,
            32,
            kernel_size=3,
            padding=1
        )

        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        self.fc1 = nn.Linear(
            32 * 7 * 7,
            128
        )

        self.dropout = nn.Dropout(0.3)

        self.fc2 = nn.Linear(
            128,
            2
        )

        self.relu = nn.ReLU()

    def forward(self, x):

        x = self.pool(
            self.relu(self.conv1(x))
        )

        x = self.pool(
            self.relu(self.conv2(x))
        )

        x = torch.flatten(
            x,
            start_dim=1
        )

        x = self.relu(
            self.fc1(x)
        )

        x = self.dropout(x)

        x = self.fc2(x)

        return x
