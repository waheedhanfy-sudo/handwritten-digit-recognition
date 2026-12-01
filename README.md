# Handwritten Digit Recognition

A deep learning desktop application that recognizes handwritten digits (0–9) using a Convolutional Neural Network (CNN) built with PyTorch.

The application provides a graphical interface for drawing or uploading handwritten digit images, predicting digits, and reviewing prediction history.

## Features

- **Handwritten Digit Recognition:** Recognizes digits from 0 to 9.
- **Deep Learning Model:** Uses a custom Convolutional Neural Network (CNN).
- **Image Upload:** Upload handwritten digit images for prediction.
- **Drawing Interface:** Draw digits directly inside the application.
- **Prediction Confidence:** Displays prediction confidence.
- **Digit Validation:** Includes additional validation to help distinguish digit images from non-digit images.
- **Prediction History:** Stores prediction records using SQLite.
- **CSV Export:** Export prediction history for further analysis.
- **Desktop GUI:** Built with PySide6.
- **Standalone Application:** Packaged as a Windows executable using PyInstaller.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning and CNN |
| TorchVision | Image transformations |
| NumPy | Numerical operations |
| Pillow | Image processing |
| PySide6 | Desktop graphical interface |
| SQLite | Prediction history database |
| Matplotlib | Data visualization |
| Scikit-learn | Model evaluation |
| PyInstaller | Application packaging |

## Project Structure

```text
AI_Digit_Recognition/
│
├── app.py
├── main.py
├── DigitRecognition.spec
├── requirements.txt
├── README.md
│
├── models/
│   └── digit_cnn.pth
│
├── screenshots/
│   ├── main-window.png
│   ├── digit-prediction.png
│   └── prediction-history.png
│
└── src/
    ├── dataset.py
    ├── digit_validator.py
    ├── evaluate.py
    ├── gui.py
    ├── model.py
    ├── predict.py
    ├── train.py
    └── train_digit_validator.py
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/waheedhanfy-sudo/handwritten-digit-recognition.git
```

### 2. Navigate to the project directory

```bash
cd handwritten-digit-recognition
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Run the Application

Start the desktop application using:

```bash
python app.py
```

The graphical application will open, allowing you to draw or upload handwritten digits and perform predictions.

## Trained Model

The trained CNN model is included in:

```text
models/digit_cnn.pth
```

The application loads this model to perform digit recognition.

## Application Screenshots

### 1. Main Application Window

![Main Application Window](screenshots/main-window.png)

### 2. Digit Prediction

![Digit Prediction](screenshots/digit-prediction.png)

### 3. Prediction History

![Prediction History](screenshots/prediction-history.png)

## Future Improvements

- Improve recognition accuracy.
- Expand model evaluation and testing.
- Enhance the graphical user interface.
- Add further model validation and performance analysis.

## Author

**Waheed Alam**

Computer Science | Machine Learning | Deep Learning | Python

## Repository

[GitHub: Handwritten Digit Recognition](https://github.com/waheedhanfy-sudo/handwritten-digit-recognition)