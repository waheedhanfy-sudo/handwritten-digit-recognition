
import sys
from io import BytesIO

from PIL import Image

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QPushButton,
    QLabel,
    QVBoxLayout,
    QHBoxLayout
)

from PySide6.QtGui import (
    QPainter,
    QPen,
    QImage
)

from PySide6.QtCore import (
    Qt,
    QPoint,
    QByteArray,
    QBuffer,
    QIODevice
)

from src.predict import predict_digit


# ==========================================
# 1. DRAWING CANVAS
# ==========================================

class DrawingCanvas(QWidget):

    def __init__(self):

        super().__init__()

        self.setFixedSize(280, 280)

        # Create white drawing area
        self.image = QImage(
            280,
            280,
            QImage.Format.Format_RGB32
        )

        self.image.fill(Qt.GlobalColor.white)

        self.last_point = QPoint()

        self.drawing = False

    # Display drawing canvas
    def paintEvent(self, event):

        painter = QPainter(self)

        painter.drawImage(0, 0, self.image)

    # Mouse press event
    def mousePressEvent(self, event):

        if event.button() == Qt.MouseButton.LeftButton:

            self.last_point = event.position().toPoint()

            self.drawing = True

    # Mouse movement event
    def mouseMoveEvent(self, event):

        if self.drawing:

            current_point = event.position().toPoint()

            painter = QPainter(self.image)

            pen = QPen(
                Qt.GlobalColor.black,
                15,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin
            )

            painter.setPen(pen)

            painter.drawLine(
                self.last_point,
                current_point
            )

            painter.end()

            self.last_point = current_point

            self.update()

    # Mouse release event
    def mouseReleaseEvent(self, event):

        if event.button() == Qt.MouseButton.LeftButton:

            self.drawing = False

    # Clear canvas
    def clear_canvas(self):

        self.image.fill(Qt.GlobalColor.white)

        self.update()

    # Convert QImage into PIL Image
    def get_pil_image(self):

        byte_array = QByteArray()

        buffer = QBuffer(byte_array)

        buffer.open(QIODevice.OpenModeFlag.WriteOnly)

        self.image.save(buffer, "PNG")

        buffer.close()

        pil_image = Image.open(
            BytesIO(byte_array.data())
        ).convert("RGB")

        return pil_image


# ==========================================
# 2. MAIN APPLICATION WINDOW
# ==========================================

class DigitRecognitionApp(QMainWindow):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            "AI Handwritten Digit Recognition"
        )

        self.setFixedSize(420, 520)

        # Main widget
        central_widget = QWidget()

        self.setCentralWidget(central_widget)

        # Main layout
        main_layout = QVBoxLayout()

        main_layout.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        main_layout.setSpacing(15)

        central_widget.setLayout(main_layout)

        # Application heading
        self.title = QLabel(
            "AI Digit Recognition"
        )

        self.title.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.title.setStyleSheet(
            "font-size: 24px;"
            "font-weight: bold;"
            "color: #2563eb;"
        )

        main_layout.addWidget(self.title)

        # Instructions
        self.instruction = QLabel(
            "Draw a digit from 0 to 9 below"
        )

        self.instruction.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        main_layout.addWidget(self.instruction)

        # Drawing canvas
        self.canvas = DrawingCanvas()

        self.canvas.setStyleSheet(
            "border: 2px solid #333333;"
        )

        main_layout.addWidget(
            self.canvas,
            alignment=Qt.AlignmentFlag.AlignCenter
        )

        # Buttons layout
        button_layout = QHBoxLayout()

        # Predict button
        self.predict_button = QPushButton(
            "Predict"
        )

        self.predict_button.clicked.connect(
            self.predict
        )

        self.predict_button.setStyleSheet(
            "background-color: #2563eb;"
            "color: white;"
            "padding: 10px;"
            "font-size: 15px;"
            "border-radius: 6px;"
        )

        # Clear button
        self.clear_button = QPushButton(
            "Clear"
        )

        self.clear_button.clicked.connect(
            self.clear
        )

        self.clear_button.setStyleSheet(
            "background-color: #dc2626;"
            "color: white;"
            "padding: 10px;"
            "font-size: 15px;"
            "border-radius: 6px;"
        )

        button_layout.addWidget(
            self.predict_button
        )

        button_layout.addWidget(
            self.clear_button
        )

        main_layout.addLayout(button_layout)

        # Prediction result
        self.result_label = QLabel(
            "Your prediction will appear here"
        )

        self.result_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.result_label.setStyleSheet(
            "font-size: 18px;"
            "font-weight: bold;"
            "color: #16a34a;"
            "padding: 10px;"
        )

        main_layout.addWidget(
            self.result_label
        )

    # ======================================
    # 3. PREDICTION BUTTON FUNCTION
    # ======================================

    def predict(self):

        image = self.canvas.get_pil_image()

        try:

            digit, confidence = predict_digit(image)

            self.result_label.setText(
                f"Predicted Digit: {digit}\n"
                f"Confidence: {confidence:.2f}%"
            )

        except ValueError as error:

            self.result_label.setText(
                str(error)
            )

    # ======================================
    # 4. CLEAR BUTTON FUNCTION
    # ======================================

    def clear(self):

        self.canvas.clear_canvas()

        self.result_label.setText(
            "Your prediction will appear here"
        )


# ==========================================
# 5. RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = DigitRecognitionApp()

    window.show()

    sys.exit(app.exec())
