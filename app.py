import sys
import os
import sqlite3
import csv

from datetime import datetime

from PySide6.QtCore import Qt, QPoint, QRectF
from PySide6.QtGui import (
    QImage,
    QPainter,
    QPen,
    QColor,
    QPixmap,
    QFont,
    QBrush
)

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QFrame,
    QProgressBar,
    QSizePolicy,
    QDialog,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QMessageBox,
    QFileDialog,
    QScrollArea
)

from PIL import Image, ImageOps

from src.predict import predict_probabilities


# =========================================================
# APPLICATION COLORS
# =========================================================

BACKGROUND = "#F3F6FB"
WHITE = "#FFFFFF"
BLUE = "#2563EB"
RED = "#DC2626"
GREEN = "#059669"
PURPLE = "#7C3AED"
TEXT = "#172554"
MUTED = "#64748B"
BORDER = "#DCE4F0"


# =========================================================
# DATABASE AND IMAGE STORAGE
# =========================================================

DATABASE_FOLDER = "history"

DATABASE_PATH = os.path.join(
    DATABASE_FOLDER,
    "prediction_history.db"
)

IMAGE_FOLDER = os.path.join(
    DATABASE_FOLDER,
    "images"
)


def initialize_database():

    os.makedirs(IMAGE_FOLDER, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                predicted_digit INTEGER NOT NULL,
                confidence REAL NOT NULL,
                image_path TEXT NOT NULL,
                prediction_time TEXT NOT NULL
            )
        """)

        connection.commit()

    finally:
        connection.close()


def save_prediction(digit, confidence, image):

    timestamp = datetime.now()

    filename = timestamp.strftime(
        "%Y%m%d_%H%M%S_%f"
    ) + ".png"

    image_path = os.path.join(
        IMAGE_FOLDER,
        filename
    )

    if not image.save(image_path, "PNG"):
        raise IOError("Could not save prediction image.")

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO predictions (
                predicted_digit,
                confidence,
                image_path,
                prediction_time
            )
            VALUES (?, ?, ?, ?)
        """, (
            digit,
            confidence,
            image_path,
            timestamp.strftime("%Y-%m-%d %H:%M:%S")
        ))

        connection.commit()

    except Exception:
        connection.rollback()

        if os.path.isfile(image_path):
            try:
                os.remove(image_path)
            except OSError:
                pass

        raise

    finally:
        connection.close()


# =========================================================
# DRAWING AND IMAGE CANVAS
# =========================================================

class DrawingCanvas(QWidget):

    def __init__(self):

        super().__init__()

        self.setFixedSize(280, 280)

        self.image = QImage(
            280,
            280,
            QImage.Format.Format_RGB32
        )

        self.image.fill(QColor("black"))

        self.last_point = QPoint()
        self.drawing = False
        self.is_uploaded = False
        self.uploaded_pil_image = None

        self.setStyleSheet("""
            border: 2px solid #CBD5E1;
            border-radius: 12px;
            background-color: black;
        """)

    def mousePressEvent(self, event):

        if event.button() == Qt.MouseButton.LeftButton:

            if self.is_uploaded:
                self.clear_canvas()

            self.last_point = event.position().toPoint()
            self.drawing = True

            # Draw a small dot even when the user only clicks once.
            painter = QPainter(self.image)

            pen = QPen(
                QColor("white"),
                16,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin
            )

            painter.setPen(pen)
            painter.drawPoint(self.last_point)
            painter.end()

            self.update()

    def mouseMoveEvent(self, event):

        if self.drawing:

            painter = QPainter(self.image)

            pen = QPen(
                QColor("white"),
                16,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin
            )

            painter.setPen(pen)

            current_point = event.position().toPoint()

            painter.drawLine(
                self.last_point,
                current_point
            )

            painter.end()

            self.last_point = current_point
            self.update()

    def mouseReleaseEvent(self, event):

        if event.button() == Qt.MouseButton.LeftButton:
            self.drawing = False

    def paintEvent(self, event):

        painter = QPainter(self)
        painter.drawImage(0, 0, self.image)
        painter.end()

    def clear_canvas(self):

        self.image.fill(QColor("black"))

        self.is_uploaded = False
        self.uploaded_pil_image = None

        self.update()

    def has_drawing(self):

        # An uploaded image is treated as input.
        if self.is_uploaded:
            return True

        # The drawing canvas is black. Any non-black pixel
        # means that the user has drawn something.
        for y in range(self.image.height()):
            for x in range(self.image.width()):

                if self.image.pixelColor(x, y) != QColor("black"):
                    return True

        return False

    def load_uploaded_image(self, file_path):

        try:
            with Image.open(file_path) as source:
                source.load()
                original_pil_image = source.convert("RGB")

        except Exception as error:
            raise ValueError(
                f"The selected image could not be opened: {error}"
            )

        uploaded = QImage(file_path)

        if uploaded.isNull():
            raise ValueError(
                "The selected image could not be opened."
            )

        uploaded = uploaded.convertToFormat(
            QImage.Format.Format_RGB32
        )

        canvas = QImage(
            280,
            280,
            QImage.Format.Format_RGB32
        )

        canvas.fill(QColor("white"))

        scaled_image = uploaded.scaled(
            276,
            276,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )

        x = (280 - scaled_image.width()) // 2
        y = (280 - scaled_image.height()) // 2

        painter = QPainter(canvas)

        painter.drawImage(
            x,
            y,
            scaled_image
        )

        painter.end()

        self.image = canvas
        self.uploaded_pil_image = original_pil_image
        self.is_uploaded = True

        self.update()

    def get_pil_image(self):

        if self.is_uploaded:

            if self.uploaded_pil_image is None:
                raise ValueError(
                    "Original uploaded image is unavailable."
                )

            return self.uploaded_pil_image.copy()

        converted = self.image.convertToFormat(
            QImage.Format.Format_RGBA8888
        )

        pointer = converted.constBits()
        image_bytes = pointer.tobytes()

        pil_image = Image.frombytes(
            "RGBA",
            (converted.width(), converted.height()),
            image_bytes
        ).convert("RGB")

        pil_image = ImageOps.invert(pil_image)

        return pil_image


# =========================================================
# DASHBOARD BAR CHART
# =========================================================

class PredictionChart(QWidget):

    def __init__(self):

        super().__init__()

        self.counts = [0] * 10

        self.setMinimumHeight(135)

        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding
        )

    def set_data(self, counts):

        self.counts = counts
        self.update()

    def paintEvent(self, event):

        painter = QPainter(self)

        painter.setRenderHint(
            QPainter.RenderHint.Antialiasing
        )

        width = self.width()
        height = self.height()

        painter.fillRect(
            self.rect(),
            QColor(WHITE)
        )

        left = 48
        right = 18
        top = 18
        bottom = 35

        chart_width = width - left - right
        chart_height = height - top - bottom

        if chart_width <= 0 or chart_height <= 0:
            painter.end()
            return

        maximum = max(self.counts) if self.counts else 0
        maximum = max(1, maximum)

        scale_max = max(
            5,
            ((maximum + 4) // 5) * 5
        )

        painter.setFont(QFont("Arial", 9))

        for i in range(5):

            value = scale_max - (
                scale_max * i / 4
            )

            y = top + (
                chart_height * i / 4
            )

            painter.setPen(
                QPen(QColor("#E2E8F0"), 1)
            )

            painter.drawLine(
                left,
                int(y),
                width - right,
                int(y)
            )

            painter.setPen(QColor(MUTED))

            painter.drawText(
                QRectF(0, y - 9, left - 8, 18),
                Qt.AlignmentFlag.AlignRight |
                Qt.AlignmentFlag.AlignVCenter,
                str(int(round(value)))
            )

        slot_width = chart_width / 10
        bar_width = slot_width * 0.56

        for digit in range(10):

            count = self.counts[digit]

            bar_height = (
                count / scale_max
            ) * chart_height

            x = (
                left
                + digit * slot_width
                + (slot_width - bar_width) / 2
            )

            y = (
                top
                + chart_height
                - bar_height
            )

            color = QColor(BLUE)

            if count == maximum and count > 0:
                color = QColor(GREEN)

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(color))

            painter.drawRoundedRect(
                QRectF(
                    x,
                    y,
                    bar_width,
                    max(0, bar_height)
                ),
                5,
                5
            )

            if count > 0:

                painter.setPen(QColor(TEXT))

                painter.setFont(
                    QFont("Arial", 9, QFont.Weight.Bold)
                )

                painter.drawText(
                    QRectF(
                        x - 10,
                        max(0, y - 21),
                        bar_width + 20,
                        18
                    ),
                    Qt.AlignmentFlag.AlignCenter,
                    str(count)
                )

            painter.setFont(
                QFont("Arial", 10, QFont.Weight.Bold)
            )

            painter.setPen(QColor(TEXT))

            painter.drawText(
                QRectF(
                    left + digit * slot_width,
                    top + chart_height + 7,
                    slot_width,
                    22
                ),
                Qt.AlignmentFlag.AlignCenter,
                str(digit)
            )

        painter.setPen(
            QPen(QColor(BORDER), 1)
        )

        painter.drawLine(
            left,
            top + chart_height,
            width - right,
            top + chart_height
        )

        painter.end()


# =========================================================
# DASHBOARD WINDOW
# =========================================================

class DashboardDialog(QDialog):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            "AI Recognition Analytics Dashboard"
        )

        screen = QApplication.primaryScreen()

        if screen is not None:

            available = screen.availableGeometry()

            window_width = min(
                1100,
                available.width() - 60
            )

            window_height = min(
                760,
                available.height() - 80
            )

            self.resize(
                max(700, window_width),
                max(450, window_height)
            )

        else:
            self.resize(1000, 650)

        self.setMinimumSize(650, 400)

        self.setStyleSheet(
            f"background-color: {BACKGROUND};"
        )

        self.setup_ui()
        self.load_dashboard()

    def setup_ui(self):

        main_layout = QVBoxLayout(self)

        main_layout.setContentsMargins(
            10, 8, 10, 8
        )

        main_layout.setSpacing(6)

        scroll_area = QScrollArea()

        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)

        scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        scroll_area.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        scroll_area.setStyleSheet("""
            QScrollArea {
                background-color: #F3F6FB;
                border: none;
            }

            QScrollBar:vertical {
                background: #E2E8F0;
                width: 12px;
                margin: 2px;
                border-radius: 5px;
            }

            QScrollBar::handle:vertical {
                background: #94A3B8;
                min-height: 30px;
                border-radius: 5px;
            }

            QScrollBar::handle:vertical:hover {
                background: #64748B;
            }

            QScrollBar::add-line:vertical,
            QScrollBar::sub-line:vertical {
                height: 0px;
            }
        """)

        scroll_content = QWidget()
        content_layout = QVBoxLayout(scroll_content)

        content_layout.setContentsMargins(
            4, 4, 4, 8
        )

        content_layout.setSpacing(7)

        header = QLabel(
            "AI Analytics Dashboard"
        )

        header.setAlignment(Qt.AlignmentFlag.AlignCenter)

        header.setStyleSheet("""
            font-size: 22px;
            font-weight: bold;
            color: #1E3A8A;
        """)

        subtitle = QLabel(
            "Insights and statistics from your digit recognition model"
        )

        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)

        subtitle.setStyleSheet("""
            font-size: 12px;
            color: #64748B;
        """)

        content_layout.addWidget(header)
        content_layout.addWidget(subtitle)

        stats_layout = QGridLayout()
        stats_layout.setSpacing(9)

        self.total_value = self.create_stat_card(
            stats_layout, 0, 0,
            "TOTAL PREDICTIONS", "0", BLUE
        )

        self.average_value = self.create_stat_card(
            stats_layout, 0, 1,
            "AVERAGE CONFIDENCE", "0.00%", GREEN
        )

        self.most_value = self.create_stat_card(
            stats_layout, 0, 2,
            "MOST PREDICTED DIGIT", "--", PURPLE
        )

        self.unique_value = self.create_stat_card(
            stats_layout, 0, 3,
            "UNIQUE DIGITS", "0 / 10", "#D97706"
        )

        content_layout.addLayout(stats_layout)

        chart_card = QFrame()

        chart_card.setStyleSheet("""
            QFrame {
                background-color: white;
                border: 1px solid #DCE4F0;
                border-radius: 12px;
            }
        """)

        chart_layout = QVBoxLayout(chart_card)

        chart_layout.setContentsMargins(
            12, 7, 12, 7
        )

        chart_layout.setSpacing(3)

        chart_title = QLabel(
            "Digit Prediction Distribution"
        )

        chart_title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        chart_title.setStyleSheet("""
            font-size: 16px;
            font-weight: bold;
            color: #1E3A8A;
            border: none;
        """)

        chart_note = QLabel(
            "Number of times each digit has been recognized"
        )

        chart_note.setAlignment(Qt.AlignmentFlag.AlignCenter)

        chart_note.setStyleSheet("""
            font-size: 11px;
            color: #64748B;
            border: none;
        """)

        chart_layout.addWidget(chart_title)
        chart_layout.addWidget(chart_note)

        self.chart = PredictionChart()
        chart_layout.addWidget(self.chart, 1)

        content_layout.addWidget(chart_card)

        recent_card = QFrame()

        recent_card.setStyleSheet("""
            QFrame {
                background-color: white;
                border: 1px solid #DCE4F0;
                border-radius: 12px;
            }
        """)

        recent_layout = QVBoxLayout(recent_card)

        recent_layout.setContentsMargins(
            10, 5, 10, 6
        )

        recent_layout.setSpacing(4)

        recent_title = QLabel("Recent Predictions")

        recent_title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        recent_title.setStyleSheet("""
            font-size: 15px;
            font-weight: bold;
            color: #1E3A8A;
            border: none;
        """)

        recent_layout.addWidget(recent_title)

        self.recent_table = QTableWidget()
        self.recent_table.setColumnCount(3)

        self.recent_table.setHorizontalHeaderLabels([
            "Predicted Digit",
            "Confidence",
            "Date and Time"
        ])

        self.recent_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )

        self.recent_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents
        )

        self.recent_table.horizontalHeader().setSectionResizeMode(
            2, QHeaderView.ResizeMode.Stretch
        )

        self.recent_table.verticalHeader().setVisible(False)

        self.recent_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )

        self.recent_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )

        self.recent_table.setFixedHeight(115)

        self.recent_table.setStyleSheet("""
            QTableWidget {
                background-color: white;
                border: 1px solid #DCE4F0;
                border-radius: 6px;
                gridline-color: #E2E8F0;
                font-size: 11px;
            }

            QHeaderView::section {
                background-color: #DBEAFE;
                color: #1E3A8A;
                font-weight: bold;
                padding: 5px;
                border: none;
            }

            QTableWidget::item {
                padding: 3px;
            }
        """)

        recent_layout.addWidget(self.recent_table)
        content_layout.addWidget(recent_card)

        scroll_area.setWidget(scroll_content)
        main_layout.addWidget(scroll_area, 1)

        button_layout = QHBoxLayout()
        button_layout.setSpacing(10)

        refresh_button = QPushButton("Refresh Dashboard")
        refresh_button.setFixedSize(165, 36)

        refresh_button.setStyleSheet("""
            QPushButton {
                background-color: #059669;
                color: white;
                font-size: 12px;
                font-weight: bold;
                border-radius: 7px;
            }

            QPushButton:hover {
                background-color: #047857;
            }
        """)

        refresh_button.clicked.connect(self.load_dashboard)

        close_button = QPushButton("Close")
        close_button.setFixedSize(110, 36)

        close_button.setStyleSheet("""
            QPushButton {
                background-color: #2563EB;
                color: white;
                font-size: 12px;
                font-weight: bold;
                border-radius: 7px;
            }

            QPushButton:hover {
                background-color: #1D4ED8;
            }
        """)

        close_button.clicked.connect(self.close)

        button_layout.addWidget(refresh_button)
        button_layout.addStretch()
        button_layout.addWidget(close_button)

        main_layout.addLayout(button_layout)

    def create_stat_card(
        self,
        layout,
        row,
        column,
        heading,
        value,
        color
    ):

        card = QFrame()
        card.setMinimumHeight(75)

        card.setStyleSheet("""
            QFrame {
                background-color: white;
                border: 1px solid #DCE4F0;
                border-radius: 10px;
            }
        """)

        card_layout = QVBoxLayout(card)

        card_layout.setContentsMargins(
            5, 5, 5, 5
        )

        card_layout.setSpacing(3)

        heading_label = QLabel(heading)
        heading_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        heading_label.setWordWrap(True)

        heading_label.setStyleSheet(f"""
            font-size: 10px;
            font-weight: bold;
            color: {MUTED};
            border: none;
        """)

        value_label = QLabel(value)
        value_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        value_label.setStyleSheet(f"""
            font-size: 22px;
            font-weight: bold;
            color: {color};
            border: none;
        """)

        card_layout.addWidget(heading_label)
        card_layout.addWidget(value_label)

        layout.addWidget(card, row, column)

        return value_label

    def load_dashboard(self):

        connection = None

        try:

            connection = sqlite3.connect(DATABASE_PATH)
            cursor = connection.cursor()

            cursor.execute("""
                SELECT COUNT(*), AVG(confidence)
                FROM predictions
            """)

            total, average = cursor.fetchone()

            total = total or 0
            average = average or 0.0

            cursor.execute("""
                SELECT predicted_digit, COUNT(*)
                FROM predictions
                GROUP BY predicted_digit
            """)

            digit_records = cursor.fetchall()
            counts = [0] * 10

            for digit, count in digit_records:

                if 0 <= digit <= 9:
                    counts[digit] = count

            cursor.execute("""
                SELECT predicted_digit, COUNT(*) AS total
                FROM predictions
                GROUP BY predicted_digit
                ORDER BY total DESC, predicted_digit ASC
                LIMIT 1
            """)

            most_record = cursor.fetchone()

            most_digit = (
                str(most_record[0])
                if most_record
                else "--"
            )

            cursor.execute("""
                SELECT predicted_digit, confidence, prediction_time
                FROM predictions
                ORDER BY id DESC
                LIMIT 5
            """)

            recent_records = cursor.fetchall()

            connection.close()
            connection = None

            self.total_value.setText(f"{total:,}")
            self.average_value.setText(f"{average:.2f}%")
            self.most_value.setText(most_digit)

            unique_digits = sum(
                1 for count in counts if count > 0
            )

            self.unique_value.setText(
                f"{unique_digits} / 10"
            )

            self.chart.set_data(counts)
            self.recent_table.setRowCount(len(recent_records))

            for row, record in enumerate(recent_records):

                digit, confidence, prediction_time = record

                digit_item = QTableWidgetItem(str(digit))
                digit_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

                confidence_item = QTableWidgetItem(
                    f"{confidence:.2f}%"
                )

                confidence_item.setTextAlignment(
                    Qt.AlignmentFlag.AlignCenter
                )

                time_item = QTableWidgetItem(prediction_time)
                time_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

                self.recent_table.setItem(row, 0, digit_item)
                self.recent_table.setItem(row, 1, confidence_item)
                self.recent_table.setItem(row, 2, time_item)
                self.recent_table.setRowHeight(row, 22)

        except Exception as error:

            QMessageBox.critical(
                self,
                "Dashboard Error",
                str(error)
            )

        finally:

            if connection is not None:
                connection.close()


# =========================================================
# PREDICTION HISTORY WINDOW
# =========================================================

class HistoryDialog(QDialog):

    def __init__(self):

        super().__init__()

        self.setWindowTitle("Prediction History")
        self.resize(900, 570)

        self.setStyleSheet(
            f"background-color: {BACKGROUND};"
        )

        self.setup_ui()
        self.load_history()

    def setup_ui(self):

        layout = QVBoxLayout(self)

        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(12)

        title = QLabel("Prediction History")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        title.setStyleSheet("""
            font-size: 23px;
            font-weight: bold;
            color: #1E3A8A;
        """)

        layout.addWidget(title)

        subtitle = QLabel(
            "Review your previously recognized handwritten digits"
        )

        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)

        subtitle.setStyleSheet("""
            font-size: 13px;
            color: #64748B;
        """)

        layout.addWidget(subtitle)

        self.table = QTableWidget()
        self.table.setColumnCount(4)

        self.table.setHorizontalHeaderLabels([
            "Digit Image",
            "Predicted Digit",
            "Confidence",
            "Date and Time"
        ])

        self.table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )

        self.table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents
        )

        self.table.horizontalHeader().setSectionResizeMode(
            2, QHeaderView.ResizeMode.ResizeToContents
        )

        self.table.horizontalHeader().setSectionResizeMode(
            3, QHeaderView.ResizeMode.Stretch
        )

        self.table.verticalHeader().setVisible(False)

        self.table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )

        self.table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )

        self.table.setStyleSheet("""
            QTableWidget {
                background-color: white;
                border: 1px solid #DCE4F0;
                border-radius: 8px;
                gridline-color: #E2E8F0;
                font-size: 13px;
            }

            QHeaderView::section {
                background-color: #DBEAFE;
                color: #1E3A8A;
                font-weight: bold;
                padding: 9px;
                border: none;
            }

            QTableWidget::item {
                padding: 6px;
            }
        """)

        layout.addWidget(self.table)

        self.total_label = QLabel("Total predictions: 0")

        self.total_label.setStyleSheet("""
            font-size: 13px;
            font-weight: bold;
            color: #334155;
        """)

        layout.addWidget(self.total_label)

        button_layout = QHBoxLayout()
        button_layout.setSpacing(10)

        export_button = QPushButton("Export CSV")
        export_button.setFixedSize(145, 42)

        export_button.setStyleSheet("""
            QPushButton {
                background-color: #059669;
                color: white;
                font-size: 13px;
                font-weight: bold;
                border-radius: 7px;
                padding: 5px;
            }

            QPushButton:hover {
                background-color: #047857;
            }
        """)

        export_button.clicked.connect(self.export_csv)

        clear_button = QPushButton("Clear History")
        clear_button.setFixedSize(145, 42)

        clear_button.setStyleSheet("""
            QPushButton {
                background-color: #DC2626;
                color: white;
                font-size: 13px;
                font-weight: bold;
                border-radius: 7px;
                padding: 5px;
            }

            QPushButton:hover {
                background-color: #B91C1C;
            }
        """)

        clear_button.clicked.connect(self.clear_history)

        close_button = QPushButton("Close")
        close_button.setFixedSize(120, 42)

        close_button.setStyleSheet("""
            QPushButton {
                background-color: #2563EB;
                color: white;
                font-size: 13px;
                font-weight: bold;
                border-radius: 7px;
                padding: 5px;
            }

            QPushButton:hover {
                background-color: #1D4ED8;
            }
        """)

        close_button.clicked.connect(self.close)

        button_layout.addWidget(export_button)
        button_layout.addWidget(clear_button)
        button_layout.addStretch()
        button_layout.addWidget(close_button)

        layout.addLayout(button_layout)

    def load_history(self):

        connection = None

        try:

            connection = sqlite3.connect(DATABASE_PATH)
            cursor = connection.cursor()

            cursor.execute("""
                SELECT predicted_digit, confidence, image_path, prediction_time
                FROM predictions
                ORDER BY id DESC
            """)

            records = cursor.fetchall()

            connection.close()
            connection = None

            self.table.setRowCount(len(records))

            for row, record in enumerate(records):

                digit, confidence, image_path, prediction_time = record

                image_label = QLabel()
                image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

                pixmap = QPixmap(image_path)

                if not pixmap.isNull():

                    pixmap = pixmap.scaled(
                        65,
                        65,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation
                    )

                    image_label.setPixmap(pixmap)

                else:
                    image_label.setText("Image unavailable")

                self.table.setCellWidget(row, 0, image_label)

                digit_item = QTableWidgetItem(str(digit))
                digit_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row, 1, digit_item)

                confidence_item = QTableWidgetItem(
                    f"{confidence:.2f}%"
                )

                confidence_item.setTextAlignment(
                    Qt.AlignmentFlag.AlignCenter
                )

                self.table.setItem(row, 2, confidence_item)

                time_item = QTableWidgetItem(prediction_time)
                time_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row, 3, time_item)

                self.table.setRowHeight(row, 72)

            self.total_label.setText(
                f"Total predictions: {len(records)}"
            )

        except Exception as error:

            QMessageBox.critical(
                self,
                "History Loading Error",
                str(error)
            )

        finally:

            if connection is not None:
                connection.close()

    def export_csv(self):

        connection = None

        try:

            connection = sqlite3.connect(DATABASE_PATH)
            cursor = connection.cursor()

            cursor.execute("""
                SELECT predicted_digit, confidence, image_path, prediction_time
                FROM predictions
                ORDER BY id DESC
            """)

            records = cursor.fetchall()

            connection.close()
            connection = None

            if not records:

                QMessageBox.information(
                    self,
                    "No Records",
                    "There are no prediction records to export."
                )

                return

            default_filename = (
                "digit_prediction_history_"
                + datetime.now().strftime("%Y%m%d_%H%M%S")
                + ".csv"
            )

            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "Export Prediction History",
                default_filename,
                "CSV Files (*.csv)"
            )

            if not file_path:
                return

            if not file_path.lower().endswith(".csv"):
                file_path += ".csv"

            with open(
                file_path,
                "w",
                newline="",
                encoding="utf-8-sig"
            ) as csv_file:

                writer = csv.writer(csv_file)

                writer.writerow([
                    "Predicted Digit",
                    "Confidence (%)",
                    "Image Filename",
                    "Prediction Date and Time"
                ])

                for record in records:

                    digit, confidence, image_path, prediction_time = record

                    writer.writerow([
                        digit,
                        f"{confidence:.2f}",
                        os.path.basename(image_path),
                        prediction_time
                    ])

            QMessageBox.information(
                self,
                "Export Successful",
                f"Prediction history exported successfully!\n\n"
                f"Total records: {len(records)}\n\n"
                f"Saved at:\n{file_path}"
            )

        except Exception as error:

            QMessageBox.critical(
                self,
                "CSV Export Error",
                str(error)
            )

        finally:

            if connection is not None:
                connection.close()

    def clear_history(self):

        reply = QMessageBox.question(
            self,
            "Confirm Clear History",
            "Are you sure you want to delete all prediction history "
            "and stored prediction images?\n\n"
            "This action cannot be undone.",
            QMessageBox.StandardButton.Yes |
            QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )

        if reply != QMessageBox.StandardButton.Yes:
            return

        connection = None

        try:

            connection = sqlite3.connect(DATABASE_PATH)
            cursor = connection.cursor()

            cursor.execute("""
                SELECT image_path
                FROM predictions
            """)

            image_paths = cursor.fetchall()

            cursor.execute("""
                DELETE FROM predictions
            """)

            connection.commit()
            connection.close()
            connection = None

            for record in image_paths:

                image_path = record[0]

                if os.path.isfile(image_path):

                    try:
                        os.remove(image_path)
                    except OSError:
                        pass

            self.load_history()

            QMessageBox.information(
                self,
                "History Cleared",
                "All prediction history records have been cleared."
            )

        except Exception as error:

            if connection is not None:
                connection.rollback()

            QMessageBox.critical(
                self,
                "Clear History Error",
                str(error)
            )

        finally:

            if connection is not None:
                connection.close()


# =========================================================
# MAIN APPLICATION
# =========================================================

class DigitRecognitionApp(QMainWindow):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            "AI Handwritten Digit Recognition"
        )

        self.setMinimumSize(1100, 650)
        self.resize(1300, 730)

        self.setStyleSheet(
            f"background-color: {BACKGROUND};"
        )

        initialize_database()
        self.setup_ui()

    def setup_ui(self):

        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QVBoxLayout(central_widget)

        main_layout.setContentsMargins(22, 10, 22, 12)
        main_layout.setSpacing(10)

        title = QLabel("AI Handwritten Digit Recognition")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        title.setStyleSheet("""
            font-size: 25px;
            font-weight: bold;
            color: #1E3A8A;
            padding: 2px;
        """)

        subtitle = QLabel(
            "Draw or upload a digit from 0 to 9 and let the CNN model recognize it"
        )

        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)

        subtitle.setStyleSheet("""
            font-size: 13px;
            color: #64748B;
        """)

        main_layout.addWidget(title)
        main_layout.addWidget(subtitle)

        content_layout = QHBoxLayout()
        content_layout.setSpacing(16)

        main_layout.addLayout(content_layout, 1)

        drawing_card = self.create_card()
        drawing_layout = QVBoxLayout(drawing_card)

        drawing_layout.setContentsMargins(15, 12, 15, 12)
        drawing_layout.setSpacing(8)

        drawing_title = QLabel("Draw or Upload Your Digit")

        drawing_title.setStyleSheet("""
            font-size: 19px;
            font-weight: bold;
            color: #1E3A8A;
        """)

        drawing_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        drawing_layout.addWidget(drawing_title)

        self.canvas = DrawingCanvas()

        canvas_container = QHBoxLayout()
        canvas_container.addStretch()
        canvas_container.addWidget(self.canvas)
        canvas_container.addStretch()

        drawing_layout.addLayout(canvas_container)

        canvas_note = QLabel(
            "Draw with your mouse or upload a digit image"
        )

        canvas_note.setAlignment(Qt.AlignmentFlag.AlignCenter)

        canvas_note.setStyleSheet("""
            font-size: 12px;
            color: #64748B;
        """)

        drawing_layout.addWidget(canvas_note)

        button_layout = QHBoxLayout()
        button_layout.setSpacing(7)

        self.predict_button = QPushButton("Predict Digit")
        self.predict_button.setFixedHeight(43)

        self.predict_button.setStyleSheet("""
            QPushButton {
                background-color: #2563EB;
                color: white;
                font-size: 13px;
                font-weight: bold;
                border-radius: 8px;
                padding: 5px;
            }

            QPushButton:hover {
                background-color: #1D4ED8;
            }
        """)

        self.predict_button.clicked.connect(self.predict_digit)

        self.clear_button = QPushButton("Clear Drawing")
        self.clear_button.setFixedHeight(43)

        self.clear_button.setStyleSheet("""
            QPushButton {
                background-color: #DC2626;
                color: white;
                font-size: 13px;
                font-weight: bold;
                border-radius: 8px;
                padding: 5px;
            }

            QPushButton:hover {
                background-color: #B91C1C;
            }
        """)

        self.clear_button.clicked.connect(self.clear_drawing)

        self.upload_button = QPushButton("Upload Image")
        self.upload_button.setFixedHeight(43)

        self.upload_button.setStyleSheet("""
            QPushButton {
                background-color: #7C3AED;
                color: white;
                font-size: 13px;
                font-weight: bold;
                border-radius: 8px;
                padding: 5px;
            }

            QPushButton:hover {
                background-color: #6D28D9;
            }
        """)

        self.upload_button.clicked.connect(self.upload_image)

        button_layout.addWidget(self.predict_button)
        button_layout.addWidget(self.clear_button)
        button_layout.addWidget(self.upload_button)

        drawing_layout.addLayout(button_layout)

        self.history_button = QPushButton(
            "View Prediction History"
        )

        self.history_button.setFixedHeight(36)

        self.history_button.setStyleSheet("""
            QPushButton {
                background-color: #059669;
                color: white;
                font-size: 13px;
                font-weight: bold;
                border-radius: 8px;
                padding: 5px;
            }

            QPushButton:hover {
                background-color: #047857;
            }
        """)

        self.history_button.clicked.connect(self.show_history)
        drawing_layout.addWidget(self.history_button)

        self.dashboard_button = QPushButton(
            "Open Analytics Dashboard"
        )

        self.dashboard_button.setFixedHeight(39)

        self.dashboard_button.setStyleSheet("""
            QPushButton {
                background-color: #7C3AED;
                color: white;
                font-size: 13px;
                font-weight: bold;
                border-radius: 8px;
                padding: 5px;
            }

            QPushButton:hover {
                background-color: #6D28D9;
            }
        """)

        self.dashboard_button.clicked.connect(self.show_dashboard)
        drawing_layout.addWidget(self.dashboard_button)

        content_layout.addWidget(drawing_card, 1)

        right_layout = QVBoxLayout()
        right_layout.setSpacing(10)

        content_layout.addLayout(right_layout, 1)

        result_card = self.create_card()
        result_layout = QVBoxLayout(result_card)

        result_layout.setContentsMargins(15, 10, 15, 10)
        result_layout.setSpacing(3)

        result_title = QLabel("Prediction Result")

        result_title.setStyleSheet("""
            font-size: 19px;
            font-weight: bold;
            color: #1E3A8A;
        """)

        result_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        result_layout.addWidget(result_title)

        self.predicted_label = QLabel("--")
        self.predicted_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.predicted_label.setStyleSheet("""
            font-size: 57px;
            font-weight: bold;
            color: #2563EB;
        """)

        result_layout.addWidget(self.predicted_label)

        self.confidence_label = QLabel("Confidence: --")
        self.confidence_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.confidence_label.setStyleSheet("""
            font-size: 17px;
            font-weight: bold;
            color: #334155;
        """)

        result_layout.addWidget(self.confidence_label)
        right_layout.addWidget(result_card)

        probability_card = self.create_card()
        probability_layout = QVBoxLayout(probability_card)

        probability_layout.setContentsMargins(15, 9, 15, 10)
        probability_layout.setSpacing(5)

        probability_title = QLabel("Probability Distribution")

        probability_title.setStyleSheet("""
            font-size: 19px;
            font-weight: bold;
            color: #1E3A8A;
        """)

        probability_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        probability_layout.addWidget(probability_title)

        self.probability_bars = []
        self.probability_values = []

        for digit in range(10):

            row_layout = QHBoxLayout()
            row_layout.setSpacing(10)

            digit_label = QLabel(str(digit))
            digit_label.setFixedWidth(22)

            digit_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

            digit_label.setStyleSheet("""
                font-size: 15px;
                font-weight: bold;
                color: #1E293B;
            """)

            bar = QProgressBar()
            bar.setRange(0, 10000)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setFixedHeight(16)

            bar.setSizePolicy(
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Fixed
            )

            bar.setStyleSheet("""
                QProgressBar {
                    background-color: #E2E8F0;
                    border: none;
                    border-radius: 7px;
                }

                QProgressBar::chunk {
                    background-color: #3B82F6;
                    border-radius: 7px;
                }
            """)

            percentage_label = QLabel("0.00%")
            percentage_label.setFixedWidth(72)

            percentage_label.setAlignment(
                Qt.AlignmentFlag.AlignRight |
                Qt.AlignmentFlag.AlignVCenter
            )

            percentage_label.setStyleSheet("""
                font-size: 13px;
                font-weight: bold;
                color: #334155;
            """)

            row_layout.addWidget(digit_label)
            row_layout.addWidget(bar, 1)
            row_layout.addWidget(percentage_label)

            probability_layout.addLayout(row_layout)

            self.probability_bars.append(bar)
            self.probability_values.append(percentage_label)

        right_layout.addWidget(probability_card, 1)

        self.status_label = QLabel(
            "Ready. Draw or upload a digit to begin."
        )

        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.status_label.setStyleSheet("""
            font-size: 12px;
            color: #64748B;
            padding: 2px;
        """)

        main_layout.addWidget(self.status_label)

    def create_card(self):

        card = QFrame()

        card.setStyleSheet("""
            QFrame {
                background-color: white;
                border: 1px solid #DCE4F0;
                border-radius: 12px;
            }
        """)

        return card

    def reset_prediction_display(self):

        self.predicted_label.setText("--")
        self.confidence_label.setText("Confidence: --")

        for bar in self.probability_bars:
            bar.setValue(0)

        for value in self.probability_values:
            value.setText("0.00%")

    def upload_image(self):

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select a Handwritten Digit Image",
            "",
            "Image Files (*.png *.jpg *.jpeg *.bmp)"
        )

        if not file_path:
            return

        try:

            self.canvas.load_uploaded_image(file_path)
            self.reset_prediction_display()

            self.status_label.setText(
                "Image uploaded successfully. Click Predict Digit."
            )

        except Exception as error:

            QMessageBox.warning(
                self,
                "Image Upload Error",
                str(error)
            )

    def predict_digit(self):

        # Validate the canvas before calling the prediction model.
        if not self.canvas.has_drawing():

            QMessageBox.information(
                self,
                "No Digit Found",
                "Please draw a digit or upload an image before predicting."
            )

            self.status_label.setText(
                "Waiting for a digit. Please draw or upload an image."
            )

            return

        try:

            image = self.canvas.get_pil_image()

            digit, confidence, probabilities = (
                predict_probabilities(image)
            )

            self.predicted_label.setText(str(digit))

            self.confidence_label.setText(
                f"Confidence: {confidence:.2f}%"
            )

            for i, probability in enumerate(probabilities):

                self.probability_bars[i].setValue(
                    int(round(probability * 100))
                )

                self.probability_values[i].setText(
                    f"{probability:.2f}%"
                )

            save_prediction(
                digit,
                confidence,
                self.canvas.image
            )

            self.status_label.setText(
                "Prediction completed and saved to history."
            )

        except Exception as error:

            QMessageBox.critical(
                self,
                "Prediction Error",
                f"An unexpected error occurred:\n\n{error}"
            )

            self.status_label.setText(
                "Prediction failed. Please try again."
            )

    def show_history(self):

        try:

            history_window = HistoryDialog()
            history_window.exec()

        except Exception as error:

            QMessageBox.critical(
                self,
                "History Error",
                str(error)
            )

    def show_dashboard(self):

        try:

            dashboard_window = DashboardDialog()
            dashboard_window.exec()

        except Exception as error:

            QMessageBox.critical(
                self,
                "Dashboard Error",
                str(error)
            )

    def clear_drawing(self):

        self.canvas.clear_canvas()
        self.reset_prediction_display()

        self.status_label.setText(
            "Canvas cleared. Draw or upload another digit."
        )


# =========================================================
# RUN APPLICATION
# =========================================================

if __name__ == "__main__":

    app = QApplication(sys.argv)

    try:
        window = DigitRecognitionApp()
        window.show()

        sys.exit(app.exec())

    except Exception as error:

        QMessageBox.critical(
            None,
            "Application Startup Error",
            f"The application could not start:\n\n{error}"
        )

        raise
