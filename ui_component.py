from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QSlider, QTextEdit, QCalendarWidget, QButtonGroup, QComboBox,
    QRadioButton, QGridLayout, QListWidget, QListWidgetItem, QFileDialog, QMessageBox,
    QTabWidget, QFrame, QSplitter, QProgressBar, QDateEdit, QTimeEdit,
    QSpinBox, QCheckBox, QGroupBox, QScrollArea, QMainWindow, QStatusBar,
    QToolBar, QAction, QMenu, QMenuBar, QDockWidget, QSizePolicy, QDialog, QApplication,
    QLineEdit)
from PyQt5.QtCore import Qt, QDate, QTime, QDateTime, QTimer, QSize, QRect, QPoint, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QFont, QIcon, QBrush, QCursor, QPolygon, QLinearGradient, QTextCharFormat
from PyQt5.QtSvg import QSvgRenderer
import cv2
import datetime
import json
import os
import numpy as np
import random
import time
# Import YOLOv8 face detector
from yolov8.yolov8_model import YOLOv8FaceDetector

# Enhanced slider with detection markers and playback line
class DetectionSlider(QSlider):
    clicked = pyqtSignal(int)
    
    def __init__(self, orientation, parent=None):
        super().__init__(orientation, parent)
        self.detection_points = []
        self.playback_history = []
        self.max_history_points = 9000  # 5 minutes at 30fps
        self.current_position = 0
        self.theme = "dark"  # Default theme
        self.update_style()
        
    def update_style(self):
        if self.theme == "dark":
            self.setStyleSheet("""
                QSlider::groove:horizontal {
                    border: 1.5px solid #00a885;
                    height: 16px;
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #34495e, stop:1 #2c3e50);
                    margin: 2px 0;
                    border-radius: 8px;
                }
                QSlider::handle:horizontal {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #00b894, stop:1 #00a885);
                    border: 1.5px solid #00a885;
                    width: 22px;
                    height: 22px;
                    margin: -4px 0;
                    border-radius: 11px;
                }
                QSlider::handle:horizontal:hover {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #00cec9, stop:1 #00b894);
                    border: 1.5px solid #00cec9;
                }
            """)
        else:  # light theme
            self.setStyleSheet("""
                QSlider::groove:horizontal {
                    border: 1.5px solid #00a885;
                    height: 16px;
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #e8f4f8, stop:1 #d4e6f0);
                    margin: 2px 0;
                    border-radius: 8px;
                }
                QSlider::handle:horizontal {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #00b894, stop:1 #00a885);
                    border: 1.5px solid #00a885;
                    width: 22px;
                    height: 22px;
                    margin: -4px 0;
                    border-radius: 11px;
                }
                QSlider::handle:horizontal:hover {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #00cec9, stop:1 #00b894);
                    border: 1.5px solid #00cec9;
                }
            """)
        
    def set_detection_points(self, points):
        self.detection_points = points
        self.update()
    
    def add_playback_point(self, point, has_detection=False):
        # Add point to playback history
        self.playback_history.append((point, has_detection))
        # Limit history size
        if len(self.playback_history) > self.max_history_points:
            self.playback_history.pop(0)
        self.current_position = point
        self.update()
        
    def clear_playback_history(self):
        self.playback_history = []
        self.update()
        
    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        
        # Draw playback history line
        if self.playback_history:
            # Create gradient for playback line
            gradient = QLinearGradient(0, 0, self.width(), 0)
            gradient.setColorAt(0, QColor(52, 152, 219, 150))  # Blue with transparency
            gradient.setColorAt(1, QColor(41, 128, 185, 150))
            
            # Draw playback history as a continuous line
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(gradient))
            
            # Create polygon for playback history
            polygon = QPolygon()
            polygon.append(QPoint(0, self.height()))
            
            for i, (point, has_detection) in enumerate(self.playback_history):
                x_pos = int((point / self.maximum() if self.maximum() > 0 else 0) * self.width())
                y_pos = int(self.height() * 0.7)  # 70% height for normal points
                
                # Add point to polygon
                polygon.append(QPoint(x_pos, y_pos))
                
                # If this point has a detection, draw a red marker
                if has_detection:
                    painter.save()
                    painter.setPen(Qt.NoPen)
                    painter.setBrush(QColor(231, 76, 60, 200))  # Red with transparency
                    painter.drawEllipse(QPoint(x_pos, y_pos), 4, 4)
                    painter.restore()
            
            # Complete the polygon
            polygon.append(QPoint(self.width(), self.height()))
            
            # Draw the polygon
            painter.drawPolygon(polygon)
        
        # Draw "LIVE" indicator when at the rightmost position
        if self.value() == self.maximum():
            # Draw red circle indicator
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(255, 0, 0))  # Red
            live_x = self.width() - 40
            live_y = 15
            painter.drawEllipse(QPoint(live_x, live_y), 5, 5)
            
            # Draw "LIVE" text
            painter.setPen(QColor(255, 255, 255))
            painter.setFont(QFont("Arial", 9, QFont.Bold))
            painter.drawText(QRect(live_x + 10, live_y - 7, 30, 15), Qt.AlignLeft | Qt.AlignVCenter, "LIVE")
        
        # Draw detection markers
        if self.detection_points:
            painter.setPen(QPen(QColor(231, 76, 60), 3))
            
            for point in self.detection_points:
                # Convert detection frame index to slider position
                x_pos = int((point / self.maximum() if self.maximum() > 0 else 0) * self.width())
                painter.drawLine(x_pos, 0, x_pos, self.height())
                
                # Add a small circle at the top for better visibility
                painter.setBrush(QColor(231, 76, 60))
                painter.drawEllipse(QPoint(x_pos, 5), 4, 4)
            
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            value = self.minimum() + ((self.maximum() - self.minimum()) * event.x()) // self.width()
            self.setValue(value)
            self.clicked.emit(value)
        super().mousePressEvent(event)

# Custom video frame with overlay capabilities
class VideoFrame(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("""
            background-color: #1e272e; 
            border: 2px solid #00a885; 
            border-radius: 10px;
        """)
        self.setAlignment(Qt.AlignCenter)
        self.setText("No Video Feed")
        self.setFont(QFont("Segoe UI", 14))
        self.detection_boxes = []
        self.detection_labels = []
        self.tracking_history = []  # Store tracking history
        self.max_track_history = 30  # Store last 30 positions
        self.grid_enabled = True
        self.info_overlay = True
        self.recording = False
        self.setMinimumSize(640, 480)
        self.theme = "dark"  # Default theme
        # Store source frame dimensions to accurately map detection boxes
        self.source_frame_width = None
        self.source_frame_height = None
        
        # Make the video frame responsive
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        
    def set_detection_boxes(self, boxes, labels, track=True):
        self.detection_boxes = boxes
        self.detection_labels = labels
        
        # Update tracking history
        if track and hasattr(self, 'tracking_checkbox') and self.tracking_checkbox.isChecked() and boxes:
            if len(self.tracking_history) >= self.max_track_history:
                self.tracking_history.pop(0)
            self.tracking_history.append(boxes)
        self.update()
    
    def set_theme(self, theme):
        self.theme = theme
        if theme == "dark":
            self.setStyleSheet("""
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #2d3436, stop:1 #1e272e); 
                border: 2.5px solid #00a885; 
                border-radius: 12px;
            """)
        else:  # light theme
            self.setStyleSheet("""
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #f0f7fa, stop:1 #e8f4f8); 
                border: 2.5px solid #00a885; 
                border-radius: 12px;
                color: #2c3e50;
            """)
        self.update()
        
    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        
        # Draw grid if enabled
        if self.grid_enabled:
            painter.setPen(QPen(QColor(255, 255, 255, 30), 1, Qt.DashLine))
            
            # Vertical lines
            for i in range(1, 3):
                x = int(self.width() * i / 3)
                painter.drawLine(x, 0, x, self.height())
                
            # Horizontal lines
            for i in range(1, 3):
                y = int(self.height() * i / 3)
                painter.drawLine(0, y, self.width(), y)
        
        # Add a subtle frame border glow effect
        if not self.pixmap():
            # Draw a subtle border glow when no video is playing
            gradient = QLinearGradient(0, 0, self.width(), self.height())
            gradient.setColorAt(0, QColor(0, 184, 148, 40))  # #00b894 with transparency
            gradient.setColorAt(1, QColor(0, 206, 201, 20))  # #00cec9 with transparency
            
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(gradient))
            painter.drawRoundedRect(5, 5, self.width()-10, self.height()-10, 8, 8)
            
            # Draw a more visible "No Video Feed" message with theme-appropriate colors
            if hasattr(self, 'theme') and self.theme == "dark":
                painter.setPen(QColor(0, 184, 148))
            else:
                painter.setPen(QColor(0, 150, 136))
                
            painter.setFont(QFont("Segoe UI", 18, QFont.Bold))
            painter.drawText(self.rect(), Qt.AlignCenter, "No Video Feed")
            
            # Add a camera icon
            icon_size = 64
            icon_x = (self.width() - icon_size) // 2
            icon_y = (self.height() - icon_size) // 2 - 50
            
            if hasattr(self, 'theme') and self.theme == "dark":
                painter.setPen(QColor(0, 184, 148, 180))
            else:
                painter.setPen(QColor(0, 150, 136, 180))
                
            painter.drawEllipse(icon_x, icon_y, icon_size, icon_size)
            painter.drawEllipse(icon_x + 20, icon_y + 15, 24, 24)
            painter.drawLine(icon_x + 15, icon_y + 50, icon_x + 50, icon_y + 50)
        
        # Draw recording indicator with pulsing effect
        if self.recording:
            # Get current time for pulsing effect
            pulse = (time.time() % 1) * 255
            alpha = int(max(100, pulse))
            
            # Draw recording indicator in top-right corner
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(255, 0, 0, alpha))
            painter.drawEllipse(self.width() - 30, 10, 20, 20)
            
            # Add text with background
            text_rect = QRect(self.width() - 120, 5, 85, 30)
            painter.setBrush(QColor(0, 0, 0, 150))
            painter.drawRoundedRect(text_rect, 5, 5)
            
            painter.setPen(QPen(QColor(255, 255, 255)))
            painter.setFont(QFont("Segoe UI", 10, QFont.Bold))
            painter.drawText(text_rect, Qt.AlignCenter, "RECORDING")
        
        # Draw tracking history
        if hasattr(self, 'tracking_history') and self.tracking_history and hasattr(self, 'tracking_checkbox') and self.tracking_checkbox.isChecked():
            painter.setPen(QPen(QColor(255, 165, 0, 180), 2))  # Orange color for tracks

            # Compute how the source frame is displayed within this label
            if self.source_frame_width and self.source_frame_height:
                frame_w = self.source_frame_width
                frame_h = self.source_frame_height
                label_w = self.width()
                label_h = self.height()
                scale = min(label_w / frame_w, label_h / frame_h)
                disp_w = int(frame_w * scale)
                disp_h = int(frame_h * scale)
                off_x = (label_w - disp_w) // 2
                off_y = (label_h - disp_h) // 2
            else:
                disp_w = self.width()
                disp_h = self.height()
                off_x = 0
                off_y = 0

            for i, (x, y, w, h) in enumerate(self.detection_boxes):
                # Draw track for each object if history exists
                track_points = []
                for past_boxes in self.tracking_history:
                    if i < len(past_boxes):
                        past_x, past_y, past_w, past_h = past_boxes[i]
                        # Calculate center point of past box in displayed coordinates
                        center_x = int(off_x + (past_x + past_w/2) * disp_w)
                        center_y = int(off_y + (past_y + past_h/2) * disp_h)
                        track_points.append((center_x, center_y))

                # Draw track line connecting points
                if track_points:
                    for j in range(1, len(track_points)):
                        # Gradient opacity based on recency
                        alpha = int(150 * (j / len(track_points)))
                        painter.setPen(QPen(QColor(255, 165, 0, alpha), 2))
                        painter.drawLine(track_points[j-1][0], track_points[j-1][1],
                                         track_points[j][0], track_points[j][1])
        
        # Draw detection boxes with improved styling
        # Compute how the source frame is displayed within this label
        if self.source_frame_width and self.source_frame_height:
            frame_w = self.source_frame_width
            frame_h = self.source_frame_height
            label_w = self.width()
            label_h = self.height()
            scale = min(label_w / frame_w, label_h / frame_h)
            disp_w = int(frame_w * scale)
            disp_h = int(frame_h * scale)
            off_x = (label_w - disp_w) // 2
            off_y = (label_h - disp_h) // 2
        else:
            disp_w = self.width()
            disp_h = self.height()
            off_x = 0
            off_y = 0

        for i, (x, y, w, h) in enumerate(self.detection_boxes):
            # Scale coordinates to displayed pixmap size and add offsets
            x_scaled = int(off_x + x * disp_w)
            y_scaled = int(off_y + y * disp_h)
            w_scaled = int(w * disp_w)
            h_scaled = int(h * disp_h)
            
            # Draw rectangle with gradient
            gradient = QLinearGradient(x_scaled, y_scaled, x_scaled + w_scaled, y_scaled + h_scaled)
            gradient.setColorAt(0, QColor(255, 0, 0, 180))
            gradient.setColorAt(1, QColor(255, 0, 0, 120))
            
            # Draw a glow effect around the detection box
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(255, 0, 0, 40))
            painter.drawRoundedRect(x_scaled-5, y_scaled-5, w_scaled+10, h_scaled+10, 3, 3)
            
            # Draw the main detection box
            painter.setPen(QPen(QColor(255, 0, 0), 2))
            painter.setBrush(QBrush(gradient))
            painter.drawRect(x_scaled, y_scaled, w_scaled, h_scaled)
            
            # Draw label if available with improved styling
            if i < len(self.detection_labels):
                # Create background for text
                text_rect = painter.boundingRect(x_scaled, y_scaled - 25, w_scaled, 20, 
                                               Qt.AlignLeft, self.detection_labels[i])
                
                # Add padding to text background
                text_rect.adjust(-5, -2, 5, 2)
                
                # Draw text background with gradient
                text_gradient = QLinearGradient(text_rect.topLeft(), text_rect.bottomRight())
                text_gradient.setColorAt(0, QColor(0, 0, 0, 200))
                text_gradient.setColorAt(1, QColor(40, 40, 40, 200))
                painter.fillRect(text_rect, text_gradient)
                
                # Draw text with shadow effect
                painter.setPen(QColor(0, 0, 0, 100))
                painter.drawText(x_scaled+1, y_scaled-4, self.detection_labels[i])
                painter.setPen(QColor(255, 255, 0))
                painter.setFont(QFont("Segoe UI", 10, QFont.Bold))
                painter.drawText(x_scaled, y_scaled-5, self.detection_labels[i])
        
        # Draw info overlay if enabled
        if hasattr(self, 'info_overlay') and self.info_overlay:
            # Create semi-transparent background for info panel
            info_width = 220
            info_height = 120
            info_x = 10
            info_y = 10
            
            # Draw background panel
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(0, 0, 0, 150))
            painter.drawRoundedRect(info_x, info_y, info_width, info_height, 10, 10)
            
            # Draw info text
            painter.setPen(QColor(255, 255, 255))
            painter.setFont(QFont("Segoe UI", 9))
            
            # Get current time
            current_time = datetime.datetime.now().strftime("%H:%M:%S")
            
            # Draw info lines
            painter.drawText(info_x + 10, info_y + 25, f"Time: {current_time}")
            painter.drawText(info_x + 10, info_y + 45, f"Detections: {len(self.detection_boxes)}")
            painter.drawText(info_x + 10, info_y + 65, f"Status: {'Recording' if self.recording else 'Monitoring'}")
            
            # Draw detection type if available
            if hasattr(self, 'detection_type'):
                painter.drawText(info_x + 10, info_y + 85, f"Mode: {self.detection_type}")
            
            # Draw border for info panel
            painter.setPen(QPen(QColor(0, 200, 155, 180), 2))
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(info_x, info_y, info_width, info_height, 10, 10)
        


# Alert widget with priority levels
class AlertWidget(QListWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlternatingRowColors(True)
        self.setStyleSheet("""
            QListWidget {
                background-color: #2c3e50;
                border: 1px solid #34495e;
                border-radius: 5px;
                color: #ecf0f1;
                alternate-background-color: #34495e;
            }
            QListWidget::item {
                padding: 5px;
                border-bottom: 1px solid #34495e;
            }
            QListWidget::item:selected {
                background-color: #16a085;
            }
        """)
        
    def add_alert(self, message, level="info"):
        item = QListWidgetItem()
        
        if level == "critical":
            item.setText(f"🚨 CRITICAL: {message}")
            item.setBackground(QColor(231, 76, 60, 100))
        elif level == "warning":
            item.setText(f"⚠️ WARNING: {message}")
            item.setBackground(QColor(243, 156, 18, 100))
        else:  # info
            item.setText(f"ℹ️ INFO: {message}")
            
        # Add timestamp
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        item.setToolTip(f"{timestamp} - {message}")
        
        # Insert at the top
        self.insertItem(0, item)
        
        # Limit the number of items
        if self.count() > 100:
            self.takeItem(self.count() - 1)

# Enhanced calendar with detection markers
class DetectionCalendar(QCalendarWidget):
    date_clicked = pyqtSignal(QDate)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.detection_dates = set()
        self.setGridVisible(True)
        self.setVerticalHeaderFormat(QCalendarWidget.NoVerticalHeader)
        # Set weekend colors
        self.setup_weekend_colors()
        # Connect to month change signal
        self.currentPageChanged.connect(self.setup_weekend_colors)
        self.setStyleSheet("""
            QCalendarWidget QToolButton {
                color: white;
                background-color: #2c3e50;
                border: 1px solid #34495e;
                border-radius: 3px;
            }
            QCalendarWidget QMenu {
                background-color: #2c3e50;
                color: white;
            }
            QCalendarWidget QSpinBox {
                background-color: #2c3e50;
                color: white;
                selection-background-color: #1abc9c;
            }
            QCalendarWidget QAbstractItemView:enabled {
                background-color: #34495e;
                color: white;
                selection-background-color: #1abc9c;
                selection-color: white;
            }
            QCalendarWidget QWidget#qt_calendar_navigationbar {
                background-color: #2c3e50;
            }
        """)
        self.clicked.connect(self.date_clicked.emit)
        
    def setup_weekend_colors(self):
        # Create a format for Saturday (teal color)
        saturday_format = QTextCharFormat()
        saturday_format.setForeground(QColor(0, 184, 148))  # Teal color (#00b894)
        
        # Create a format for Sunday (blue color)
        sunday_format = QTextCharFormat()
        sunday_format.setForeground(QColor(41, 128, 185))  # Blue color (#2980b9)
        
        # Apply formats to all Saturdays and Sundays in the current month view
        # Get the current year and month directly
        current_date = self.selectedDate()
        year = current_date.year()
        month = current_date.month()
        
        # Get first day of month
        first_date = QDate(year, month, 1)
        
        # Get number of days in month
        days_in_month = first_date.daysInMonth()
        
        # Apply format to all Saturdays and Sundays
        for day in range(1, days_in_month + 1):
            date = QDate(year, month, day)
            day_of_week = date.dayOfWeek()
            
            if day_of_week == 6:  # Saturday
                self.setDateTextFormat(date, saturday_format)
            elif day_of_week == 7:  # Sunday
                self.setDateTextFormat(date, sunday_format)
    
    def add_detection_date(self, date):
        if isinstance(date, datetime.date):
            qdate = QDate(date.year, date.month, date.day)
        else:
            qdate = date
            
        self.detection_dates.add(qdate)
        self.update_detection_markers()
        
    def update_detection_markers(self):
        for date in self.detection_dates:
            format = self.dateTextFormat(date)
            # Use red text color instead of background for better visibility
            format.setForeground(QColor(255, 0, 0))  # Pure red color
            self.setDateTextFormat(date, format)

# Main VIPERS UI Class
class VIPERS_UI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VIPERS - Drone Surveillance System")
        self.setGeometry(100, 50, 1280, 800)
        
        # Set responsive size policy
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("""
    QMainWindow {
        background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #1e272e, stop:1 #2d3436);
        color: #ecf0f1;
    }
    QWidget {
        background-color: transparent;
        color: #ecf0f1;
    }
    QLabel {
        color: #ecf0f1;
        font-family: 'Segoe UI', Arial, sans-serif;
        font-size: 14px;
    }
    QPushButton {
        background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #2d3436, stop:1 #00b894);
        color: white;
        border: 1.5px solid #00a885;
        border-radius: 8px;
        padding: 7px 24px;
        min-height: 36px;
        min-width: 120px;
        font-size: 16px;
        font-family: 'Segoe UI', Arial, sans-serif;
        font-weight: 500;
    }
    QPushButton:hover {
        background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #00b894, stop:1 #00cec9);
        color: #fff;
    }
    QPushButton:pressed {
        background: #00a885;
    }
    QTabWidget::pane {
        border: 2px solid #00a885;
        background: #2d3436;
        border-radius: 10px;
        margin-top: 8px;
    }
    QTabBar::tab {
        background: #2d3436;
        color: #fff;
        border-top-left-radius: 8px;
        border-top-right-radius: 8px;
        padding: 12px 36px;
        margin-right: 8px;
        min-width: 160px;
        font-size: 16px;
        font-family: 'Segoe UI', Arial, sans-serif;
    }
    QTabBar::tab:selected {
        background: #00b894;
        color: #fff;
        border-bottom: 4px solid #00a885;
    }
    QTextEdit, QListWidget {
        background: #2d3436;
        color: #ecf0f1;
        border: 1.5px solid #00a885;
        border-radius: 8px;
        font-size: 14px;
        font-family: 'Consolas', 'Segoe UI', Arial, sans-serif;
    }
    QGroupBox {
        border: 2px solid #00a885;
        border-radius: 10px;
        margin-top: 16px;
        color: #00b894;
        font-size: 14px;
        font-family: 'Segoe UI', Arial, sans-serif;
    }
    QGroupBox::title {
        subcontrol-origin: margin;
        subcontrol-position: top center;
        padding: 0 8px;
    }
    QComboBox {
        background: #2d3436;
        color: #fff;
        border: 1.5px solid #00a885;
        border-radius: 6px;
        padding: 7px;
        font-size: 14px;
        font-family: 'Segoe UI', Arial, sans-serif;
    }
    QComboBox::drop-down {
        border: 0px;
    }
    QComboBox QAbstractItemView {
        background: #2d3436;
        color: #fff;
        selection-background-color: #00b894;
    }
    QProgressBar {
        border: 1.5px solid #00a885;
        border-radius: 8px;
        background: #2d3436;
        text-align: center;
        color: #fff;
        font-size: 14px;
    }
    QProgressBar::chunk {
        background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #00b894, stop:1 #00cec9);
        border-radius: 8px;
    }
    QCheckBox {
        color: #00b894;
        font-size: 14px;
        font-family: 'Segoe UI', Arial, sans-serif;
    }
    QCheckBox::indicator {
        width: 18px;
        height: 18px;
    }
    QRadioButton {
        color: #00b894;
        font-size: 14px;
        font-family: 'Segoe UI', Arial, sans-serif;
    }
    QStatusBar {
        background: #1e272e;
        color: #00b894;
        font-size: 14px;
        border-top: 2px solid #00a885;
    }
    QToolBar {
        background: #1e272e;
        border: none;
        spacing: 10px;
    }
    QMenuBar {
        background: #1e272e;
        color: #00b894;
        font-size: 15px;
        font-family: 'Segoe UI', Arial, sans-serif;
    }
    QMenuBar::item:selected {
        background: #00b894;
        color: #1e272e;
    }
    QMenu {
        background: #1e272e;
        color: #00b894;
        font-size: 15px;
    }
    QMenu::item:selected {
        background: #00b894;
        color: #1e272e;
    }
    QScrollArea {
        background: #1e272e;
    }
        """)
        
        # Create central widget and main layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(18, 18, 18, 18)
        main_layout.setSpacing(18)
        
        # Set responsive size policy
        central_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        
        # Create menu bar
        self.create_menu_bar()
        
        # Create toolbar
        self.create_toolbar()
        
        # Create status bar
        self.statusBar = QStatusBar()
        self.setStatusBar(self.statusBar)
        self.statusBar.showMessage("System Ready")
        
        # Create header with title and mode selection
        header_layout = QHBoxLayout()
        
        # Title with logo
        title_layout = QHBoxLayout()
        title_layout.setSpacing(12)
        logo_label = QLabel()
        logo_pixmap = QPixmap("assets/logo.png")
        if not logo_pixmap.isNull():
            logo_label.setPixmap(logo_pixmap.scaled(48, 48, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            logo_label.setText("🛡️")
            logo_label.setFont(QFont("Segoe UI", 32, QFont.Bold))
        title_layout.addWidget(logo_label)
        self.title_label = QLabel("VIPERS: Video Processing & Recognition System")
        self.title_label.setStyleSheet("""
            font-size: 26px; 
            font-weight: bold; 
            color: #00b894; 
            font-family: 'Segoe UI', Arial, sans-serif; 
            letter-spacing: 1px;
        """)
        title_layout.addWidget(self.title_label)
        title_layout.addStretch()
        header_layout.addLayout(title_layout, 7)
        
        # Mode selection
        mode_group = QGroupBox("Operation Mode")
        mode_layout = QHBoxLayout(mode_group)
        mode_layout.setSpacing(16)
        self.mode_group = QButtonGroup(self)
        self.live_radio = QRadioButton("Live")
        self.playback_radio = QRadioButton("Playback")
        self.analysis_radio = QRadioButton("Analysis")
        self.live_radio.setChecked(True)
        self.mode_group.addButton(self.live_radio)
        self.mode_group.addButton(self.playback_radio)
        self.mode_group.addButton(self.analysis_radio)
        mode_layout.addWidget(self.live_radio)
        mode_layout.addWidget(self.playback_radio)
        mode_layout.addWidget(self.analysis_radio)
        header_layout.addWidget(mode_group, 3)
        
        main_layout.addLayout(header_layout)
        
        # Create main content splitter
        content_splitter = QSplitter(Qt.Horizontal)
        content_splitter.setHandleWidth(3)
        content_splitter.setStyleSheet("QSplitter::handle { background: #16a085; }")
        
        # Left panel - Video and controls
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(16)
        
        # Video display with tabs for different views
        video_tabs = QTabWidget()
        
        # Main camera view
        self.video_frame = VideoFrame()
        video_tabs.addTab(self.video_frame, "Main Camera")
        
        # Thermal view (placeholder)
        self.thermal_frame = VideoFrame()
        self.thermal_frame.setText("Thermal View Not Available")
        video_tabs.addTab(self.thermal_frame, "Thermal")
        
        # Detection view (processed)
        self.detection_frame = VideoFrame()
        self.detection_frame.setText("Detection View")
        video_tabs.addTab(self.detection_frame, "Detection View")
        
        left_layout.addWidget(video_tabs)
        
        # Video controls
        controls_group = QGroupBox("Video Controls")
        controls_layout = QVBoxLayout(controls_group)
        controls_layout.setSpacing(12)
        
        # Slider with time display
        slider_layout = QHBoxLayout()
        slider_layout.setSpacing(10)
        self.time_label = QLabel("00:00:00")
        self.time_label.setMinimumWidth(80)
        slider_layout.addWidget(self.time_label)
        
        self.video_slider = DetectionSlider(Qt.Horizontal)
        self.video_slider.setEnabled(False)  # Disabled in live mode
        self.video_slider.setToolTip("Navigate through the video timeline - red markers indicate detection events")
        slider_layout.addWidget(self.video_slider)
        
        self.duration_label = QLabel("00:00:00")
        self.duration_label.setMinimumWidth(80)
        slider_layout.addWidget(self.duration_label)
        
        controls_layout.addLayout(slider_layout)
        
        # Playback controls with modern styling
        playback_layout = QHBoxLayout()
        playback_layout.setSpacing(20)
        
        # Start/Stop Detection button with icon
        self.start_stop_button = QPushButton("Start Detection")
        self.start_stop_button.setIcon(QIcon.fromTheme("camera-web", QIcon("camera.png")))
        self.start_stop_button.setIconSize(QSize(24, 24))
        self.start_stop_button.setToolTip("Start/Stop object detection")
        self.start_stop_button.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #1e272e, stop:1 #00b894);
                color: white;
                border: 1.5px solid #00a885;
                border-radius: 8px;
                padding: 10px 20px;
                font-weight: bold;
                min-width: 160px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #00b894, stop:1 #00a885);
                border: 1.5px solid #00cec9;
            }
            QPushButton:pressed {
                background: #00a885;
            }
        """)
        playback_layout.addWidget(self.start_stop_button)
        
        # Record button with icon and indicator
        self.record_button = QPushButton("Record")
        self.record_button.setIcon(QIcon.fromTheme("media-record", QIcon("record.png")))
        self.record_button.setIconSize(QSize(24, 24))
        self.record_button.setCheckable(True)
        self.record_button.setToolTip("Start/Stop recording")
        self.record_button.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #34495e, stop:1 #2c3e50);
                color: white;
                border: none;
                border-radius: 8px;
                padding: 10px 20px;
                font-weight: bold;
                min-width: 120px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #2c3e50, stop:1 #34495e);
            }
            QPushButton:checked {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #e74c3c, stop:1 #c0392b);
                color: white;
            }
            QPushButton:pressed {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #c0392b, stop:1 #e74c3c);
            }
        """)
        playback_layout.addWidget(self.record_button)
        
        # Play/Pause button with icon
        self.play_button = QPushButton("Play")
        self.play_button.setIcon(QIcon.fromTheme("media-playback-start", QIcon("play.png")))
        self.play_button.setIconSize(QSize(24, 24))
        self.play_button.setEnabled(False)  # Disabled until recording exists
        self.play_button.setToolTip("Play/Pause video")
        self.play_button.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #3498db, stop:1 #2980b9);
                color: white;
                border: none;
                border-radius: 8px;
                padding: 10px 20px;
                font-weight: bold;
                min-width: 120px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #2980b9, stop:1 #3498db);
            }
            QPushButton:pressed {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #1abc9c, stop:1 #16a085);
            }
            QPushButton:disabled {
                background: #7f8c8d;
                color: #bdc3c7;
            }
        """)
        playback_layout.addWidget(self.play_button)
        
        # Stop button with icon
        self.stop_button = QPushButton("Stop")
        self.stop_button.setIcon(QIcon.fromTheme("media-playback-stop", QIcon("stop.png")))
        self.stop_button.setIconSize(QSize(24, 24))
        self.stop_button.setEnabled(False)
        self.stop_button.setToolTip("Stop video playback")
        self.stop_button.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #e74c3c, stop:1 #c0392b);
                color: white;
                border: none;
                border-radius: 8px;
                padding: 10px 20px;
                font-weight: bold;
                min-width: 120px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #c0392b, stop:1 #e74c3c);
            }
            QPushButton:pressed {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #a93226, stop:1 #cb4335);
            }
            QPushButton:disabled {
                background: #7f8c8d;
                color: #bdc3c7;
            }
        """)
        playback_layout.addWidget(self.stop_button)
        
        # Go Live button - add this to the playback controls section
        self.go_live_button = QPushButton("Go Live")
        self.go_live_button.setIcon(QIcon.fromTheme("go-jump", QIcon("live.png")))
        self.go_live_button.setIconSize(QSize(24, 24))
        self.go_live_button.setEnabled(False)  # Initially disabled
        self.go_live_button.setToolTip("Return to live video feed")
        self.go_live_button.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #e67e22, stop:1 #d35400);
                color: white;
                border: none;
                border-radius: 8px;
                padding: 10px 20px;
                font-weight: bold;
                min-width: 120px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #d35400, stop:1 #e67e22);
            }
            QPushButton:pressed {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #a04000, stop:1 #e67e22);
            }
            QPushButton:disabled {
                background: #7f8c8d;
                color: #bdc3c7;
            }
        """)
        playback_layout.addWidget(self.go_live_button)
        
        controls_layout.addLayout(playback_layout)
        
        # Speed control for video playback
        speed_layout = QHBoxLayout()
        speed_label = QLabel("Playback Speed:")
        speed_label.setStyleSheet("""
            QLabel {
                color: #1abc9c;
                font-weight: bold;
                font-size: 14px;
            }
        """)
        speed_layout.addWidget(speed_label)
        
        self.speed_combo = QComboBox()
        self.speed_combo.addItems(["0.25x", "0.5x", "1.0x", "1.5x", "2.0x"])
        self.speed_combo.setCurrentIndex(2)  # Default to 1.0x
        self.speed_combo.setStyleSheet("""
            QComboBox {
                background: #34495e;
                color: #ecf0f1;
                border: 1px solid #1abc9c;
                border-radius: 6px;
                padding: 6px 12px;
                min-width: 100px;
                font-size: 14px;
            }
            QComboBox::drop-down {
                border: 0px;
                width: 30px;
            }
            QComboBox::down-arrow {
                image: url(dropdown-arrow.png);
                width: 16px;
                height: 16px;
            }
            QComboBox QAbstractItemView {
                background: #34495e;
                color: #ecf0f1;
                selection-background-color: #1abc9c;
                selection-color: #2c3e50;
            }
        """)
        speed_layout.addWidget(self.speed_combo)
        
        controls_layout.addLayout(speed_layout)
        
        # Detection settings with modern styling
        settings_layout = QHBoxLayout()
        settings_layout.setSpacing(20)
        
        # Detection type label with styling
        detection_label = QLabel("Detection Type:")
        detection_label.setStyleSheet("""
            QLabel {
                color: #1abc9c;
                font-weight: bold;
                font-size: 14px;
            }
        """)
        settings_layout.addWidget(detection_label)
        
        # Detection combo box with styling
        self.detection_combo = QComboBox()
        self.detection_combo.addItems(["Face Detection", "Drone Detection", "Person Detection", "Vehicle Detection", "All Objects"])
        self.detection_combo.setToolTip("Select the type of objects to detect in the video feed")
        self.detection_combo.setStyleSheet("""
            QComboBox {
                background: #34495e;
                color: #ecf0f1;
                border: 1px solid #1abc9c;
                border-radius: 6px;
                padding: 6px 12px;
                min-width: 180px;
                font-size: 14px;
            }
            QComboBox::drop-down {
                border: 0px;
                width: 30px;
            }
            QComboBox::down-arrow {
                image: url(dropdown-arrow.png);
                width: 16px;
                height: 16px;
            }
            QComboBox QAbstractItemView {
                background: #34495e;
                color: #ecf0f1;
                selection-background-color: #1abc9c;
                selection-color: #2c3e50;
            }
        """)
        settings_layout.addWidget(self.detection_combo)
        
        # Sensitivity label with styling
        sensitivity_label = QLabel("Sensitivity:")
        sensitivity_label.setStyleSheet("""
            QLabel {
                color: #1abc9c;
                font-weight: bold;
                font-size: 14px;
                margin-left: 10px;
            }
        """)
        settings_layout.addWidget(sensitivity_label)
        
        # Sensitivity slider with styling
        self.sensitivity_slider = QSlider(Qt.Horizontal)
        self.sensitivity_slider.setMinimum(1)
        self.sensitivity_slider.setMaximum(10)
        self.sensitivity_slider.setValue(5)
        self.sensitivity_slider.setToolTip("Adjust detection sensitivity - higher values detect more objects but may increase false positives")
        self.sensitivity_slider.setStyleSheet("""
            QSlider::groove:horizontal {
                border: 1px solid #1abc9c;
                height: 10px;
                background: #34495e;
                margin: 0px;
                border-radius: 5px;
            }
            QSlider::handle:horizontal {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #1abc9c, stop:1 #16a085);
                border: 1px solid #16a085;
                width: 18px;
                margin: -4px 0;
                border-radius: 9px;
            }
            QSlider::sub-page:horizontal {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #1abc9c, stop:1 #16a085);
                border: 1px solid #1abc9c;
                height: 10px;
                border-radius: 5px;
            }
        """)
        self.sensitivity_slider.setMinimumWidth(150)
        settings_layout.addWidget(self.sensitivity_slider)
        
        controls_layout.addLayout(settings_layout)
        
        # Display options with modern styling
        options_layout = QHBoxLayout()
        options_layout.setSpacing(20)
        
        # Grid checkbox with styling
        self.grid_checkbox = QCheckBox("Show Grid")
        self.grid_checkbox.setChecked(True)
        self.grid_checkbox.setToolTip("Display a grid overlay on the video feed for better spatial reference")
        self.grid_checkbox.setStyleSheet("""
            QCheckBox {
                color: #1abc9c;
                font-size: 14px;
                font-weight: bold;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border: 2px solid #1abc9c;
                border-radius: 4px;
            }
            QCheckBox::indicator:checked {
                background-color: #1abc9c;
                image: url(checkmark.png);
            }
        """)
        options_layout.addWidget(self.grid_checkbox)
        
        # Info overlay checkbox with styling
        self.info_checkbox = QCheckBox("Show Info Overlay")
        self.info_checkbox.setChecked(True)
        self.info_checkbox.setToolTip("Display information overlay with detection details and timestamps")
        self.info_checkbox.setStyleSheet("""
            QCheckBox {
                color: #1abc9c;
                font-size: 14px;
                font-weight: bold;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border: 2px solid #1abc9c;
                border-radius: 4px;
            }
            QCheckBox::indicator:checked {
                background-color: #1abc9c;
                image: url(checkmark.png);
            }
        """)
        options_layout.addWidget(self.info_checkbox)
        
        # Tracking checkbox with styling
        self.tracking_checkbox = QCheckBox("Enable Tracking")
        self.tracking_checkbox.setChecked(True)
        self.tracking_checkbox.setToolTip("Enable object tracking to follow detected objects across frames")
        self.tracking_checkbox.setStyleSheet("""
            QCheckBox {
                color: #1abc9c;
                font-size: 14px;
                font-weight: bold;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border: 2px solid #1abc9c;
                border-radius: 4px;
            }
            QCheckBox::indicator:checked {
                background-color: #1abc9c;
                image: url(checkmark.png);
            }
        """)
        options_layout.addWidget(self.tracking_checkbox)
        
        controls_layout.addLayout(options_layout)
        
        left_layout.addWidget(controls_group)
        
        # Right panel with tabs for different functions
        right_panel = QTabWidget()
        self.right_panel = right_panel
        right_panel.setStyleSheet("QTabWidget::tab-bar { left: 10px; }")
        
        # Detections tab
        detections_tab = QWidget()
        detections_layout = QVBoxLayout(detections_tab)
        detections_layout.setContentsMargins(10, 10, 10, 10)
        detections_layout.setSpacing(14)
        
        # Calendar for date selection
        calendar_group = QGroupBox("Detection Calendar")
        calendar_layout = QVBoxLayout(calendar_group)
        calendar_layout.setSpacing(8)
        self.calendar = DetectionCalendar()
        self.calendar.setToolTip("Calendar showing dates with recorded detections - click a date to view its recordings")
        calendar_layout.addWidget(self.calendar)
        detections_layout.addWidget(calendar_group)
        
        # Detection list
        detection_list_group = QGroupBox("Detection Events")
        detection_list_layout = QVBoxLayout(detection_list_group)
        detection_list_layout.setSpacing(8)
        self.detection_list = QListWidget()
        self.detection_list.setToolTip("List of detection events - click an event to jump to that point in the recording")
        detection_list_layout.addWidget(self.detection_list)
        detections_layout.addWidget(detection_list_group)
        
        right_panel.addTab(detections_tab, "Detections")
        
        # Logs tab
        logs_tab = QWidget()
        logs_layout = QVBoxLayout(logs_tab)
        logs_layout.setContentsMargins(10, 10, 10, 10)
        logs_layout.setSpacing(10)
        
        # Log viewer
        self.log_viewer = QTextEdit()
        self.log_viewer.setReadOnly(True)
        self.log_viewer.setToolTip("System log messages showing application events and status updates")
        logs_layout.addWidget(QLabel("System Logs"))
        logs_layout.addWidget(self.log_viewer)
        # Add Clear Logs button
        self.clear_logs_button = QPushButton("Clear Logs")
        self.clear_logs_button.setToolTip("Clear all log messages from the display")
        self.clear_logs_button.clicked.connect(self.clear_logs)
        logs_layout.addWidget(self.clear_logs_button)
        
        right_panel.addTab(logs_tab, "Logs")
        
        # Alerts tab
        alerts_tab = QWidget()
        alerts_layout = QVBoxLayout(alerts_tab)
        alerts_layout.setContentsMargins(10, 10, 10, 10)
        alerts_layout.setSpacing(10)
        
        # Alert panel
        self.alert_panel = AlertWidget()
        self.alert_panel.setToolTip("Real-time alerts for important detection events and system notifications")
        alerts_layout.addWidget(QLabel("Live Alerts"))
        alerts_layout.addWidget(self.alert_panel)
        

        
        right_panel.addTab(alerts_tab, "Alerts")
        
        # Settings tab
        settings_tab = QWidget()
        settings_layout = QVBoxLayout(settings_tab)
        settings_layout.setContentsMargins(10, 10, 10, 10)
        settings_layout.setSpacing(14)
        
        # Camera settings
        camera_settings_group = QGroupBox("Camera Settings")
        camera_settings_group.setToolTip("Configure camera source, resolution, and frame rate settings")
        camera_settings_layout = QGridLayout(camera_settings_group)
        camera_settings_layout.setHorizontalSpacing(16)
        camera_settings_layout.setVerticalSpacing(10)
        
        camera_settings_layout.addWidget(QLabel("Camera Source:"), 0, 0)
        self.camera_source = QComboBox()
        self.camera_source.addItems(["Webcam", "IP Camera", "RTSP Stream", "Video File"])
        self.camera_source.setToolTip("Select the source of video input for the surveillance system")
        camera_settings_layout.addWidget(self.camera_source, 0, 1)
        
        camera_settings_layout.addWidget(QLabel("Resolution:"), 1, 0)
        self.resolution_combo = QComboBox()
        self.resolution_combo.addItems(["640x480", "1280x720", "1920x1080"])
        self.resolution_combo.setToolTip("Select the resolution for video capture and display")
        camera_settings_layout.addWidget(self.resolution_combo, 1, 1)
        
        camera_settings_layout.addWidget(QLabel("Frame Rate:"), 2, 0)
        self.fps_spinbox = QSpinBox()
        self.fps_spinbox.setRange(1, 60)
        self.fps_spinbox.setValue(30)
        self.fps_spinbox.setToolTip("Set the frames per second for video capture (higher values provide smoother video but require more processing power)")
        camera_settings_layout.addWidget(self.fps_spinbox, 2, 1)
        
        # Add Apply Settings button
        self.apply_settings_button = QPushButton("Apply Settings")
        self.apply_settings_button.setToolTip("Apply camera settings to current detection and recording")
        camera_settings_layout.addWidget(self.apply_settings_button, 3, 0, 1, 2)
        
        settings_layout.addWidget(camera_settings_group)
        
        # Detection settings
        detection_settings_group = QGroupBox("Detection Settings")
        detection_settings_group.setToolTip("Configure AI model and detection parameters for object recognition")
        detection_settings_layout = QGridLayout(detection_settings_group)
        detection_settings_layout.setHorizontalSpacing(16)
        detection_settings_layout.setVerticalSpacing(10)
        
        detection_settings_layout.addWidget(QLabel("Detection Model:"), 0, 0)
        self.model_combo = QComboBox()
        self.model_combo.addItems(["Haar Cascade", "YOLO", "SSD MobileNet", "Custom Model"])
        self.model_combo.setToolTip("Select the AI model used for object detection - different models have different capabilities and performance characteristics")
        detection_settings_layout.addWidget(self.model_combo, 0, 1)
        
        detection_settings_layout.addWidget(QLabel("Confidence Threshold:"), 1, 0)
        self.confidence_slider = QSlider(Qt.Horizontal)
        self.confidence_slider.setRange(1, 100)
        self.confidence_slider.setValue(50)
        self.confidence_slider.setToolTip("Set the minimum confidence threshold for detection - higher values reduce false positives but may miss some objects")
        detection_settings_layout.addWidget(self.confidence_slider, 1, 1)
        
        detection_settings_layout.addWidget(QLabel("Non-Maximum Suppression:"), 2, 0)
        self.nms_slider = QSlider(Qt.Horizontal)
        self.nms_slider.setRange(1, 100)
        self.nms_slider.setValue(50)
        self.nms_slider.setToolTip("Adjust Non-Maximum Suppression threshold - controls how overlapping detection boxes are merged")
        detection_settings_layout.addWidget(self.nms_slider, 2, 1)
        
        settings_layout.addWidget(detection_settings_group)
        
        # Storage settings
        storage_settings_group = QGroupBox("Storage Settings")
        storage_settings_group.setToolTip("Configure where recordings are saved and how long they are kept")
        storage_settings_layout = QGridLayout(storage_settings_group)
        storage_settings_layout.setHorizontalSpacing(16)
        storage_settings_layout.setVerticalSpacing(10)
        
        storage_settings_layout.addWidget(QLabel("Storage Path:"), 0, 0)
        self.storage_path = QLabel("./recordings")
        storage_settings_layout.addWidget(self.storage_path, 0, 1)
        
        self.browse_button = QPushButton("Browse")
        self.browse_button.setToolTip("Select a folder where recordings will be saved")
        storage_settings_layout.addWidget(self.browse_button, 0, 2)
        
        storage_settings_layout.addWidget(QLabel("Auto Delete After:"), 1, 0)
        self.auto_delete_days = QSpinBox()
        self.auto_delete_days.setRange(0, 365)
        self.auto_delete_days.setValue(30)
        self.auto_delete_days.setSpecialValueText("Never")
        self.auto_delete_days.setToolTip("Automatically delete recordings older than the specified number of days (0 = never delete)")
        storage_settings_layout.addWidget(self.auto_delete_days, 1, 1)
        storage_settings_layout.addWidget(QLabel("days"), 1, 2)
        
        # Add recording mode options
        storage_settings_layout.addWidget(QLabel("Recording Mode:"), 2, 0)
        recording_mode_layout = QHBoxLayout()
        self.recording_mode_group = QButtonGroup(self)
        
        self.detection_recording_radio = QRadioButton("On Object Detection")
        self.detection_recording_radio.setToolTip("Record only when objects are detected (current behavior)")
        self.detection_recording_radio.setChecked(True)
        self.recording_mode_group.addButton(self.detection_recording_radio)
        recording_mode_layout.addWidget(self.detection_recording_radio)
        
        self.continuous_recording_radio = QRadioButton("Continuous (24h)")
        self.continuous_recording_radio.setToolTip("Record continuously regardless of object detection")
        self.recording_mode_group.addButton(self.continuous_recording_radio)
        recording_mode_layout.addWidget(self.continuous_recording_radio)
        
        storage_settings_layout.addLayout(recording_mode_layout, 2, 1, 1, 2)
        
        settings_layout.addWidget(storage_settings_group)
        
        # Recording Naming Options
        recording_naming_group = QGroupBox("Recording Naming Options")
        recording_naming_group.setToolTip("Configure how recording files are named and organized")
        recording_naming_layout = QGridLayout(recording_naming_group)
        recording_naming_layout.setHorizontalSpacing(16)
        recording_naming_layout.setVerticalSpacing(10)
        
        recording_naming_layout.addWidget(QLabel("Naming Format:"), 0, 0)
        self.naming_format_combo = QComboBox()
        self.naming_format_combo.addItems(["Default (recording_YYYYMMDD_HHMMSS)", 
                                          "Date-Time (YYYY-MM-DD_HH-MM-SS)", 
                                          "Custom Format",
                                          "Simple Name (prefix only)"])
        self.naming_format_combo.setToolTip("Select the naming convention for recordings")
        self.naming_format_combo.currentIndexChanged.connect(self.update_naming_format_display)
        recording_naming_layout.addWidget(self.naming_format_combo, 0, 1, 1, 2)
        
        recording_naming_layout.addWidget(QLabel("Custom Format:"), 1, 0)
        self.custom_format_edit = QLineEdit("recording_%Y%m%d_%H%M%S")
        self.custom_format_edit.setToolTip("Enter a custom format using these placeholders:\n%Y: Year, %m: Month, %d: Day\n%H: Hour, %M: Minute, %S: Second")
        self.custom_format_edit.setEnabled(False)
        recording_naming_layout.addWidget(self.custom_format_edit, 1, 1, 1, 2)
        
        recording_naming_layout.addWidget(QLabel("Add Prefix:"), 2, 0)
        self.prefix_edit = QLineEdit("")
        self.prefix_edit.setToolTip("Add a prefix to the recording filename")
        recording_naming_layout.addWidget(self.prefix_edit, 2, 1, 1, 2)
        
        recording_naming_layout.addWidget(QLabel("Preview:"), 3, 0)
        self.naming_preview = QLabel("recording_20230101_120000.mp4")
        self.naming_preview.setStyleSheet("color: #00b894; font-style: italic;")
        self.naming_preview.setToolTip("Preview of how the recording filename will appear")
        recording_naming_layout.addWidget(self.naming_preview, 3, 1, 1, 2)
        
        settings_layout.addWidget(recording_naming_group)
        
        right_panel.addTab(settings_tab, "Settings")
        
        # Add panels to splitter
        content_splitter.addWidget(left_panel)
        content_splitter.addWidget(right_panel)
        content_splitter.setSizes([700, 500])
        
        main_layout.addWidget(content_splitter)
        
        # Initialize camera and detection related attributes
        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        
        # Load face detection model
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        
        # Initialize drone detection (placeholder for actual model)
        self.drone_detector_initialized = False
        
        # Detection data
        self.detected_frames = []
        self.detection_frame_indices = []
        self.detection_timestamps = []
        self.detection_video = 'detections.mp4'
        self.detections_data_file = 'detections.json'
        self.playback_mode = False
        self.recording = None
        self.is_recording = False
        self.frame_count = 0
        self.current_recording_file = None
        self.total_frames = 0
        self.last_detection_time = None
        self.no_detection_threshold = 5  # seconds to wait after no detection before stopping recording
        self.continuous_recording_mode = False  # Flag to track if we're in continuous recording mode
        
        # Initialize buffer for 5-minute video storage
        self.buffer_size = 9000  # 5 minutes at 30fps
        self.frame_buffer = []
        self.buffer_timestamps = []
        
        # Create logs directory if it doesn't exist
        self.logs_dir = "logs"
        if not os.path.exists(self.logs_dir):
            os.makedirs(self.logs_dir)
            
        # Create recordings directory if it doesn't exist
        self.recordings_dir = "recordings"
        if not os.path.exists(self.recordings_dir):
            os.makedirs(self.recordings_dir)
            
        # Connect signals to slots
        self.connect_signals()
        
        # Scan existing date folders and mark them in the calendar
        self.scan_existing_recordings()
        
        # Initialize with a log message
        self.log_message("VIPERS Surveillance System initialized")
        self.alert_panel.add_alert("System ready for operation", "info")
        
        # Ensure tab text is not elided
        # Removed elide-mode property as it's not supported in PyQt5
        self.right_panel.setStyleSheet(self.right_panel.styleSheet())
        
    def load_svg_icon(self, icon_name, size=24):
        """Load an SVG icon and convert it to a QIcon"""
        # Check if the icon exists in the assets directory
        icon_path = f"assets/{icon_name}"
        if os.path.exists(icon_path):
            return QIcon(icon_path)
        
        # If the file doesn't exist, create a colored square as a placeholder
        pixmap = QPixmap(size, size)
        pixmap.fill(QColor(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)))
        return QIcon(pixmap)
        
    def load_svg_icon(self, svg_path, size=None, width=None, height=None):
        """Load an SVG file as a QIcon with specified size"""
        if os.path.exists(svg_path):
            icon = QIcon(svg_path)
        else:
            # Try to find in the assets directory
            asset_path = os.path.join("assets", svg_path)
            if os.path.exists(asset_path):
                icon = QIcon(asset_path)
            else:
                print(f"Warning: Icon not found: {svg_path}")
                return QIcon()
        
        # Handle different size parameter formats
        if size is not None:
            if isinstance(size, QSize):
                icon_size = size
            elif isinstance(size, int):
                icon_size = QSize(size, size)
            else:
                icon_size = QSize(24, 24)  # Default size
        elif width is not None and height is not None:
            icon_size = QSize(width, height)
        else:
            icon_size = QSize(24, 24)  # Default size
        
        return icon
    
    def create_menu_bar(self):
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("File")
        
        open_action = QAction(self.load_svg_icon("open-icon.svg", 24), "Open Video", self)
        open_action.triggered.connect(self.open_video_file)
        file_menu.addAction(open_action)
        
        save_action = QAction(self.load_svg_icon("save-icon.svg", 24), "Save Current Frame", self)
        save_action.triggered.connect(self.save_current_frame)
        file_menu.addAction(save_action)
        
        export_action = QAction(self.load_svg_icon("export-icon.svg", 24), "Export Detections", self)
        export_action.triggered.connect(self.export_detections)
        file_menu.addAction(export_action)
        
        file_menu.addSeparator()
        
        exit_action = QAction(self.load_svg_icon("exit-icon.svg", 24), "Exit", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # View menu
        view_menu = menubar.addMenu("View")
        
        # Theme submenu
        theme_menu = view_menu.addMenu("Theme")
        
        self.dark_theme_action = QAction("Dark Theme", self)
        self.dark_theme_action.setCheckable(True)
        self.dark_theme_action.setChecked(True)  # Default is dark theme
        self.dark_theme_action.triggered.connect(lambda: self.change_theme("dark"))
        theme_menu.addAction(self.dark_theme_action)
        
        self.light_theme_action = QAction("Light Theme", self)
        self.light_theme_action.setCheckable(True)
        self.light_theme_action.triggered.connect(lambda: self.change_theme("light"))
        theme_menu.addAction(self.light_theme_action)
        
        # Tools menu
        tools_menu = menubar.addMenu("Tools")
        
        analyze_action = QAction(self.load_svg_icon("analyze-icon.svg", 24), "Analyze Video", self)
        analyze_action.triggered.connect(self.analyze_video)
        tools_menu.addAction(analyze_action)
        
        generate_report_action = QAction(self.load_svg_icon("report-icon.svg", 24), "Generate Report", self)
        generate_report_action.triggered.connect(self.generate_report)
        tools_menu.addAction(generate_report_action)
        
        # Help menu
        help_menu = menubar.addMenu("Help")
        
        about_action = QAction(self.load_svg_icon("about-icon.svg", 24), "About VIPERS", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)
        
    def change_theme(self, theme):
        # Update theme actions
        if theme == "dark":
            self.dark_theme_action.setChecked(True)
            self.light_theme_action.setChecked(False)
        else:  # light theme
            self.dark_theme_action.setChecked(False)
            self.light_theme_action.setChecked(True)
        
        # Update video frames
        self.video_frame.set_theme(theme)
        
        # Check if attributes exist before calling methods on them
        if hasattr(self, 'thermal_frame'):
            self.thermal_frame.set_theme(theme)
        if hasattr(self, 'detection_frame'):
            self.detection_frame.set_theme(theme)
            
        # Update detection slider theme
        if hasattr(self, 'video_slider'):
            self.video_slider.theme = theme
            self.video_slider.update_style()
        
        # Update main window style
        if theme == "dark":
            self.setStyleSheet("""
                QMainWindow, QDialog {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #2d3436, stop:1 #1e272e);
                    color: #ecf0f1;
                }
                QTabWidget::pane {
                    border: 1.5px solid #00a885;
                    background-color: #2d3436;
                    border-radius: 8px;
                }
                QTabBar::tab {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #34495e, stop:1 #2c3e50);
                    color: #ecf0f1;
                    padding: 10px 20px;
                    margin-right: 4px;
                    border-top-left-radius: 8px;
                    border-top-right-radius: 8px;
                    font-weight: 500;
                }
                QTabBar::tab:selected {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #00b894, stop:1 #00a885);
                    color: white;
                    border-bottom: 3px solid #00a885;
                }
                QTabBar::tab:hover:!selected {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #3d5a73, stop:1 #34495e);
                }
                QGroupBox {
                    border: 1.5px solid #00a885;
                    border-radius: 8px;
                    margin-top: 12px;
                    padding-top: 16px;
                    color: #ecf0f1;
                    background-color: rgba(30, 39, 46, 0.7);
                }
                QGroupBox::title {
                    subcontrol-origin: margin;
                    subcontrol-position: top center;
                    padding: 0 8px;
                    color: #00a885;
                    font-weight: bold;
                }
                QLabel {
                    color: #ecf0f1;
                    font-weight: 500;
                }
                QCheckBox {
                    color: #ecf0f1;
                    spacing: 8px;
                }
                QCheckBox::indicator {
                    width: 18px;
                    height: 18px;
                    border-radius: 4px;
                }
                QCheckBox::indicator:checked {
                    background-color: #00a885;
                    border: 2px solid #00a885;
                }
                QRadioButton {
                    color: #ecf0f1;
                    spacing: 8px;
                }
                QRadioButton::indicator {
                    width: 18px;
                    height: 18px;
                    border-radius: 9px;
                }
                QRadioButton::indicator:checked {
                    background-color: #00a885;
                    border: 2px solid #00a885;
                }
                QPushButton {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #00b894, stop:1 #00a885);
                    color: white;
                    border: none;
                    border-radius: 8px;
                    padding: 8px 24px;
                    font-weight: bold;
                }
                QPushButton:hover {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #00cec9, stop:1 #00b894);
                }
                QPushButton:pressed {
                    background: #00a885;
                }
                QComboBox {
                    background-color: #1e272e;
                    color: #ecf0f1;
                    border: 1.5px solid #00a885;
                    border-radius: 6px;
                    padding: 6px 10px;
                    min-height: 30px;
                }
                QComboBox::drop-down {
                    subcontrol-origin: padding;
                    subcontrol-position: right center;
                    width: 20px;
                    border-left: 1px solid #00a885;
                }
                QComboBox QAbstractItemView {
                    background-color: #1e272e;
                    border: 1px solid #00a885;
                    border-radius: 4px;
                    selection-background-color: #00a885;
                    selection-color: white;
                }
                QLineEdit, QTextEdit, QListWidget {
                    background-color: #1e272e;
                    color: #ecf0f1;
                    border: 1.5px solid #00a885;
                    border-radius: 6px;
                    padding: 6px 10px;
                    selection-background-color: #00a885;
                    selection-color: white;
                }
                QSlider::groove:horizontal {
                    border: 1px solid #00a885;
                    height: 10px;
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #34495e, stop:1 #2c3e50);
                    margin: 2px 0;
                    border-radius: 5px;
                }
                QSlider::handle:horizontal {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #00b894, stop:1 #00a885);
                    border: 1px solid #00a885;
                    width: 18px;
                    margin: -4px 0;
                    border-radius: 9px;
                }
                QMenuBar {
                    background-color: #1e272e;
                    color: #ecf0f1;
                    border-bottom: 1px solid #34495e;
                }
                QMenuBar::item {
                    padding: 6px 10px;
                    background: transparent;
                }
                QMenuBar::item:selected {
                    background-color: #00a885;
                    color: white;
                    border-radius: 4px;
                }
                QMenu {
                    background-color: #1e272e;
                    color: #ecf0f1;
                    border: 1px solid #00a885;
                    border-radius: 6px;
                    padding: 5px;
                }
                QMenu::item {
                    padding: 6px 25px 6px 20px;
                    border-radius: 4px;
                }
                QMenu::item:selected {
                    background-color: #00a885;
                    color: white;
                }
                QStatusBar {
                    background-color: #1e272e;
                    color: #ecf0f1;
                    border-top: 1px solid #34495e;
                }
                QScrollBar:vertical {
                    border: none;
                    background: #2d3436;
                    width: 12px;
                    margin: 16px 0 16px 0;
                    border-radius: 6px;
                }
                QScrollBar::handle:vertical {
                    background: #00a885;
                    min-height: 20px;
                    border-radius: 6px;
                }
                QScrollBar::handle:vertical:hover {
                    background: #00c49c;
                }
                QScrollBar::handle:vertical:hover {
                    background: #00c49c;
                }
                QScrollBar::handle:vertical:hover {
                    background: #00c49c;
                }
                QScrollBar::add-line:vertical {
                    border: none;
                    background: #2d3436;
                    height: 16px;
                    border-bottom-left-radius: 6px;
                    border-bottom-right-radius: 6px;
                    subcontrol-position: bottom;
                    subcontrol-origin: margin;
                }
                QScrollBar::sub-line:vertical {
                    border: none;
                    background: #2d3436;
                    height: 16px;
                    border-top-left-radius: 6px;
                    border-top-right-radius: 6px;
                    subcontrol-position: top;
                    subcontrol-origin: margin;
                }
                QScrollBar::up-arrow:vertical, QScrollBar::down-arrow:vertical {
                    background: #00a885;
                    width: 8px;
                    height: 8px;
                }
                QScrollBar::up-arrow:vertical:hover, QScrollBar::down-arrow:vertical:hover {
                    background: #00c49c;
                }
                QScrollBar::up-arrow:vertical:hover, QScrollBar::down-arrow:vertical:hover {
                    background: #00c49c;
                }
                QScrollBar::up-arrow:vertical:hover, QScrollBar::down-arrow:vertical:hover {
                    background: #00c49c;
                }
                QScrollBar::up-arrow:vertical:hover, QScrollBar::down-arrow:vertical:hover {
                    background: #00c49c;
                }
                QScrollBar:horizontal {
                    border: none;
                    background: #2d3436;
                    height: 12px;
                    margin: 0 16px 0 16px;
                    border-radius: 6px;
                }
                QScrollBar::handle:horizontal {
                    background: #00a885;
                    min-width: 20px;
                    border-radius: 6px;
                }
                QScrollBar::handle:horizontal:hover {
                    background: #00c49c;
                }
                QScrollBar::handle:horizontal:hover {
                    background: #00c49c;
                }
                QScrollBar::handle:horizontal:hover {
                    background: #00c49c;
                }
                QScrollBar::handle:horizontal:hover {
                    background: #00c49c;
                }
                QScrollBar::add-line:horizontal {
                    border: none;
                    background: #2d3436;
                    width: 16px;
                    border-top-right-radius: 6px;
                    border-bottom-right-radius: 6px;
                    subcontrol-position: right;
                    subcontrol-origin: margin;
                }
                QScrollBar::sub-line:horizontal {
                    border: none;
                    background: #2d3436;
                    width: 16px;
                    border-top-left-radius: 6px;
                    border-bottom-left-radius: 6px;
                    subcontrol-position: left;
                    subcontrol-origin: margin;
                }
                QScrollBar::left-arrow:horizontal, QScrollBar::right-arrow:horizontal {
                    background: #00a885;
                    width: 8px;
                    height: 8px;
                }
                QScrollBar::left-arrow:horizontal:hover, QScrollBar::right-arrow:horizontal:hover {
                    background: #00c49c;
                }
                QScrollBar::left-arrow:horizontal:hover, QScrollBar::right-arrow:horizontal:hover {
                    background: #00c49c;
                }
                QScrollBar::left-arrow:horizontal:hover, QScrollBar::right-arrow:horizontal:hover {
                    background: #00c49c;
                }
                QScrollBar::left-arrow:horizontal:hover, QScrollBar::right-arrow:horizontal:hover {
                    background: #00c49c;
                }
            """)
        else:  # light theme
            self.setStyleSheet("""
                QMainWindow, QDialog {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #f0f7fa, stop:1 #e8f4f8);
                    color: #2c3e50;
                }
                QTabWidget::pane {
                    border: 1.5px solid #00a885;
                    background-color: #ffffff;
                    border-radius: 8px;
                }
                QTabBar::tab {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #e8f4f8, stop:1 #d4e6f0);
                    color: #2c3e50;
                    padding: 10px 20px;
                    margin-right: 4px;
                    border-top-left-radius: 8px;
                    border-top-right-radius: 8px;
                    font-weight: 500;
                }
                QTabBar::tab:selected {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #00b894, stop:1 #00a885);
                    color: white;
                    border-bottom: 3px solid #00a885;
                }
                QTabBar::tab:hover:!selected {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #d4e6f0, stop:1 #c4dbe8);
                }
                QGroupBox {
                    border: 1.5px solid #00a885;
                    border-radius: 8px;
                    margin-top: 12px;
                    padding-top: 16px;
                    color: #2c3e50;
                    background-color: rgba(255, 255, 255, 0.7);
                }
                QGroupBox::title {
                    subcontrol-origin: margin;
                    subcontrol-position: top center;
                    padding: 0 8px;
                    color: #00a885;
                    font-weight: bold;
                }
                QLabel {
                    color: #2c3e50;
                    font-weight: 500;
                }
                QCheckBox {
                    color: #2c3e50;
                    spacing: 8px;
                }
                QCheckBox::indicator {
                    width: 18px;
                    height: 18px;
                    border-radius: 4px;
                }
                QCheckBox::indicator:checked {
                    background-color: #00a885;
                    border: 2px solid #00a885;
                }
                QRadioButton {
                    color: #2c3e50;
                    spacing: 8px;
                }
                QRadioButton::indicator {
                    width: 18px;
                    height: 18px;
                    border-radius: 9px;
                }
                QRadioButton::indicator:checked {
                    background-color: #00a885;
                    border: 2px solid #00a885;
                }
                QPushButton {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #00b894, stop:1 #00a885);
                    color: white;
                    border: none;
                    border-radius: 8px;
                    padding: 8px 24px;
                    font-weight: bold;
                }
                QPushButton:hover {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #00cec9, stop:1 #00b894);
                }
                QPushButton:pressed {
                    background: #00a885;
                }
                QComboBox {
                    background-color: #ffffff;
                    color: #2c3e50;
                    border: 1.5px solid #00a885;
                    border-radius: 6px;
                    padding: 6px 10px;
                    min-height: 30px;
                }
                QComboBox::drop-down {
                    subcontrol-origin: padding;
                    subcontrol-position: right center;
                    width: 20px;
                    border-left: 1px solid #00a885;
                }
                QComboBox QAbstractItemView {
                    background-color: #ffffff;
                    border: 1px solid #00a885;
                    border-radius: 4px;
                    selection-background-color: #00a885;
                    selection-color: white;
                }
                QLineEdit, QTextEdit, QListWidget {
                    background-color: #ffffff;
                    color: #2c3e50;
                    border: 1.5px solid #00a885;
                    border-radius: 6px;
                    padding: 6px 10px;
                    selection-background-color: #00a885;
                    selection-color: white;
                }
                QSlider::groove:horizontal {
                    border: 1px solid #00a885;
                    height: 10px;
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #e8f4f8, stop:1 #d4e6f0);
                    margin: 2px 0;
                    border-radius: 5px;
                }
                QSlider::handle:horizontal {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #00b894, stop:1 #00a885);
                    border: 1px solid #00a885;
                    width: 18px;
                    margin: -4px 0;
                    border-radius: 9px;
                }
                QMenuBar {
                    background-color: #f0f7fa;
                    color: #2c3e50;
                    border-bottom: 1px solid #d4e6f0;
                }
                QMenuBar::item {
                    padding: 6px 10px;
                    background: transparent;
                }
                QMenuBar::item:selected {
                    background-color: #00a885;
                    color: white;
                    border-radius: 4px;
                }
                QMenu {
                    background-color: #ffffff;
                    color: #2c3e50;
                    border: 1px solid #00a885;
                    border-radius: 6px;
                    padding: 5px;
                }
                QMenu::item {
                    padding: 6px 25px 6px 20px;
                    border-radius: 4px;
                }
                QMenu::item:selected {
                    background-color: #00a885;
                    color: white;
                }
                QStatusBar {
                    background-color: #f0f7fa;
                    color: #2c3e50;
                    border-top: 1px solid #d4e6f0;
                }
                QScrollBar:vertical {
                    border: none;
                    background: #f0f7fa;
                    width: 12px;
                    margin: 16px 0 16px 0;
                    border-radius: 6px;
                }
                QScrollBar::handle:vertical {
                    background: #00a885;
                    min-height: 20px;
                    border-radius: 6px;
                }
                QScrollBar::add-line:vertical {
                    border: none;
                    background: #f0f7fa;
                    height: 16px;
                    border-bottom-left-radius: 6px;
                    border-bottom-right-radius: 6px;
                    subcontrol-position: bottom;
                    subcontrol-origin: margin;
                }
                QScrollBar::sub-line:vertical {
                    border: none;
                    background: #f0f7fa;
                    height: 16px;
                    border-top-left-radius: 6px;
                    border-top-right-radius: 6px;
                    subcontrol-position: top;
                    subcontrol-origin: margin;
                }
                QScrollBar::up-arrow:vertical, QScrollBar::down-arrow:vertical {
                    background: #00a885;
                    width: 8px;
                    height: 8px;
                }
                QScrollBar:horizontal {
                    border: none;
                    background: #f0f7fa;
                    height: 12px;
                    margin: 0 16px 0 16px;
                    border-radius: 6px;
                }
                QScrollBar::handle:horizontal {
                    background: #00a885;
                    min-width: 20px;
                    border-radius: 6px;
                }
                QScrollBar::add-line:horizontal {
                    border: none;
                    background: #f0f7fa;
                    width: 16px;
                    border-top-right-radius: 6px;
                    border-bottom-right-radius: 6px;
                    subcontrol-position: right;
                    subcontrol-origin: margin;
                }
                QScrollBar::sub-line:horizontal {
                    border: none;
                    background: #f0f7fa;
                    width: 16px;
                    border-top-left-radius: 6px;
                    border-bottom-left-radius: 6px;
                    subcontrol-position: left;
                    subcontrol-origin: margin;
                }
                QScrollBar::left-arrow:horizontal, QScrollBar::right-arrow:horizontal {
                    background: #00a885;
                    width: 8px;
                    height: 8px;
                }
            """)
        
        # Update title label
        if theme == "dark":
            self.title_label.setStyleSheet("""
                font-size: 28px; 
                font-weight: bold; 
                color: #00b894; 
                font-family: 'Segoe UI', Arial, sans-serif; 
                letter-spacing: 1.2px;
                padding: 5px;
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 rgba(30,39,46,0.8), stop:1 rgba(45,52,54,0.9));
                border-radius: 8px;
            """)
        else:  # light theme
            self.title_label.setStyleSheet("""
                font-size: 28px; 
                font-weight: bold; 
                color: #00a885; 
                font-family: 'Segoe UI', Arial, sans-serif; 
                letter-spacing: 1.2px;
                padding: 5px;
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 rgba(240,247,250,0.8), stop:1 rgba(255,255,255,0.9));
                border-radius: 8px;
            """)
        
        # Log theme change
        self.log_message(f"Theme changed to {theme}")
        self.statusBar.showMessage(f"Theme changed to {theme.capitalize()}")
        
    def create_toolbar(self):
        toolbar = QToolBar("Main Toolbar")
        toolbar.setIconSize(QSize(24, 24))
        self.addToolBar(toolbar)
        # Remove duplicate controls: Start Detection, Record, Play, Stop
        # Only keep screenshot and settings in the toolbar
        screenshot_action = QAction(self.load_svg_icon("screenshot-icon.svg", 24), "Screenshot", self)
        screenshot_action.triggered.connect(self.save_current_frame)
        toolbar.addAction(screenshot_action)
        toolbar.addSeparator()
        settings_action = QAction(self.load_svg_icon("settings-icon.svg", 24), "Settings", self)
        settings_action.triggered.connect(lambda: self.right_panel.setCurrentIndex(3))
        toolbar.addAction(settings_action)
        
    def connect_signals(self):
        # Connect buttons to methods
        self.start_stop_button.clicked.connect(self.start_detection)
        self.record_button.clicked.connect(self.toggle_recording)
        self.play_button.clicked.connect(self.play_video)
        self.stop_button.clicked.connect(self.stop_video)
        self.video_slider.sliderMoved.connect(self.seek_video)
        self.video_slider.clicked.connect(self.seek_video)
        self.go_live_button.clicked.connect(self.go_live)  # Connect Go Live button
        self.apply_settings_button.clicked.connect(self.apply_camera_settings)  # Connect Apply Settings button
        
        # Connect log viewer to click handler
        self.log_viewer.mousePressEvent = self.log_viewer_clicked
        
        # Connect checkboxes
        self.grid_checkbox.stateChanged.connect(self.toggle_grid)
        self.info_checkbox.stateChanged.connect(self.toggle_info_overlay)
        
        # Connect mode radio buttons
        self.live_radio.toggled.connect(self.mode_changed)
        self.playback_radio.toggled.connect(self.mode_changed)
        self.analysis_radio.toggled.connect(self.mode_changed)
        
        # Connect recording mode radio buttons
        self.detection_recording_radio.toggled.connect(self.recording_mode_changed)
        self.continuous_recording_radio.toggled.connect(self.recording_mode_changed)
        
        # Connect calendar
        self.calendar.date_clicked.connect(self.load_date_detections)
        
        # Connect recording naming options signals
        self.naming_format_combo.currentIndexChanged.connect(self.update_naming_format_display)
        self.custom_format_edit.textChanged.connect(self.update_naming_format_display)
        self.prefix_edit.textChanged.connect(self.update_naming_format_display)
        
        # Connect detection list
        self.detection_list.itemClicked.connect(self.jump_to_detection)
        
        # Connect camera source combo
        self.camera_source.currentIndexChanged.connect(self.camera_source_changed)
        
        # Connect speed combo box
        self.speed_combo.currentIndexChanged.connect(self.change_playback_speed)
        
        # Connect browse button
        self.browse_button.clicked.connect(self.browse_storage_path)
        
        # Connect apply settings button
        self.apply_settings_button.clicked.connect(self.apply_camera_settings)
        
    def start_detection(self):
        # Update UI first to give immediate feedback
        self.statusBar.showMessage("Starting detection...")
        QApplication.processEvents()  # Process events to update status bar
        
        # Clear playback history and detection points when starting detection
        if hasattr(self, 'video_slider'):
            self.video_slider.clear_playback_history()
            self.video_slider.set_detection_points([])
            QApplication.processEvents()  # Process events to update UI
            
        if self.cap is not None and self.cap.isOpened():
            # Stop current capture
            self.timer.stop()
            
            # Update UI to show we're stopping current capture
            self.start_stop_button.setText("Starting...")
            QApplication.processEvents()  # Process events to update UI
            
            # Properly release recording resources
            if self.is_recording and self.recording:
                try:
                    self.recording.release()
                except Exception as e:
                    self.log_message(f"Error releasing recording: {str(e)}", "error")
                self.recording = None
                self.is_recording = False
                self.record_button.setChecked(False)
                self.record_button.setText("Record")
                QApplication.processEvents()  # Process events to update UI
            
            # Release camera resources
            try:
                self.cap.release()
            except Exception as e:
                self.log_message(f"Error releasing camera: {str(e)}", "error")
            self.cap = None
            
            self.start_stop_button.setText("Start Detection")
            self.start_stop_button.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #1e272e, stop:1 #00b894);
                color: white;
                border: 1.5px solid #00a885;
            }
        """)
            self.log_message("Detection stopped")
            QApplication.processEvents()  # Process events to update UI
            return
        
        # Ask user for recording mode before starting detection
        reply = QMessageBox.question(self, "Recording Mode", 
                                   "Would you like to enable recording with detection?\n\nSelect 'Yes' for 24-hour continuous recording\nSelect 'No' for recording only when objects are detected\nSelect 'Cancel' for no automatic recording",
                                   QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
        
        # Set recording mode based on user selection
        start_recording = False
        if reply == QMessageBox.Yes:
            self.continuous_recording_mode = True
            self.continuous_recording_radio.setChecked(True)
            self.no_detection_threshold = float('inf')  # Never stop recording automatically
            start_recording = True
            self.log_message("Selected 24-hour continuous recording mode")
        elif reply == QMessageBox.No:
            self.continuous_recording_mode = False
            self.detection_recording_radio.setChecked(True)
            self.no_detection_threshold = 5  # Set to 5 seconds threshold for object detection recording
            start_recording = True
            self.log_message("Selected object detection recording mode")
        else:  # Cancel - no recording
            self.log_message("No automatic recording selected")
        
        # Start new capture
        try:
            # Try multiple camera indices if the default fails
            camera_indices = [0, 1, 2]  # Try first 3 camera indices
            success = False
            
            for idx in camera_indices:
                self.log_message(f"Attempting to open camera at index {idx}")
                self.cap = cv2.VideoCapture(idx)
                if self.cap.isOpened():
                    success = True
                    self.log_message(f"Successfully opened camera at index {idx}")
                    break
                else:
                    self.cap.release()
                    
            if not success:
                self.log_message("Error: Could not open any camera", "error")
                self.alert_panel.add_alert("Failed to open camera. Please check your camera connection.", "critical")
                self.cap = None
                return
                
            # Reset detection data
            self.detected_frames = []
            self.detection_frame_indices = []
            self.detection_timestamps = []
            self.start_time = datetime.datetime.now()
            self.frame_count = 0
            self.last_detection_time = None
            
            # Clear playback history in slider
            if hasattr(self, 'video_slider'):
                self.video_slider.clear_playback_history()
            
            # Reset timer connection if it was in playback mode
            if self.playback_mode:
                try:
                    self.timer.timeout.disconnect()
                except Exception:
                    pass  # Connection might not exist
                self.timer.timeout.connect(self.update_frame)
            
            # Initialize detection models based on selection
            selected_model = self.model_combo.currentText()
            
            # Save the current model selection
            self.current_model = selected_model
            
            # Make sure face cascade is loaded for Haar Cascade model
            if selected_model == "Haar Cascade" or selected_model not in ["YOLO"]:
                if self.face_cascade is None or self.face_cascade.empty():
                    self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
                    if self.face_cascade.empty():
                        self.log_message("Error: Failed to load face detection model", "error")
                        self.alert_panel.add_alert("Face detection model failed to load", "warning")
            
            # Initialize YOLOv8 model if selected
            if selected_model == "YOLO":
                try:
                    if not hasattr(self, 'yolo_detector') or self.yolo_detector is None:
                        self.yolo_detector = YOLOv8FaceDetector()
                        self.log_message("YOLOv8 face detection model loaded successfully")
                except Exception as e:
                    self.log_message(f"Error loading YOLOv8 model: {str(e)}", "error")
                    self.alert_panel.add_alert("YOLOv8 model failed to load", "warning")
            
            # Log the selected model
            self.log_message(f"Using {selected_model} detection model")
            self.alert_panel.add_alert(f"{selected_model} detection model activated", "info")
            
            # Start timer for frame updates with FPS from settings
            fps_value = self.fps_spinbox.value()
            ms_per_frame = int(1000 / fps_value)
            self.timer.start(ms_per_frame)  # Update based on selected FPS
            self.log_message(f"Detection started at {fps_value} FPS ({ms_per_frame}ms per frame)")
            self.start_stop_button.setText("Stop Detection")
            self.start_stop_button.setStyleSheet("""
                QPushButton {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #c0392b, stop:1 #e74c3c);
                    color: white;
                    border: 1.5px solid #e74c3c;
                }
            """)
            
            # Update UI
            self.video_slider.setEnabled(True)  # Enable slider for buffer scrubbing
            self.video_slider.setMaximum(self.buffer_size if hasattr(self, 'buffer_size') else 9000)
            self.video_slider.setValue(self.video_slider.maximum())  # Set to rightmost position
            self.go_live_button.setEnabled(False)  # Disable Go Live button in live mode
            self.play_button.setEnabled(False)
            self.playback_mode = False
            
            # Start recording if user selected a recording mode
            if start_recording and not self.is_recording:
                self.toggle_recording()  # Start recording automatically
                if self.continuous_recording_mode:
                    self.log_message("Continuous 24-hour recording started automatically")
                    self.alert_panel.add_alert("Continuous 24-hour recording started", "info")
                else:
                    self.log_message("Object detection recording started automatically")
                    self.alert_panel.add_alert("Object detection recording started", "info")
            
            # Update status
            self.statusBar.showMessage(f"Detection started: Camera {idx}, {self.detection_combo.currentText()}, Sensitivity {self.sensitivity_slider.value()}%")
            self.log_message("Detection started")
            self.alert_panel.add_alert("Detection started - Monitoring for objects", "info")
            
        except Exception as e:
            self.log_message(f"Error starting detection: {str(e)}", "error")
            self.alert_panel.add_alert("Failed to start detection", "critical")
            if self.cap:
                try:
                    self.cap.release()
                except:
                    pass
                self.cap = None
        
    def update_naming_format_display(self):
        """Update the naming format preview based on the selected format"""
        try:
            # Enable/disable custom format field based on selection
            self.custom_format_edit.setEnabled(self.naming_format_combo.currentText() == "Custom Format")
            
            # Get current date/time for preview
            now = datetime.datetime.now()
            
            # Get prefix if any
            prefix = self.prefix_edit.text().strip()
            
            # Generate filename based on selected format
            if self.naming_format_combo.currentIndex() == 0:  # Default
                if prefix and not prefix.endswith("_"):
                    prefix += "_"
                filename = f"{prefix}recording_{now.strftime('%Y%m%d_%H%M%S')}.mp4"
            elif self.naming_format_combo.currentIndex() == 1:  # Date-Time
                if prefix and not prefix.endswith("_"):
                    prefix += "_"
                filename = f"{prefix}{now.strftime('%Y-%m-%d_%H-%M-%S')}.mp4"
            elif self.naming_format_combo.currentIndex() == 2:  # Custom Format
                if prefix and not prefix.endswith("_"):
                    prefix += "_"
                custom_format = self.custom_format_edit.text()
                try:
                    filename = f"{prefix}{now.strftime(custom_format)}.mp4"
                except ValueError:
                    filename = "Invalid format - check syntax"
            else:  # Simple Name (prefix only)
                # Use just the prefix as the filename
                if not prefix:
                    filename = "recording.mp4"  # Default if no prefix is provided
                else:
                    filename = f"{prefix}.mp4"
            
            # Update preview label
            self.naming_preview.setText(filename)
        except Exception as e:
            self.log_message(f"Error updating naming preview: {str(e)}", "error")
            self.naming_preview.setText("Error in format")
    
    def get_recording_filename(self, now=None):
        """Generate a recording filename based on the selected naming format"""
        if now is None:
            now = datetime.datetime.now()
            
        # Get date string for folder
        date_str = now.strftime("%Y-%m-%d")
        
        # Get prefix if any
        prefix = self.prefix_edit.text().strip()
        
        # Generate filename based on selected format
        if self.naming_format_combo.currentIndex() == 0:  # Default
            if prefix and not prefix.endswith("_"):
                prefix += "_"
            filename = f"{prefix}recording_{now.strftime('%Y%m%d_%H%M%S')}.mp4"
        elif self.naming_format_combo.currentIndex() == 1:  # Date-Time
            if prefix and not prefix.endswith("_"):
                prefix += "_"
            filename = f"{prefix}{now.strftime('%Y-%m-%d_%H-%M-%S')}.mp4"
        elif self.naming_format_combo.currentIndex() == 2:  # Custom Format
            if prefix and not prefix.endswith("_"):
                prefix += "_"
            custom_format = self.custom_format_edit.text()
            try:
                filename = f"{prefix}{now.strftime(custom_format)}.mp4"
            except ValueError:
                # Fallback to default if custom format is invalid
                self.log_message("Invalid custom format, using default instead", "warning")
                filename = f"{prefix}recording_{now.strftime('%Y%m%d_%H%M%S')}.mp4"
        else:  # Simple Name (prefix only)
            # Use just the prefix as the filename
            if not prefix:
                filename = f"recording_{now.strftime('%Y%m%d_%H%M%S')}.mp4"  # Default if no prefix is provided
            else:
                filename = f"{prefix}.mp4"
        
        return date_str, filename
    
    def toggle_recording(self):
        if not self.cap or not self.cap.isOpened():
            self.log_message("Cannot record: No active camera")
            return
            
        # Update recording mode based on radio button selection
        self.continuous_recording_mode = self.continuous_recording_radio.isChecked()
            
        if self.is_recording:
            # Stop recording
            try:
                if self.recording:
                    self.recording.release()
                    self.recording = None
                self.is_recording = False
                self.record_button.setText("Record")
                
                if self.continuous_recording_mode:
                    self.log_message("Continuous recording stopped")
                    self.alert_panel.add_alert("Continuous recording stopped", "info")
                else:
                    self.log_message("Recording stopped")
                    self.alert_panel.add_alert("Recording stopped", "info")
                    
                self.video_frame.recording = False
                self.video_frame.update()
                # Ensure recording is completely reset
                self.current_recording_file = None
            except Exception as e:
                self.log_message(f"Error stopping recording: {str(e)}", "error")
                # Even if there's an error, try to reset the recording state
                self.recording = None
                self.is_recording = False
        else:
            # Ensure recordings directory exists
            if not os.path.exists(self.recordings_dir):
                os.makedirs(self.recordings_dir)
                
            # Start recording
            try:
                width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                
                # Generate filename with custom naming format
                now = datetime.datetime.now()
                date_str, filename = self.get_recording_filename(now)
                
                # Create date-wise folder
                date_folder = os.path.join(self.recordings_dir, date_str)
                if not os.path.exists(date_folder):
                    os.makedirs(date_folder)
                
                self.current_recording_file = os.path.join(date_folder, filename)
                
                # Add this date to the calendar
                qdate = QDate(now.year, now.month, now.day)
                self.calendar.add_detection_date(qdate)
                
                # Use the current FPS setting from the spinbox
                current_fps = self.fps_spinbox.value()
                self.recording = cv2.VideoWriter(
                    self.current_recording_file,
                    cv2.VideoWriter_fourcc(*'XVID'),
                    current_fps,
                    (width, height)
                )
                self.log_message(f"Recording at {current_fps} FPS")
                
                if not self.recording.isOpened():
                    self.log_message(f"Error: Failed to create video writer for {self.current_recording_file}", "error")
                    self.recording = None
                    return
                    
                self.is_recording = True
                self.record_button.setText("Stop Recording")
                
                if self.continuous_recording_mode:
                    self.log_message(f"Started continuous recording to {self.current_recording_file}")
                    self.alert_panel.add_alert("Continuous recording started", "info")
                else:
                    self.log_message(f"Started recording to {self.current_recording_file}")
                    self.alert_panel.add_alert("Recording started", "info")
                    
                self.video_frame.recording = True
                self.video_frame.update()
            except Exception as e:
                self.log_message(f"Error starting recording: {str(e)}", "error")
                if self.recording:
                    try:
                        self.recording.release()
                    except:
                        pass
                    self.recording = None
                self.is_recording = False
            
    def update_frame(self):
        if not self.cap or not self.cap.isOpened():
            return
            
        ret, frame = self.cap.read()
        if not ret:
            self.log_message("Error: Failed to capture frame", "error")
            self.timer.stop()
            # Properly release camera resources
            if self.cap:
                self.cap.release()
                self.cap = None
            return
            
        # Increment frame counter
        self.frame_count += 1
        
        # Store frame in buffer
        current_time = datetime.datetime.now()
        if len(self.frame_buffer) >= self.buffer_size:
            self.frame_buffer.pop(0)
            self.buffer_timestamps.pop(0)
        self.frame_buffer.append(frame.copy())
        self.buffer_timestamps.append(current_time)
        
        # Get selected detection model
        selected_model = self.model_combo.currentText()
        
        # Initialize detection boxes and labels
        detection_boxes = []
        detection_labels = []
        has_detection = False
        
        # Process frame for detections based on selected model
        if selected_model == "YOLO":
            # Use YOLO model for detection
            detected_objects, frame = self.detect_with_yolo(frame)
            
            # Process YOLO detections
            if detected_objects and len(detected_objects) > 0:
                has_detection = True
                
                for obj in detected_objects:
                    x, y, w, h = obj['box']
                    label = obj['label']
                    confidence = obj['confidence']
                    
                    # Convert to relative coordinates for storage
                    rel_x = x / frame.shape[1]
                    rel_y = y / frame.shape[0]
                    rel_w = w / frame.shape[1]
                    rel_h = h / frame.shape[0]
                    
                    detection_boxes.append((rel_x, rel_y, rel_w, rel_h))
                    detection_labels.append(f"{label} {confidence:.2f}")
        else:
            # Default to Haar Cascade for other models
            # Process frame for detections
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            
            # Process face detections
            for (x, y, w, h) in faces:
                # Draw detection box using helper method
                self.draw_detection_box(frame, x, y, w, h, "Face", len(detection_boxes) + 1, (0, 0, 255))
                
                # Convert to relative coordinates for storage
                rel_x = x / frame.shape[1]
                rel_y = y / frame.shape[0]
                rel_w = w / frame.shape[1]
                rel_h = h / frame.shape[0]
                
                detection_boxes.append((rel_x, rel_y, rel_w, rel_h))
                detection_labels.append(f"Face {len(detection_boxes)}")
                has_detection = True
        
        # Automatic recording logic
        current_time = datetime.datetime.now()
        
        if has_detection:
            # Update last detection time
            self.last_detection_time = current_time
            
            # Start recording if not already recording and not in continuous mode
            if not self.is_recording and not self.continuous_recording_mode:
                # Ensure recordings directory exists
                if not os.path.exists(self.recordings_dir):
                    os.makedirs(self.recordings_dir)
                
                # Make sure any previous recording is properly released
                if self.recording is not None:
                    try:
                        self.recording.release()
                        self.recording = None
                    except Exception as e:
                        self.log_message(f"Error releasing previous recording: {str(e)}", "error")
                
                # Start recording
                width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                
                # Generate filename with custom naming format
                date_str, filename = self.get_recording_filename(current_time)
                
                # Create date-wise folder
                date_folder = os.path.join(self.recordings_dir, date_str)
                if not os.path.exists(date_folder):
                    os.makedirs(date_folder)
                
                self.current_recording_file = os.path.join(date_folder, filename)
                
                # Add this date to the calendar
                qdate = QDate(current_time.year, current_time.month, current_time.day)
                self.calendar.add_detection_date(qdate)
                
                try:
                    # Use the current FPS setting from the spinbox
                    current_fps = self.fps_spinbox.value()
                    self.recording = cv2.VideoWriter(
                        self.current_recording_file,
                        cv2.VideoWriter_fourcc(*'XVID'),
                        current_fps,
                        (width, height)
                    )
                    self.log_message(f"Recording at {current_fps} FPS")
                    
                    if not self.recording.isOpened():
                        self.log_message(f"Error: Failed to create video writer for {self.current_recording_file}", "error")
                        self.recording = None
                        return
                        
                    self.is_recording = True
                    self.record_button.setChecked(True)
                    self.record_button.setText("Stop Recording")
                    self.log_message(f"Automatically started recording to {self.current_recording_file}")
                    self.alert_panel.add_alert("Recording started automatically", "info")
                    self.video_frame.recording = True
                    self.video_frame.update()
                except Exception as e:
                    self.log_message(f"Error starting recording: {str(e)}", "error")
                    self.recording = None
                    self.is_recording = False
                    
        elif self.is_recording and self.last_detection_time is not None and not self.continuous_recording_mode:
            # Only stop recording automatically if we're not in continuous mode
            # Check if we've passed the no-detection threshold
            time_since_detection = (current_time - self.last_detection_time).total_seconds()
            
            if time_since_detection >= self.no_detection_threshold:
                # Stop recording after threshold
                try:
                    if self.recording:
                        self.recording.release()
                        self.recording = None
                    self.is_recording = False
                    self.record_button.setChecked(False)
                    self.record_button.setText("Record")
                    self.log_message("Recording stopped automatically after 5 seconds of no detection")
                    self.alert_panel.add_alert("Recording stopped automatically", "info")
                    self.video_frame.recording = False
                    self.video_frame.update()
                    # Ensure recording is completely reset
                    self.current_recording_file = None
                except Exception as e:
                    self.log_message(f"Error stopping recording: {str(e)}", "error")
                    # Even if there's an error, try to reset the recording state
                    self.recording = None
                    self.is_recording = False
        
        # If we have detections, store this frame
        if detection_boxes:
            # Store detection data
            self.detected_frames.append(frame.copy())
            self.detection_frame_indices.append(self.frame_count)
            self.detection_timestamps.append(current_time)
            
            # Update the slider with detection points if in playback mode
            if self.playback_mode and hasattr(self, 'video_slider'):
                self.video_slider.set_detection_points(self.detection_frame_indices)
            
            # Log detection
            detection_msg = f"Detected {len(detection_boxes)} object(s)"
            self.log_message(detection_msg)
            
            # Add visual highlight to the entire frame
            # Add a red border around the frame
            border_size = 10
            frame[:border_size, :] = [0, 0, 255]  # Top border
            frame[-border_size:, :] = [0, 0, 255]  # Bottom border
            frame[:, :border_size] = [0, 0, 255]  # Left border
            frame[:, -border_size:] = [0, 0, 255]  # Right border
            
        # Update playback history in slider
        if hasattr(self, 'video_slider'):
            self.video_slider.add_playback_point(self.frame_count, has_detection)
            
        # Save frame to recording if active
        if self.is_recording and self.recording:
            try:
                # Verify the recording is still valid before writing
                if self.recording.isOpened():
                    self.recording.write(frame)
                else:
                    # Recording is not valid, reset it
                    self.log_message("Recording is not valid, resetting", "error")
                    if self.recording:
                        try:
                            self.recording.release()
                        except:
                            pass
                    self.recording = None
                    self.is_recording = False
                    self.record_button.setChecked(False)
                    self.record_button.setText("Record")
                    self.current_recording_file = None
                    self.video_frame.recording = False
                    self.video_frame.update()
            except Exception as e:
                self.log_message(f"Error writing to video: {str(e)}", "error")
                # Try to recover by stopping the recording
                if self.recording:
                    try:
                        self.recording.release()
                    except:
                        pass
                    self.recording = None
                self.is_recording = False
                self.record_button.setChecked(False)
                self.record_button.setText("Record")
                self.current_recording_file = None
                self.video_frame.recording = False
                self.video_frame.update()
                
        # Update slider position to rightmost if not being dragged
        if hasattr(self, 'video_slider') and not self.video_slider.isSliderDown():
            self.video_slider.setValue(self.video_slider.maximum())
            
        # Update detection boxes in video frame
        self.video_frame.set_detection_boxes(detection_boxes, detection_labels)
        
        # Convert frame to QImage and display
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        image = QImage(rgb_frame.data, w, h, w * ch, QImage.Format_RGB888)
        self.video_frame.setPixmap(QPixmap.fromImage(image))
        
        # Update time display
        elapsed = (datetime.datetime.now() - self.start_time).total_seconds()
        hours, remainder = divmod(int(elapsed), 3600)
        minutes, seconds = divmod(remainder, 60)
        self.time_label.setText(f"{hours:02}:{minutes:02}:{seconds:02}")
        
    def detect_faces(self, frame):
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Get sensitivity value (scale factor is inverse - higher value = less sensitive)
        sensitivity = self.sensitivity_slider.value()
        scale_factor = 1.3 - (sensitivity * 0.02)  # Range from 1.1 to 1.3
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        # Prepare results
        detected_objects = []
        
        for (x, y, w, h) in faces:
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Add text label
            cv2.putText(frame, "Face", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Add to detected objects
            detected_objects.append({
                'label': 'Face',
                'box': (x, y, w, h),
                'confidence': 1.0  # Haar cascade doesn't provide confidence scores
            })
            
        return detected_objects, frame
        
    def detect_with_yolo(self, frame):
        # Use the real YOLOv8 implementation for face detection
        
        # Get confidence threshold from slider
        confidence_threshold = self.confidence_slider.value() / 100.0
        
        # Get NMS threshold from slider (used for filtering overlapping detections)
        nms_threshold = self.nms_slider.value() / 100.0
        
        # Check if YOLOv8 detector is initialized
        if not hasattr(self, 'yolo_detector') or self.yolo_detector is None:
            try:
                self.yolo_detector = YOLOv8FaceDetector()
                self.log_message("YOLOv8 face detection model loaded")
            except Exception as e:
                self.log_message(f"Error initializing YOLOv8 model: {str(e)}", "error")
                # Fall back to simulated detection if model fails to load
                return self._simulate_yolo_detection(frame, confidence_threshold)
        
        try:
            # Use the improved multi-face detection and tracking method
            # Ensure confidence threshold is at least 0.5 for better accuracy
            effective_confidence = max(confidence_threshold, 0.5)
            detected_objects, annotated_frame = self.yolo_detector.process_multi_face(
                frame, 
                conf_threshold=effective_confidence
            )
            
            # Log detection count
            if detected_objects:
                self.log_message(f"YOLOv8 detected {len(detected_objects)} face(s)")
            
            return detected_objects, annotated_frame
        
        except Exception as e:
            self.log_message(f"Error during YOLOv8 detection: {str(e)}", "error")
            # Fall back to simulated detection if real detection fails
            return self._simulate_yolo_detection(frame, confidence_threshold)
    
    def _simulate_yolo_detection(self, frame, confidence_threshold):
        # This is a simulated YOLO detection implementation for face detection only
        # Used as fallback if the real YOLOv8 model fails to load or run
        
        # Get NMS threshold from slider (used for filtering overlapping detections)
        nms_threshold = self.nms_slider.value() / 100.0
        
        # Simulate YOLO detection with random detections for demonstration
        detected_objects = []
        
        # For face detection with YOLO, we'll focus exclusively on the 'face' class
        face_class = {'name': 'face', 'color': (0, 0, 255)}  # Red for faces
        
        # First, determine if there's a face in the frame (simulated)
        # The higher the sensitivity, the more likely to detect a face
        sensitivity = self.sensitivity_slider.value() / 100.0
        
        # Base probability of face detection - this simulates whether a face is actually present
        # With low sensitivity, there's only ~1% chance to detect a face when none is present
        # With high sensitivity, this increases to ~10% chance
        face_present_probability = 0.01 + (sensitivity * 0.09)
        
        # Randomly determine if a face is present based on probability
        face_present = random.random() < face_present_probability
        
        # Only proceed with detection if a face is determined to be present
        if face_present:
            # Simulate 1-3 face detections (realistic for face detection)
            num_detections = random.randint(1, 2)  # Reduced max detections for more realism
            
            # Adjust num_detections based on sensitivity
            num_detections = max(1, min(int(num_detections + sensitivity * 1.5), 3))
            
            # Try to place faces in more realistic positions (center of frame, eye level)
            h, w = frame.shape[:2]
            center_x = w // 2
            center_y = h // 3  # Position faces in upper third of frame (more realistic)
            
            for _ in range(num_detections):
                # Generate position with bias toward center and upper third of frame
                x_offset = random.randint(-center_x//3, center_x//3)
                y_offset = random.randint(-center_y//4, center_y//2)
                
                x = center_x + x_offset - 50  # 50 is half of typical face width
                y = center_y + y_offset - 30   # Adjusted for upper third positioning
                
                # Ensure coordinates are within frame
                x = max(0, min(x, w - 100))
                y = max(0, min(y, h - 120))
                
                # For faces, use realistic aspect ratio and size
                width = random.randint(80, 120)   # Face width
                height = random.randint(100, 140) # Face height (slightly taller than wide)
                
                # Generate confidence based on sensitivity
                base_confidence = random.uniform(0.75, 0.92)  # Higher base confidence for faces
                confidence = min(base_confidence + (sensitivity * 0.08), 0.99)
                
                # Only add if confidence is above threshold
                if confidence >= confidence_threshold:
                    # Use the helper method to draw detection box
                    self.draw_detection_box(frame, x, y, width, height, 
                                           f"Face: {confidence:.2f}", None, face_class['color'])
                    
                    # Add to detected objects
                    detected_objects.append({
                        'label': 'face',
                        'box': (x, y, width, height),
                        'confidence': confidence
                    })
        
        # Log detection count
        if detected_objects:
            self.log_message(f"Simulated YOLO detected {len(detected_objects)} face(s)")
        
        return detected_objects, frame
        
    def detect_drones(self, frame):
        # This is a placeholder for actual drone detection
        # In a real implementation, you would use a specialized model for drone detection
        
        # Simulate drone detection with random detections
        detected_objects = []
        
        # Only detect occasionally to simulate realistic behavior
        if random.random() < 0.05:  # 5% chance of detection
            # Generate a random position for the drone
            h, w = frame.shape[:2]
            x = random.randint(0, w - 100)
            y = random.randint(0, h - 100)
            width = random.randint(50, 100)
            height = random.randint(50, 100)
            
            # Draw rectangle around drone
            cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 0, 255), 2)
            
            # Add text label
            cv2.putText(frame, "Drone", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Add to detected objects
            detected_objects.append({
                'label': 'Drone',
                'box': (x, y, width, height),
                'confidence': random.uniform(0.7, 0.95)
            })
            
        return detected_objects, frame
        
    def detect_persons(self, frame):
        # Placeholder for person detection
        # In a real implementation, you would use a model like YOLO or SSD
        
        # For demonstration, we'll use the face detector but label as "Person"
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 5)
        
        detected_objects = []
        
        for (x, y, w, h) in faces:
            # Extend the box to simulate full body
            body_h = int(h * 3)  # Body is about 3x the height of the face
            
            # Make sure we don't go out of frame
            if y + body_h > frame.shape[0]:
                body_h = frame.shape[0] - y
                
            # Draw rectangle around person
            cv2.rectangle(frame, (x, y), (x + w, y + body_h), (255, 0, 0), 2)
            
            # Add text label
            cv2.putText(frame, "Person", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            # Add to detected objects
            detected_objects.append({
                'label': 'Person',
                'box': (x, y, w, body_h),
                'confidence': 0.85
            })
            
        return detected_objects, frame
        
    def detect_vehicles(self, frame):
        # Placeholder for vehicle detection
        # In a real implementation, you would use a specialized model
        
        # Simulate vehicle detection with random detections
        detected_objects = []
        
        # Only detect occasionally
        if random.random() < 0.03:  # 3% chance of detection
            # Generate a random position for the vehicle
            h, w = frame.shape[:2]
            x = random.randint(0, w - 200)
            y = random.randint(h//2, h - 100)  # Vehicles usually in lower half of frame
            width = random.randint(100, 200)
            height = random.randint(50, 100)
            
            # Draw rectangle around vehicle
            cv2.rectangle(frame, (x, y), (x + width, y + height), (255, 255, 0), 2)
            
            # Add text label
            cv2.putText(frame, "Vehicle", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            # Add to detected objects
            detected_objects.append({
                'label': 'Vehicle',
                'box': (x, y, width, height),
                'confidence': random.uniform(0.75, 0.9)
            })
            
        return detected_objects, frame
        
    def draw_detection_box(self, frame, x, y, w, h, label, index=None, color=(0, 0, 255)):
        """Helper method to draw detection boxes with consistent styling"""
        # Main rectangle with thicker border
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
        
        # Add corner markers for a more professional look
        corner_length = 20  # Length of corner markers
        thickness = 4       # Thickness of corner markers
        
        # Top-left corner
        cv2.line(frame, (x, y), (x + corner_length, y), color, thickness)
        cv2.line(frame, (x, y), (x, y + corner_length), color, thickness)
        
        # Top-right corner
        cv2.line(frame, (x + w, y), (x + w - corner_length, y), color, thickness)
        cv2.line(frame, (x + w, y), (x + w, y + corner_length), color, thickness)
        
        # Bottom-left corner
        cv2.line(frame, (x, y + h), (x + corner_length, y + h), color, thickness)
        cv2.line(frame, (x, y + h), (x, y + h - corner_length), color, thickness)
        
        # Bottom-right corner
        cv2.line(frame, (x + w, y + h), (x + w - corner_length, y + h), color, thickness)
        cv2.line(frame, (x + w, y + h), (x + w, y + h - corner_length), color, thickness)
        
        # Add label text
        display_label = f"{label} {index}" if index is not None else label
        cv2.putText(frame, display_label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        return frame
    
    def detect_all_objects(self, frame):
        # Combine all detection methods
        face_objects, frame = self.detect_faces(frame)
        drone_objects, frame = self.detect_drones(frame)
        person_objects, frame = self.detect_persons(frame)
        vehicle_objects, frame = self.detect_vehicles(frame)
        
        # Combine all detections
        all_objects = face_objects + drone_objects + person_objects + vehicle_objects
        
        return all_objects, frame
        
    def play_video(self):
        if not self.cap or not self.cap.isOpened():
            return
        
        # Update UI first to give immediate feedback
        self.statusBar.showMessage("Starting playback...")
        QApplication.processEvents()  # Process events to update status bar
            
        if self.timer.isActive():
            # Pause playback
            self.timer.stop()
            self.play_button.setText("Play")
            self.statusBar.showMessage("Playback paused")
        else:
            # Update UI before starting playback
            self.play_button.setText("Pause")
            QApplication.processEvents()  # Process events to update UI
            
            # Make sure detection points are displayed on the slider
            if hasattr(self, 'detection_frame_indices') and self.detection_frame_indices:
                self.video_slider.set_detection_points(self.detection_frame_indices)
                QApplication.processEvents()  # Process events to update UI
            
            # Call update_playback immediately to show the first frame
            self.update_playback()
            QApplication.processEvents()  # Process events to update UI
            
            # Start/resume playback timer after UI is updated
            self.timer.start(30)  # Update every 30ms (approx. 33 fps)
            self.log_message(f"Playing video: {os.path.basename(self.current_recording_file)}")
            self.statusBar.showMessage("Playback started")
        
    def update_playback(self):
        if not self.cap or not self.cap.isOpened():
            return
            
        # Get current position
        current_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        
        # Check if we reached the end
        if current_frame >= self.total_frames - 1:
            self.timer.stop()
            self.play_button.setText("Play")
            self.log_message("Playback finished")
            self.statusBar.showMessage("Playback Finished")
            return
        
        # Process any pending events before reading the frame
        # This helps keep the UI responsive during playback
        QApplication.processEvents()
            
        # Read frame
        try:
            ret, frame = self.cap.read()
            if not ret:
                self.timer.stop()
                self.log_message("Error: Failed to read frame from video", "error")
                self.statusBar.showMessage("Error reading video frame")
                return
        except Exception as e:
            self.timer.stop()
            self.log_message(f"Exception during video playback: {str(e)}", "error")
            self.statusBar.showMessage("Video playback error")
            return
            
        # Update slider position
        self.video_slider.setValue(current_frame)
        
        # Update time display
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        current_time = current_frame / fps if fps > 0 else 0
        hours, remainder = divmod(int(current_time), 3600)
        minutes, seconds = divmod(remainder, 60)
        self.time_label.setText(f"{hours:02}:{minutes:02}:{seconds:02}")
        
        # Check if this is a detection frame
        is_detection_frame = current_frame in self.detection_frame_indices
        
        # Update playback history in slider
        if hasattr(self, 'video_slider'):
            self.video_slider.add_playback_point(current_frame, is_detection_frame)
        
        # Add visual indicator for detection frames
        if is_detection_frame:
            # Draw red border with improved visibility and pulsing effect
            border_size = 15
            # Calculate pulsing effect based on time
            pulse_intensity = int(128 + 127 * np.sin(time.time() * 5))
            border_color = [0, 0, min(255, pulse_intensity + 128)]  # Pulsing red
            
            # Apply border
            frame[:border_size, :] = border_color  # Top border
            frame[-border_size:, :] = border_color  # Bottom border
            frame[:, :border_size] = border_color  # Left border
            frame[:, -border_size:] = border_color  # Right border
            
            # Add text with better visibility
            # Create a semi-transparent background for text
            overlay = frame.copy()
            cv2.rectangle(overlay, (5, 5), (350, 80), (0, 0, 255), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            
            # Add text with detection information
            detection_type = self.detection_combo.currentText()
            cv2.putText(frame, "DETECTION ALERT", (15, 35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(frame, f"Type: {detection_type}", (15, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # If we have stored detection data for this frame, show it
            if hasattr(self, 'detected_frames'):
                try:
                    # Find the index of this frame in detection_frame_indices
                    detection_idx = self.detection_frame_indices.index(current_frame)
                    if detection_idx < len(self.detected_frames):
                        # Get the stored detection frame with annotations
                        detection_frame = self.detected_frames[detection_idx]
                        
                        # Blend it with the current frame for better visualization
                        if detection_frame.shape == frame.shape:
                            # Create a blended view with enhanced detection markers
                            alpha = 0.7  # Transparency factor
                            frame = cv2.addWeighted(frame, 1-alpha, detection_frame, alpha, 0)
                            
                            # Add timestamp if available
                            if detection_idx < len(self.detection_timestamps):
                                timestamp = self.detection_timestamps[detection_idx].strftime("%Y-%m-%d %H:%M:%S")
                                # Add timestamp to bottom right
                                text_size = cv2.getTextSize(timestamp, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                                cv2.rectangle(frame, 
                                             (frame.shape[1] - text_size[0] - 20, frame.shape[0] - 40),
                                             (frame.shape[1] - 10, frame.shape[0] - 10),
                                             (0, 0, 0), -1)
                                cv2.putText(frame, timestamp, 
                                           (frame.shape[1] - text_size[0] - 15, frame.shape[0] - 20),
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                except ValueError:
                    # Frame not found in detection_frame_indices
                    pass
        
        # Convert frame to QImage and display
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        image = QImage(rgb_frame.data, w, h, w * ch, QImage.Format_RGB888)
        self.video_frame.setPixmap(QPixmap.fromImage(image))
        
    def stop_video(self):
        # Update UI first to give immediate feedback
        self.statusBar.showMessage("Stopping video...")
        QApplication.processEvents()  # Process events to update status bar
        
        # Stop timer first (this is fast)
        self.timer.stop()
        
        # Update UI elements that don't depend on resource release
        self.play_button.setText("Play")
        self.play_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        QApplication.processEvents()  # Process events to update UI
        
        # Release video capture resources (potentially slow operation)
        if self.cap:
            try:
                self.cap.release()
            except Exception as e:
                self.log_message(f"Error releasing video: {str(e)}", "error")
            finally:
                self.cap = None
        
        # Reset remaining UI elements
        self.video_frame.setText("No Video Feed")
        self.video_slider.setValue(0)
        self.video_slider.setEnabled(False)
        self.time_label.setText("00:00:00")
        self.duration_label.setText("00:00:00")
        QApplication.processEvents()  # Process events to update UI
        
        # Log the action
        self.log_message("Playback stopped")
        self.statusBar.showMessage("Ready")
        
    def seek_video(self, position):
        if self.playback_mode and self.cap and self.cap.isOpened():
            # Only start playback if the position is a detection frame
            if hasattr(self, 'detection_frame_indices') and position in self.detection_frame_indices:
                # Set position
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, position)
                # Start playback
                if not self.timer.isActive():
                    self.play_video()
            else:
                # Set position only, do not start playback
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, position)
                if not self.timer.isActive():
                    self.update_playback()
        elif not self.playback_mode and self.frame_buffer:
            # Start buffer playback from the selected position
            self.buffer_playback(position)
        

    def mode_changed(self):
        # Use QApplication.processEvents() to keep UI responsive during mode changes
        QApplication.processEvents()
        
        if self.live_radio.isChecked():
            # Switch to live mode
            self.statusBar.showMessage("Switching to live mode...")
            QApplication.processEvents()  # Process events to update status bar
            
            # Stop video playback first
            self.timer.stop()
            
            # Clear playback history and detection points before starting detection
            if hasattr(self, 'video_slider'):
                self.video_slider.clear_playback_history()
                self.video_slider.set_detection_points([])
                
            # Update UI elements before heavy operations
            self.video_slider.setEnabled(True)
            self.video_slider.setMaximum(self.buffer_size if hasattr(self, 'buffer_size') else 9000)
            self.video_slider.setValue(self.video_slider.maximum())  # Set to rightmost position
            self.go_live_button.setEnabled(False)  # Disable Go Live button in live mode
            QApplication.processEvents()  # Process events to update UI
            
            # Now perform the resource-intensive operations
            self.stop_video()
            self.start_detection()
            
        elif self.playback_radio.isChecked():
            # Switch to playback mode
            self.statusBar.showMessage("Switching to playback mode...")
            QApplication.processEvents()  # Process events to update status bar
            
            # Stop detection first
            self.timer.stop()
            QApplication.processEvents()  # Process events to keep UI responsive
            
            # Now perform the resource-intensive operations
            self.stop_video()
            self.play_video()
            
        elif self.analysis_radio.isChecked():
            # Switch to analysis mode
            self.statusBar.showMessage("Switching to analysis mode...")
            QApplication.processEvents()  # Process events to update status bar
            
            # Stop current operations first
            self.timer.stop()
            QApplication.processEvents()  # Process events to keep UI responsive
            
            # Now perform the resource-intensive operations
            self.stop_video()
            self.analyze_video()
            
    def load_date_detections(self, date):
        # Load detections for the selected date
        date_str = date.toString("yyyy-MM-dd")
        self.log_message(f"Loading detections for {date_str}")
        
        # Clear the detection list
        self.detection_list.clear()
        
        # Check if this date has detections (in our calendar)
        qdate = QDate(date.year(), date.month(), date.day())
        if qdate in self.calendar.detection_dates:
            # Get the date folder path
            date_folder = os.path.join(self.recordings_dir, date_str)
            
            if os.path.exists(date_folder):
                # List all video files in this date folder
                video_files = [f for f in os.listdir(date_folder) 
                              if f.endswith('.mp4') and os.path.isfile(os.path.join(date_folder, f))]
                
                if video_files:
                    # Sort by creation time
                    video_files.sort(key=lambda f: os.path.getctime(os.path.join(date_folder, f)))
                    
                    # Add each video to the list
                    for video_file in video_files:
                        # Extract time from filename (format: recording_YYYYMMDD_HHMMSS.avi)
                        try:
                            time_part = video_file.split('_')[2].split('.')[0]  # Get HHMMSS part
                            hour = time_part[0:2]
                            minute = time_part[2:4]
                            second = time_part[4:6]
                            time_str = f"{hour}:{minute}:{second}"
                        except:
                            # If filename doesn't match expected format, use file creation time
                            file_time = datetime.datetime.fromtimestamp(os.path.getctime(os.path.join(date_folder, video_file)))
                            time_str = file_time.strftime("%H:%M:%S")
                        
                        item_text = f"{time_str} - {video_file}"
                        item = QListWidgetItem(item_text)
                        item.setData(Qt.UserRole, os.path.join(date_folder, video_file))  # Store full path
                        self.detection_list.addItem(item)
                    
                    self.statusBar.showMessage(f"Found {len(video_files)} recordings for {date_str}")
                else:
                    self.statusBar.showMessage(f"No recordings found for {date_str}")
            else:
                self.statusBar.showMessage(f"No recordings folder found for {date_str}")
        else:
            self.statusBar.showMessage(f"No detections recorded for {date_str}")
                
    def jump_to_detection(self, item):
        # Get the video file path from the item data
        video_path = item.data(Qt.UserRole)
        if not video_path or not os.path.exists(video_path):
            self.log_message("Cannot play video: Invalid file path")
            return
        
        # Get the time from the item text for logging
        item_text = item.text()
        time_str = item_text.split(" - ")[0]
        
        # Open the video file
        self.open_video_file_direct(video_path)
        
        # Switch to playback mode if not already
        if not self.playback_mode:
            self.playback_radio.setChecked(True)
            self.mode_changed()
        
        # Start playing the video
        self.play_video()
        
        self.log_message(f"Playing video from {time_str}")
        
    def camera_source_changed(self, index):
        # Handle camera source change
        source_type = self.camera_source.currentText()
        self.log_message(f"Camera source changed to {source_type}")
        
        if self.cap and self.cap.isOpened():
            # Stop current capture
            self.timer.stop()
            self.cap.release()
            self.cap = None
            self.start_stop_button.setText("Start Detection")
        
        if source_type == "Video File":
            self.open_video_file()
        elif source_type == "IP Camera" or source_type == "RTSP Stream":
            # Show dialog to enter IP/RTSP URL
            from PyQt5.QtWidgets import QInputDialog
            url, ok = QInputDialog.getText(self, "Enter Stream URL", 
                                         "Enter the IP camera URL or RTSP stream address:")
            if ok and url:
                self.log_message(f"Connecting to stream: {url}")
                # In a real implementation, you would connect to the stream
                # For now, just show a message
                self.statusBar.showMessage(f"Connected to {source_type}")
        
    def browse_storage_path(self):
        # Open directory selection dialog
        dir_path = QFileDialog.getExistingDirectory(self, "Select Storage Directory", 
                                                  self.recordings_dir)
        if dir_path:
            self.recordings_dir = dir_path
            self.storage_path.setText(dir_path)
            self.log_message(f"Storage path changed to {dir_path}")
            
            # Create directory if it doesn't exist
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)
    
    def open_video_file(self):
        # Open file selection dialog
        file_path, _ = QFileDialog.getOpenFileName(self, "Open Video File", "", 
                                                "Video Files (*.mp4 *.avi *.mov *.mkv)")
        if file_path:
            self.open_video_file_direct(file_path)
            
            # Switch to playback mode
            self.playback_radio.setChecked(True)
            self.play_video()
    
    def save_current_frame(self):
        # Check if we have a frame to save
        pixmap = self.video_frame.pixmap()
        if pixmap and not pixmap.isNull():
            # Generate filename with timestamp
            now = datetime.datetime.now()
            timestamp = now.strftime("%Y%m%d_%H%M%S")
            date_str = now.strftime("%Y-%m-%d")
            
            # Create date-wise folder
            date_folder = os.path.join(self.recordings_dir, date_str)
            if not os.path.exists(date_folder):
                os.makedirs(date_folder)
                
            # Create screenshots subfolder
            screenshots_dir = os.path.join(date_folder, "screenshots")
                
            # Create screenshots directory if it doesn't exist
            if not os.path.exists(screenshots_dir):
                os.makedirs(screenshots_dir)
                
            # Save the image
            file_path = os.path.join(screenshots_dir, f"screenshot_{timestamp}.png")
            pixmap.save(file_path, "PNG")
            
            self.log_message(f"Screenshot saved to {file_path}")
            self.statusBar.showMessage("Screenshot saved")
        else:
            self.log_message("Cannot save screenshot: No frame available")
    
    def export_detections(self):
        # Check if we have detections to export
        if not self.detection_timestamps:
            self.log_message("No detections to export")
            return
            
        # Generate filename with timestamp
        now = datetime.datetime.now()
        timestamp = now.strftime("%Y%m%d_%H%M%S")
        date_str = now.strftime("%Y-%m-%d")
        
        # Create date-wise folder
        date_folder = os.path.join(self.recordings_dir, date_str)
        if not os.path.exists(date_folder):
            os.makedirs(date_folder)
            
        # Create exports subfolder
        exports_dir = os.path.join(date_folder, "exports")
        
        # Create exports directory if it doesn't exist
        if not os.path.exists(exports_dir):
            os.makedirs(exports_dir)
            
        # Prepare detection data
        detection_data = {
            "session_start": self.start_time.isoformat() if hasattr(self, 'start_time') else None,
            "detection_count": len(self.detection_timestamps),
            "detections": []
        }
        
        # Add detection data
        for i, timestamp in enumerate(self.detection_timestamps):
            if i < len(self.detection_frame_indices):
                frame_index = self.detection_frame_indices[i]
                detection_data["detections"].append({
                    "timestamp": timestamp,
                    "frame_index": frame_index,
                    "time_str": str(datetime.timedelta(seconds=int(timestamp)))
                })
        
        # Save as JSON
        file_path = os.path.join(exports_dir, f"detections_{timestamp}.json")
        with open(file_path, 'w') as f:
            json.dump(detection_data, f, indent=4)
            
        self.log_message(f"Exported {len(self.detection_timestamps)} detections to {file_path}")
        self.statusBar.showMessage("Detections exported")
        
        # Show success message
        QMessageBox.information(self, "Export Complete", 
                              f"Successfully exported {len(self.detection_timestamps)} detections to {file_path}")
    
    def analyze_video(self):
        # This would perform advanced analysis on the video
        # For now, just show a message
        self.log_message("Video analysis started")
        self.statusBar.showMessage("Analyzing video...")
        
        # In a real implementation, you would perform analysis here
        # For demonstration, we'll just show a progress dialog
        from PyQt5.QtWidgets import QProgressDialog, QApplication
        progress = QProgressDialog("Analyzing video...", "Cancel", 0, 100, self)
        progress.setWindowTitle("Video Analysis")
        progress.setWindowModality(Qt.WindowModal)
        
        # Simulate analysis progress
        for i in range(101):
            progress.setValue(i)
            QApplication.processEvents()
            import time
            time.sleep(0.05)  # Simulate processing time
            if progress.wasCanceled():
                break
                
        if not progress.wasCanceled():
            self.log_message("Video analysis completed")
            self.statusBar.showMessage("Analysis complete")
            
            # Show results dialog
            QMessageBox.information(self, "Analysis Complete", 
                                  "Video analysis completed. Results have been generated.")
    
    def generate_report(self):
        # This would generate a report of detections
        # For now, just show a message
        self.log_message("Generating detection report")
        
        # Check if we have detections
        if not self.detection_timestamps:
            QMessageBox.warning(self, "No Detections", 
                              "No detections available to generate a report.")
            return
            
        # Generate filename with timestamp
        now = datetime.datetime.now()
        timestamp = now.strftime("%Y%m%d_%H%M%S")
        date_str = now.strftime("%Y-%m-%d")
        
        # Create date-wise folder
        date_folder = os.path.join(self.recordings_dir, date_str)
        if not os.path.exists(date_folder):
            os.makedirs(date_folder)
            
        # Create reports subfolder
        reports_dir = os.path.join(date_folder, "reports")
        
        # Create reports directory if it doesn't exist
        if not os.path.exists(reports_dir):
            os.makedirs(reports_dir)
            
        # Generate a simple HTML report
        file_path = os.path.join(reports_dir, f"report_{timestamp}.html")
        
        with open(file_path, 'w') as f:
            f.write("<html>\n")
            f.write("<head>\n")
            f.write("<title>VIPERS Detection Report</title>\n")
            f.write("<style>\n")
            f.write("body { font-family: Arial, sans-serif; margin: 20px; }\n")
            f.write("h1 { color: #2c3e50; }\n")
            f.write("table { border-collapse: collapse; width: 100%; }\n")
            f.write("th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }\n")
            f.write("th { background-color: #2c3e50; color: white; }\n")
            f.write("tr:nth-child(even) { background-color: #f2f2f2; }\n")
            f.write("</style>\n")
            f.write("</head>\n")
            f.write("<body>\n")
            f.write("<h1>VIPERS Detection Report</h1>\n")
            f.write(f"<p>Generated on: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>\n")
            f.write(f"<p>Total Detections: {len(self.detection_timestamps)}</p>\n")
            
            # Add detection table
            f.write("<h2>Detection Events</h2>\n")
            f.write("<table>\n")
            f.write("<tr><th>No.</th><th>Time</th><th>Frame</th><th>Type</th></tr>\n")
            
            for i, timestamp in enumerate(self.detection_timestamps):
                time_str = str(datetime.timedelta(seconds=int(timestamp)))
                frame_index = self.detection_frame_indices[i] if i < len(self.detection_frame_indices) else "N/A"
                detection_type = "Object"  # In a real implementation, you would store the detection type
                
                f.write(f"<tr><td>{i+1}</td><td>{time_str}</td><td>{frame_index}</td><td>{detection_type}</td></tr>\n")
                
            f.write("</table>\n")
            f.write("</body>\n")
            f.write("</html>\n")
            
        self.log_message(f"Report generated: {file_path}")
        
        # Show success message with option to open the report
        reply = QMessageBox.question(self, "Report Generated", 
                                   f"Report has been generated at {file_path}\n\nWould you like to open it now?",
                                   QMessageBox.Yes | QMessageBox.No)
                                   
        if reply == QMessageBox.Yes:
            # Open the report in the default browser
            import webbrowser
            webbrowser.open(file_path)
    
    def show_about(self):
        # Show about dialog
        about_text = """
        <h1 style="color: #1abc9c;">VIPERS</h1>
        <h2>Video and Image Processing Enhancement and Recognition System</h2>
        <p>Version 1.0</p>
        <p>VIPERS is an advanced surveillance system designed for drone detection and monitoring.</p>
        <p>Features:</p>
        <ul>
            <li>Real-time object detection</li>
            <li>Multiple detection types (Face, Drone, Person, Vehicle)</li>
            <li>Video recording and playback</li>
            <li>Detection event logging</li>
            <li>Calendar-based detection history</li>
            <li>Alert system</li>
        </ul>
        <p>&copy; 2023 VIPERS Team</p>
        """
        
        QMessageBox.about(self, "About VIPERS", about_text)
        
    def change_playback_speed(self):
        """Change the playback speed of the video"""
        speeds = [0.25, 0.5, 1.0, 1.5, 2.0]
        selected_speed = speeds[self.speed_combo.currentIndex()]
        
        if self.cap is not None and self.cap.isOpened():
            # Store the current playback speed
            self.playback_speed = selected_speed
            
            # Update status bar
            self.statusBar.showMessage(f"Playback speed set to {selected_speed}x")
            QApplication.processEvents()  # Process events to update UI
            
            # Log the change
            self.log_message(f"Playback speed changed to {selected_speed}x")
            
            # Adjust timer interval based on speed
            if self.timer.isActive():
                base_interval = 30  # Base interval in ms (approx. 33 fps)
                new_interval = int(base_interval / selected_speed)
                self.timer.setInterval(new_interval)
                QApplication.processEvents()  # Process events to update UI
    
    def resizeEvent(self, event):
        """Handle window resize events to adjust UI elements"""
        super().resizeEvent(event)
        
        # Adjust UI elements based on new size
        if self.width() < 1200:
            # Compact mode for smaller windows
            self.compact_mode()
        else:
            # Regular mode for larger windows
            self.regular_mode()
        
        # Force update of all widgets
        QApplication.processEvents()
    
    def compact_mode(self):
        """Switch UI to compact mode for smaller windows"""
        # Adjust font sizes
        self.title_label.setStyleSheet("font-size: 20px; font-weight: bold; color: #00b894;")
        
        # Hide less important elements
        if hasattr(self, 'sensitivity_slider'):
            self.sensitivity_slider.setMinimumWidth(100)
        
        # Make video frame take priority
        if hasattr(self, 'video_frame'):
            self.video_frame.setMinimumSize(480, 360)
    
    def regular_mode(self):
        """Switch UI to regular mode for larger windows"""
        # Restore original font sizes
        self.title_label.setStyleSheet("""
            font-size: 26px; 
            font-weight: bold; 
            color: #00b894; 
            font-family: 'Segoe UI', Arial, sans-serif; 
            letter-spacing: 1px;
        """)
        
        # Restore original element sizes
        if hasattr(self, 'sensitivity_slider'):
            self.sensitivity_slider.setMinimumWidth(150)
        
        # Restore video frame size
        if hasattr(self, 'video_frame'):
            self.video_frame.setMinimumSize(640, 480)
    
    def log_message(self, message, level="info"):
        # Get current timestamp
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        timestamp_obj = datetime.datetime.now()
        
        # Format message with timestamp and level
        if level == "error":
            formatted_message = f"<span style='color:#e74c3c;'>[{timestamp}] ERROR: {message}</span>"
        elif level == "warning":
            formatted_message = f"<span style='color:#f39c12;'>[{timestamp}] WARNING: {message}</span>"
        elif level == "detection":
            formatted_message = f"<span style='color:#1abc9c;'>[{timestamp}] {message}</span>"
        else:
            formatted_message = f"<span style='color:#bdc3c7;'>[{timestamp}] INFO: {message}</span>"
            
        # Add to log viewer with clickable functionality
        cursor = self.log_viewer.textCursor()
        cursor.movePosition(cursor.End)
        self.log_viewer.setTextCursor(cursor)
        
        # Store the current position
        position = cursor.position()
        
        # Add the formatted message
        self.log_viewer.append(formatted_message)
        
        # If this is a detection-related message, make it clickable
        if ("detection" in message.lower() or "detected" in message.lower() or level == "detection"):
            # Store the timestamp and frame info for this log entry
            if hasattr(self, 'log_timestamps') == False:
                self.log_timestamps = {}
            
            # Store the position and timestamp for later retrieval
            self.log_timestamps[position] = {
                'timestamp': timestamp_obj,
                'frame_index': self.frame_count if hasattr(self, 'frame_count') else 0
            }
        
        # Write to log file
        log_date = datetime.datetime.now().strftime("%Y-%m-%d")
        log_file = os.path.join(self.logs_dir, f"vipers_{log_date}.log")
        
        try:
            with open(log_file, 'a') as f:
                f.write(f"[{timestamp}] {message}\n")
        except Exception as e:
            print(f"Error writing to log file: {e}")
            
        # Print to console for debugging
        print(formatted_message)
        
    def log_viewer_clicked(self, event):
        # Get the cursor at the click position
        cursor = self.log_viewer.cursorForPosition(event.pos())
        position = cursor.position()
        
        # Check if we have a timestamp for this position or nearby
        if hasattr(self, 'log_timestamps'):
            # Find the closest log entry position
            closest_pos = None
            min_distance = float('inf')
            
            for pos in self.log_timestamps.keys():
                distance = abs(position - pos)
                if distance < min_distance and distance < 100:  # Within reasonable distance
                    min_distance = distance
                    closest_pos = pos
            
            if closest_pos is not None:
                # We found a clickable log entry
                log_data = self.log_timestamps[closest_pos]
                
                # Switch to playback mode if not already
                if not self.playback_mode:
                    self.playback_radio.setChecked(True)
                    self.mode_changed()
                
                # If we have a recording loaded, seek to the frame and play
                if self.cap and self.cap.isOpened():
                    self.seek_video(log_data['frame_index'])
                    # Ensure playback starts if this is a detection frame
                    if hasattr(self, 'detection_frame_indices') and log_data['frame_index'] in self.detection_frame_indices:
                        if not self.timer.isActive():
                            self.play_video()
                else:
                    # Try to load the most recent recording
                    self.load_most_recent_recording()
                    # After loading, seek to the appropriate position
                    if self.cap and self.cap.isOpened():
                        self.seek_video(log_data['frame_index'])
                        if hasattr(self, 'detection_frame_indices') and log_data['frame_index'] in self.detection_frame_indices:
                            if not self.timer.isActive():
                                self.play_video()
        
        # Call the original mousePressEvent
        super(QTextEdit, self.log_viewer).mousePressEvent(event)
                
    def toggle_grid(self, state):
        # Toggle grid overlay on video frame
        self.video_frame.grid_enabled = state == 2  # Qt.Checked = 2
        self.video_frame.update()
        self.log_message(f"Grid overlay {'enabled' if state == 2 else 'disabled'}")
        
    def toggle_info_overlay(self, state):
        # Toggle info overlay on video frame
        self.video_frame.info_overlay = state == 2  # Qt.Checked = 2
        self.video_frame.update()
        self.log_message(f"Info overlay {'enabled' if state == 2 else 'disabled'}")
        
    def load_most_recent_recording(self):
        # Find the most recent recording file
        if not os.path.exists(self.recordings_dir):
            self.log_message("No recordings directory found")
            return
        
        # Get today's date folder
        today_date = datetime.datetime.now().strftime("%Y-%m-%d")
        today_folder = os.path.join(self.recordings_dir, today_date)
        
        # Check if today's folder exists
        if os.path.exists(today_folder):
            # Get all video files in today's folder
            recording_files = [f for f in os.listdir(today_folder) 
                              if f.endswith('.avi') and os.path.isfile(os.path.join(today_folder, f))]
            
            if recording_files:
                # Sort by modification time (most recent first)
                recording_files.sort(key=lambda f: os.path.getmtime(os.path.join(today_folder, f)), reverse=True)
                
                # Load the most recent file from today
                self.current_recording_file = os.path.join(today_folder, recording_files[0])
                self.open_video_file_direct(self.current_recording_file)
                return
        
        # If no recordings for today, find the most recent date folder
        date_folders = [f for f in os.listdir(self.recordings_dir) 
                       if os.path.isdir(os.path.join(self.recordings_dir, f)) and f.count('-') == 2]
        
        if not date_folders:
            self.log_message("No date folders found in recordings directory")
            return
        
        # Sort date folders by name (which is YYYY-MM-DD format, so sorts chronologically)
        date_folders.sort(reverse=True)
        
        # Try each date folder until we find one with videos
        for date_folder in date_folders:
            folder_path = os.path.join(self.recordings_dir, date_folder)
            recording_files = [f for f in os.listdir(folder_path) 
                              if f.endswith('.mp4') and os.path.isfile(os.path.join(folder_path, f))]
            
            if recording_files:
                # Sort by modification time (most recent first)
                recording_files.sort(key=lambda f: os.path.getmtime(os.path.join(folder_path, f)), reverse=True)
                
                # Load the most recent file
                self.current_recording_file = os.path.join(folder_path, recording_files[0])
                self.open_video_file_direct(self.current_recording_file)
                
                # Add this date to calendar if not already there
                try:
                    year, month, day = map(int, date_folder.split('-'))
                    qdate = QDate(year, month, day)
                    if qdate not in self.calendar.detection_dates:
                        self.calendar.add_detection_date(qdate)
                except:
                    pass
                    
                return
        
        self.log_message("No recordings available for playback")
        
    def open_video_file_direct(self, file_path):
        # Open video file directly without dialog
        if file_path and os.path.exists(file_path):
            # Update UI first to give immediate feedback
            self.statusBar.showMessage(f"Opening video file: {os.path.basename(file_path)}...")
            QApplication.processEvents()  # Process events to update status bar
            
            # Stop any active capture
            self.timer.stop()
            
            # Update UI to show we're working
            self.video_frame.setText("Loading video...")
            QApplication.processEvents()  # Process events to update UI
            
            # Release existing capture if any
            if self.cap:
                try:
                    self.cap.release()
                except Exception as e:
                    self.log_message(f"Error releasing previous video: {str(e)}", "error")
                finally:
                    self.cap = None
                    QApplication.processEvents()  # Process events to update UI
                
            # Open the video file
            try:
                self.cap = cv2.VideoCapture(file_path)
                if not self.cap.isOpened():
                    self.log_message(f"Error: Could not open video file {file_path}", "error")
                    self.alert_panel.add_alert("Failed to open video file", "critical")
                    self.statusBar.showMessage("Failed to open video file")
                    return
            except Exception as e:
                self.log_message(f"Exception opening video file: {str(e)}", "error")
                self.alert_panel.add_alert(f"Exception opening video file: {str(e)}", "critical")
                self.statusBar.showMessage("Failed to open video file")
                return
                
            # Set as current recording file
            self.current_recording_file = file_path
            
            # Get video properties
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            duration = self.total_frames / fps if fps > 0 else 0
            
            # Update duration display
            hours, remainder = divmod(int(duration), 3600)
            minutes, seconds = divmod(remainder, 60)
            self.duration_label.setText(f"{hours:02}:{minutes:02}:{seconds:02}")
            QApplication.processEvents()  # Process events to update UI
            
            # Update UI controls
            self.video_slider.setMaximum(self.total_frames - 1)
            self.video_slider.setEnabled(True)
            self.play_button.setEnabled(True)
            self.stop_button.setEnabled(True)
            QApplication.processEvents()  # Process events to update UI
            
            # Set playback mode
            self.playback_mode = True

            # Update timer to use playback method
            try:
                self.timer.timeout.disconnect()
            except Exception:
                pass  # Ignore if no connections exist
            self.timer.timeout.connect(self.update_playback)
            
            # Update status
            self.statusBar.showMessage(f"Video loaded: {os.path.basename(file_path)}")
            QApplication.processEvents()  # Final UI update

            # Update detection marks on slider
            if hasattr(self, 'detection_frame_indices'):
                self.video_slider.set_detection_points(self.detection_frame_indices)

            self.log_message(f"Opened video file: {os.path.basename(file_path)}")

    def scan_existing_recordings(self):
        """Scan the recordings directory for date folders and mark them in the calendar"""
        if not os.path.exists(self.recordings_dir):
            return
            
        # Look for date folders (format: YYYY-MM-DD)
        date_folders = [f for f in os.listdir(self.recordings_dir) 
                       if os.path.isdir(os.path.join(self.recordings_dir, f)) and f.count('-') == 2]
        
        for date_folder in date_folders:
            try:
                # Check if the folder contains any video files
                folder_path = os.path.join(self.recordings_dir, date_folder)
                video_files = [f for f in os.listdir(folder_path) 
                              if f.endswith('.mp4') and os.path.isfile(os.path.join(folder_path, f))]
                
                if video_files:
                    # Parse the date from the folder name
                    year, month, day = map(int, date_folder.split('-'))
                    qdate = QDate(year, month, day)
                    
                    # Add to calendar
                    self.calendar.add_detection_date(qdate)
                    self.log_message(f"Found recordings for {date_folder}")
            except Exception as e:
                self.log_message(f"Error scanning folder {date_folder}: {str(e)}", "error")
    
    def clear_logs(self):
        self.log_viewer.clear()
        if hasattr(self, 'log_timestamps'):
            self.log_timestamps.clear()
    
    def buffer_playback(self, position):
        """
        Play video from buffer starting at the specified position
        """
        if not self.frame_buffer:
            self.log_message("No frames in buffer to play")
            return
            
        # Stop live updates
        self.timer.stop()
        
        # Calculate position in buffer
        buffer_position = int((position / self.video_slider.maximum()) * len(self.frame_buffer))
        buffer_position = max(0, min(buffer_position, len(self.frame_buffer) - 1))
        
        # Store the starting position
        self.buffer_play_position = buffer_position
        
        # Enable Go Live button when viewing buffer
        self.go_live_button.setEnabled(True)
        
        # Create a new timer for buffer playback
        if hasattr(self, 'buffer_timer'):
            self.buffer_timer.stop()
        
        self.buffer_timer = QTimer()
        self.buffer_timer.timeout.connect(self.update_buffer_playback)
        self.buffer_timer.start(33)  # ~30fps
        
        # Log the action
        self.log_message(f"Playing from buffer at position {buffer_position}/{len(self.frame_buffer)}")
        self.statusBar.showMessage("Buffer Playback: Use Go Live to return to live feed")

    def update_buffer_playback(self):
        """
        Update frame display during buffer playback
        """
        if not hasattr(self, 'buffer_play_position') or self.buffer_play_position >= len(self.frame_buffer):
            # End of buffer reached, stop playback
            self.buffer_timer.stop()
            return
        
        # Get frame from buffer
        frame = self.frame_buffer[self.buffer_play_position].copy()
        
        # Display timestamp
        if self.buffer_play_position < len(self.buffer_timestamps):
            timestamp = self.buffer_timestamps[self.buffer_play_position].strftime("%Y-%m-%d %H:%M:%S")
            
            # Calculate relative time position for display
            if len(self.buffer_timestamps) > 1:
                current_time = self.buffer_timestamps[self.buffer_play_position]
                latest_time = self.buffer_timestamps[-1]
                time_behind = (latest_time - current_time).total_seconds()
                
                # Add professional time-behind indicator (like sports broadcasts)
                if time_behind > 0:
                    # Create semi-transparent background for timestamp
                    overlay = frame.copy()
                    # Draw background rectangle
                    cv2.rectangle(overlay, 
                                 (frame.shape[1] - 150, 10), 
                                 (frame.shape[1] - 10, 40), 
                                 (0, 0, 0), 
                                 -1)
                    # Apply transparency
                    alpha = 0.7
                    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
                    
                    # Add time behind text with shadow effect
                    behind_text = f"-{int(time_behind)}s"
                    # Draw shadow
                    cv2.putText(frame, behind_text, 
                              (frame.shape[1] - 99, 31), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                    # Draw text
                    cv2.putText(frame, behind_text, 
                              (frame.shape[1] - 100, 30), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            
            # Add professional buffer indicator with timestamp
            # Create semi-transparent background
            overlay = frame.copy()
            cv2.rectangle(overlay, (5, 10), (250, 40), (0, 0, 0), -1)
            alpha = 0.7
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
            
            # Add buffer text with shadow
            buffer_text = f"BUFFER: {timestamp}"
            # Draw shadow
            cv2.putText(frame, buffer_text, (11, 31), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            # Draw text
            cv2.putText(frame, buffer_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # Convert frame to QImage and display
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        image = QImage(rgb_frame.data, w, h, w * ch, QImage.Format_RGB888)
        self.video_frame.setPixmap(QPixmap.fromImage(image))
        
        # Update slider position with smooth animation
        slider_position = int((self.buffer_play_position / len(self.frame_buffer)) * self.video_slider.maximum())
        if not self.video_slider.isSliderDown():
            self.video_slider.setValue(slider_position)
            
            # Add visual indicator to slider
            if hasattr(self, 'video_slider'):
                self.video_slider.current_position = slider_position
                self.video_slider.update()
        
        # Increment position for next frame
        self.buffer_play_position += 1
            
    def go_live(self):
        """
        Return to live video feed from buffer playback
        """
        # Stop buffer playback timer if it exists
        if hasattr(self, 'buffer_timer') and self.buffer_timer.isActive():
            self.buffer_timer.stop()
        
        if self.cap and self.cap.isOpened():
            # Resume the timer for live updates
            self.timer.start(30)  # 30ms = ~33fps
            
            # Disable the Go Live button as we're now live
            self.go_live_button.setEnabled(False)
            
            # Set slider to maximum position (most recent frame) with animation
            if hasattr(self, 'video_slider') and self.video_slider.isEnabled():
                # Create smooth animation to max position
                current_val = self.video_slider.value()
                max_val = self.video_slider.maximum()
                steps = 10
                step_size = (max_val - current_val) / steps
                
                # Use a timer for smooth animation
                self.live_animation_step = 0
                self.live_animation_current = current_val
                self.live_animation_target = max_val
                
                if hasattr(self, 'live_animation_timer'):
                    self.live_animation_timer.stop()
                
                self.live_animation_timer = QTimer()
                self.live_animation_timer.timeout.connect(self.animate_to_live)
                self.live_animation_timer.start(20)  # 20ms for smooth animation
            
            # Log the action
            self.log_message("Returned to live video feed")
            self.statusBar.showMessage("Live: Monitoring for objects")
    
    def animate_to_live(self):
        """
        Animate slider movement to live position
        """
        if not hasattr(self, 'live_animation_current') or not hasattr(self, 'live_animation_target'):
            return
            
        # Calculate next position
        self.live_animation_step += 1
        progress = min(1.0, self.live_animation_step / 10)  # 10 steps total
        
        # Use easing function for smooth animation
        # Quadratic easing out
        t = 1 - (1 - progress) * (1 - progress)
        
        new_pos = int(self.live_animation_current + 
                      (self.live_animation_target - self.live_animation_current) * t)
        
        # Update slider position
        self.video_slider.setValue(new_pos)
        
        # Stop animation when complete
        if progress >= 1.0:
            self.live_animation_timer.stop()
            
    def recording_mode_changed(self):
        """Handle changes to the recording mode selection"""
        self.continuous_recording_mode = self.continuous_recording_radio.isChecked()
        mode = "continuous" if self.continuous_recording_mode else "detection-based"
        self.log_message(f"Recording mode changed to {mode}")
        
        # Update UI or other settings based on the selected mode
        if self.continuous_recording_mode:
            self.no_detection_threshold = float('inf')  # Never stop recording automatically
        else:
            self.no_detection_threshold = 5  # Default 5 seconds threshold
            
    def apply_camera_settings(self):
        """Apply camera settings including FPS changes and detection model to current detection and recording"""
        # Get current FPS from spinbox
        fps_value = self.fps_spinbox.value()
        
        # Get selected detection model
        selected_model = self.model_combo.currentText()
        
        # Check if model has changed
        model_changed = False
        if hasattr(self, 'current_model') and self.current_model != selected_model:
            model_changed = True
            old_model = self.current_model
            self.current_model = selected_model
            self.log_message(f"Detection model changed from {old_model} to {selected_model}")
            self.alert_panel.add_alert(f"Detection model changed to {selected_model}", "info")
        elif not hasattr(self, 'current_model'):
            self.current_model = selected_model
            self.log_message(f"Detection model set to {selected_model}")
            self.alert_panel.add_alert(f"Detection model set to {selected_model}", "info")
        
        # Update timer interval for live detection
        if self.timer.isActive():
            ms_per_frame = int(1000 / fps_value)
            self.timer.setInterval(ms_per_frame)
            self.log_message(f"Updated detection frame rate to {fps_value} FPS ({ms_per_frame}ms per frame)")
        
        # If recording is active, restart it to apply new FPS settings
        was_recording = False
        if self.is_recording and self.recording:
            was_recording = True
            # Stop current recording
            try:
                self.recording.release()
            except Exception as e:
                self.log_message(f"Error releasing recording: {str(e)}", "error")
            self.recording = None
            self.is_recording = False
            
            # Restart recording with new FPS
            if was_recording:
                self.toggle_recording()
        
        # Update buffer size based on new FPS (5 minutes of frames)
        self.buffer_size = fps_value * 60 * 5
        
        # If model changed and detection is running, restart detection with new model
        if model_changed and self.detection_running:
            self.log_message(f"Restarting detection with new model: {selected_model}")
            # Stop current detection
            self.stop_detection()
            # Start detection with new model
            self.start_detection()
        
        # Update UI
        self.statusBar.showMessage(f"Settings saved successfully! Model: {selected_model}, FPS: {fps_value}")
        self.alert_panel.add_alert(f"Camera settings updated: {selected_model} model at {fps_value} FPS", "info")
        
        # Save settings for future sessions
        self.log_message(f"Camera settings saved: {selected_model} model at {fps_value} FPS")
        
        # Update video frame display
        if hasattr(self, 'video_frame'):
            self.video_frame.update()
        
        # Update buffer size based on FPS (5 minutes of frames)
        self.buffer_size = fps_value * 60 * 5
        
        # Update UI
        if hasattr(self, 'video_slider'):
            self.video_slider.setMaximum(self.buffer_size)
        
        # Switch to the Alerts tab to show the confirmation message
        self.right_panel.setCurrentIndex(2)  # Index 2 is the Alerts tab
        
        # Show success message in log panel
        self.log_message("Settings saved successfully!")
        
        self.alert_panel.add_alert(f"Settings saved successfully! Camera settings updated: {fps_value} FPS", "info")
        
        # Show success message in logs
        self.log_message("Settings saved successfully!")
        
        # Switch to Alerts tab to make the message visible
        self.right_panel.setCurrentIndex(2)  # Switch to Alerts tab
