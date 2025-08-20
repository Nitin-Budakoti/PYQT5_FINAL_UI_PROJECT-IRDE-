import sys
import cv2
import os
import datetime
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QPushButton, QLabel, QSlider, QFileDialog,
    QSplashScreen
)
from PyQt5.QtGui import QImage, QPixmap, QPainter, QColor, QFont
from PyQt5.QtCore import QTimer, Qt, QSize

from ui_component import VIPERS_UI

if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # Set application-wide font
    font = QFont("Segoe UI", 10)
    app.setFont(font)
    
    # Create splash screen
    splash_pixmap = QPixmap(400, 300)
    splash_pixmap.fill(QColor(30, 39, 46))
    
    # Add content to splash screen
    painter = QPainter(splash_pixmap)
    painter.setPen(QColor(0, 168, 133))  # #00a885
    painter.setFont(QFont("Segoe UI", 36, QFont.Bold))
    painter.drawText(splash_pixmap.rect(), Qt.AlignCenter, "VIPERS")
    
    # Add version and loading text
    painter.setPen(QColor(236, 240, 241))  # #ecf0f1
    painter.setFont(QFont("Segoe UI", 12))
    painter.drawText(splash_pixmap.rect().adjusted(0, 80, 0, 0), Qt.AlignCenter, "Video Processing & Enhanced Recognition System")
    painter.drawText(splash_pixmap.rect().adjusted(0, 120, 0, 0), Qt.AlignCenter, "Version 1.0")
    painter.drawText(splash_pixmap.rect().adjusted(0, 160, 0, 0), Qt.AlignCenter, "Loading...")
    painter.end()
    
    splash = QSplashScreen(splash_pixmap)
    splash.show()
    
    # Process events to display splash immediately
    app.processEvents()
    
    # Create main window
    window = VIPERS_UI()
    
    # Close splash and show main window after a delay
    QTimer.singleShot(2000, lambda: {
        splash.finish(window),
        window.show()
    })
    
    sys.exit(app.exec_())
