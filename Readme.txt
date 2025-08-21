PYQT Application Setup Guide
============================

Requirements:
- Python 3.8 or higher
- All dependencies listed in Requirement.txt

Installation:
1. Create a virtual environment (recommended):
   python -m venv venv
   venv\Scripts\activate

2. Install requirements:
   pip install -r Requirement.txt

3. Run the application:
   python main.py

Project Structure:
- main.py: Main application entry point
- ui_component.py: UI components and logic
- yolov8/: Contains YOLOv8 face detection model

Note: Make sure you have proper permissions to access your webcam if using camera features.