AirDraw 🎨✋
A real-time hand gesture drawing application that lets you draw in the air using your webcam and computer vision.

Features
Version 1: Basic Drawing
Real-time hand tracking with MediaPipe

Basic drawing with index finger

Green color drawing on black canvas

Version 2: Drawing Toggle
Spacebar to pause/resume drawing

Visual status indicator

Improved user control

Version 3: Start Control
S key to start tracking

Spacebar to toggle drawing

Status text overlay

Version 4: Dual Display
Separate camera view and canvas windows

White canvas with black drawing

Better visual separation

Version 5: Save & Clear
C key to clear canvas

P key to save drawing as PNG

Automatic filename with timestamp

Version 6: Enhanced Features
Grid overlay for better positioning

Smoother drawing with motion smoothing

Improved saving with white background

Better hand tracking confidence

Version 7: Advanced Tools (Final Version)
Brush size control: +/- keys

Eraser tool: E key to toggle

Eraser size control: [/] keys

Installation
# Clone the repository
git clone https://github.com/ZamzamMursel/AirDraw.git
cd AirDraw

# Install required packages
pip install opencv-python mediapipe numpy

Run any version:
python version1/main.py
Basic Controls (All Versions)
ESC: Exit application

S: Start tracking (v3+)

Space: Toggle drawing on/off

Advanced Controls (v5+)
C: Clear canvas

P: Save drawing as PNG file

Tool Controls (v7)
+/-: Increase/decrease brush size

E: Toggle eraser mode

[/]: Decrease/increase eraser size

Requirements
Python 3.7+

OpenCV (opencv-python)

MediaPipe (mediapipe)

NumPy (numpy)

Webcam

Project Structure
AirDraw/
├── version1/  # Basic drawing
├── version2/  # Toggle control
├── version3/  # Start control
├── version4/  # Dual display
├── version5/  # Save & clear
├── version6/  # Enhanced features
└── version7/  # Advanced tools (Final)

How It Works
Uses MediaPipe for hand landmark detection

Tracks index finger tip position

Draws lines between consecutive finger positions

Provides real-time visual feedback

Tips for Best Results
Ensure good lighting

Keep hand within camera view

Use solid background for better tracking

Start with version 1 to understand basics

Version Progression
Each version adds new features while maintaining core functionality:

v1-v3: Core drawing and controls

v4-v5: Display and saving features

v6-v7: Advanced tools and optimization

Start with version1 for basic understanding and progress to version7 for full feature set!

Draw in the air and see your creations come to life!

The file writer has grown with AI assistance.
