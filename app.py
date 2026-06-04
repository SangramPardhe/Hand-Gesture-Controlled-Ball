import cv2
import mediapipe as mp
import pygame
import math
import sys
import numpy as np

# 1. Initialize Pygame Graphics Window
pygame.init()
WIDTH, HEIGHT = 800, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("AI Hand Controlled 3D Ball")
clock = pygame.time.Clock()

ball_radius = 100  # Default starting size
ball_color = [0, 150, 255]

# 2. Modern MediaPipe Hand Tracker Setup (Bypasses mp.solutions)
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path='gesture_recognizer.task')
options = vision.GestureRecognizerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1
)
recognizer = vision.GestureRecognizer.create_from_options(options)

# Open Webcam
cap = cv2.VideoCapture(0)
print("Running! Put your hand in front of the webcam. Pinch or spread your fingers.")

running = True
while running:
    for event in pygame.get() if hasattr(pygame, 'get') else pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape
    
    # Convert OpenCV frame (BGR) to MediaPipe image format (RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
    result = recognizer.recognize(mp_image)

    distance = 100  # Default fallback distance

    # 3. Extract Thumb and Index coordinates from the new API
    if result.hand_landmarks:
        landmarks = result.hand_landmarks[0] # Look at the first detected hand
        
        # Point 4 is Thumb Tip, Point 8 is Index Finger Tip
        thumb = landmarks[4]
        index = landmarks[8]

        # Convert normalized coordinates to actual screen pixel positions
        x1, y1 = int(thumb.x * w), int(thumb.y * h)
        x2, y2 = int(index.x * w), int(index.y * h)

        # Calculate distance between the two fingertips
        distance = math.hypot(x2 - x1, y2 - y1)
        
        # Visual feedback on the raw webcam window
        cv2.circle(frame, (x1, y1), 8, (255, 0, 0), cv2.FILLED)
        cv2.circle(frame, (x2, y2), 8, (0, 255, 0), cv2.FILLED)
        cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)

    # Show debugging webcam screen
    cv2.imshow("Webcam Tracking Feed", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    # 4. Map finger distance to Ball Radius
    ball_radius = int(np.interp(distance, [20, 220], [30, 260]))
    
    # Smooth out color intensity changes based on size
    color_intensity = int(np.interp(ball_radius, [30, 260], [100, 255]))
    ball_color = [color_intensity, 50, 255 - color_intensity]

    # 5. Render the 3D Glow Sphere
    screen.fill((15, 15, 25)) # Dark space background

    # Layered drawing for a fake 3D sphere look
    for i in range(ball_radius, 0, -4):
        layer_color = (
            min(255, ball_color[0] + (ball_radius - i) // 2),
            min(255, ball_color[1] + (ball_radius - i) // 3),
            min(255, ball_color[2])
        )
        pygame.draw.circle(screen, layer_color, (WIDTH // 2, HEIGHT // 2), i)

    pygame.display.flip()
    clock.tick(60)

cap.release()
cv2.destroyAllWindows()
recognizer.close()
pygame.quit()
sys.exit()