import cv2
import mediapipe as mp
import numpy as np
import time
import math
import random

cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

canvas = None
points = []

text_pos = [200, 200]
text = "Hello"
dragging = False

particles = []

class Particle:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.life = random.randint(5, 15)
        self.size = random.randint(2, 5)
        self.color = (0, random.randint(150,255), 255)
        self.vx = random.uniform(-2,2)
        self.vy = random.uniform(-2,2)

    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.life -= 1

    def draw(self, img):
        if self.life > 0:
            cv2.circle(img, (int(self.x), int(self.y)), self.size, self.color, -1)

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)

    if canvas is None:
        canvas = np.zeros_like(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        h, w, _ = frame.shape

        # index tip
        ix = int(hand.landmark[8].x * w)
        iy = int(hand.landmark[8].y * h)

        # thumb tip
        tx = int(hand.landmark[4].x * w)
        ty = int(hand.landmark[4].y * h)

        distance = math.hypot(tx - ix, ty - iy)

        # draw
        if distance > 40:
            points.append((ix, iy))

            # particles
            for _ in range(3):
                particles.append(Particle(ix, iy))

        # drag text
        if distance < 30:
            dragging = True
            text_pos = [ix, iy]
        else:
            dragging = False

        # draw lines
        for i in range(1, len(points)):
            cv2.line(canvas, points[i-1], points[i], (255, 255, 255), 5)

        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    # glow
    blur = cv2.GaussianBlur(canvas, (21,21), 0)
    frame = cv2.addWeighted(frame, 1, blur, 0.7, 0)

    # text
    cv2.putText(frame, text, tuple(text_pos),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,255), 3)

    # particles
    for p in particles[:]:
        p.update()
        p.draw(frame)
        if p.life <= 0:
            particles.remove(p)

    # clear if open hand
    if result.multi_hand_landmarks:
        fingers = []
        for id in [8,12,16,20]:
            if hand.landmark[id].y < hand.landmark[id-2].y:
                fingers.append(1)
            else:
                fingers.append(0)

        if sum(fingers) == 4:
            canvas = np.zeros_like(frame)
            points = []

    cv2.imshow("Air Drawing", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
