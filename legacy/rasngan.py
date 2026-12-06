import cv2
import mediapipe as mp
import numpy as np
import random
import classHand as hand
import math

cap = cv2.VideoCapture(0)

detector = hand.HandDetector(maxHands=1)

particles = []

class Particle:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.size = random.randint(3, 7)
        self.color = (255, random.randint(0,255), 0)
        self.life = random.randint(10, 30)
        self.vx = random.uniform(-2, 2)
        self.vy = random.uniform(-2, 2)

    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.life -= 1

    def draw(self, img):
        if self.life > 0:
            cv2.circle(img, (int(self.x), int(self.y)), self.size, self.color, -1)

angle = 0

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)

    frame = detector.process_image(frame, False)

    lmList = detector.findPosition(frame)

    if len(lmList) != 0:
        
        finger = detector.findPositionFingers()

        if finger[0] and finger[1] and finger[2] and finger[3] and finger[4]:

            for hand in detector.result.multi_hand_landmarks:
                h, w, _ = frame.shape

                cx = int(hand.landmark[9].x * w)
                cy = int(hand.landmark[9].y * h)

                angle += 0.5
                x = cx + int(50 * np.cos(angle))
                y = cy + int(50 * np.sin(angle))

            # create particles
            for _ in range(5):
                particles.append(Particle(x, y))

    # update particles
    for p in particles[:]:
        p.update()
        p.draw(frame)
        if p.life <= 0:
            particles.remove(p)

    cv2.imshow("Power Hand", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
