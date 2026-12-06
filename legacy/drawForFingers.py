import cv2
import classHand as hand
import numpy as np
# import pygame


cap = cv2.VideoCapture(0)
cap.set(3,1280)
cap.set(4,720)

detector = hand.HandDetector(detectionCon=0.85)

# pygame.mixer.init()
# draw_sound = pygame.mixer.Sound('sound/draw.mp3')

# channel = pygame.mixer.Channel(0)
is_drawing = False
sound_on = False
###########################
drawColor = (255, 255, 255)
xp, yp = 0, 0
###########################

imgCanvas = np.zeros((720, 1280, 3), np.uint8)

while True:
    _, frame = cap.read()

    frame = cv2.flip(frame, 1)

    frame = detector.process_image(frame, False)
    lmList = detector.findPosition(frame)

    if len(lmList) != 0:

        x1, y1 = lmList[8][1:]
        x2, y2 = lmList[12][1:]


        fingers = detector.findPositionFingers()

        if fingers[1] and fingers[2] and fingers[0]:
            cv2.rectangle(frame,(x1,y1 - 20),(x2,y2 + 20), (255, 255, 255), 2)
            cv2.rectangle(frame,(x1,y1 - 18),(x2,y2 + 18), drawColor, cv2.FILLED)
            xp, yp = 0,0

        if fingers[1] and fingers[2] and not fingers[0]:
            xp, yp = 0, 0
            drawColor = (255, 0, 0)
        if fingers[1] and fingers[2] and fingers[3] and not fingers[0]:
            xp, yp = 0, 0
            drawColor = (0, 250, 0)
        if fingers[1] and fingers[2] and fingers[3] and fingers[4] and not fingers[0]:
            xp, yp = 0, 0
            drawColor = (0, 0,250)
        if not fingers[1] and not fingers[2] and not fingers[3] and not fingers[4] and not fingers[0]:
            xp, yp = 0, 0
            drawColor = (0, 0, 0)

        if fingers[1] and not fingers[2] or not fingers[1]:
            cv2.circle(frame,(x1,y1),15, drawColor, cv2.FILLED)
           
            is_drawing = True

            if xp == 0 and yp == 0:
                xp, yp = x1, y1



            if drawColor == (0, 0, 0):
                cv2.line(frame, (xp, yp), (x1, y1), drawColor, 60)
                cv2.line(imgCanvas, (xp, yp), (x1, y1), drawColor, 60)
            else:
                cv2.line(frame,(xp,yp),(x1,y1),drawColor, 15)
                cv2.line(imgCanvas,(xp,yp),(x1,y1),drawColor, 15)

            xp, yp = x1, y1
        
        else:
            is_drawing = False

        # if is_drawing and not sound_on:
        #     channel.play(draw_sound, loops=-1)
        #     sound_on = True

        # if not is_drawing and sound_on:
        #     channel.stop
        #     sound_on = False

    imgGray = cv2.cvtColor(imgCanvas, cv2.COLOR_BGR2GRAY)
    _, imgInv = cv2.threshold(imgGray, 50, 255, cv2.THRESH_BINARY_INV)
    imgInv = cv2.cvtColor(imgInv, cv2.COLOR_GRAY2BGR)

    frame = cv2.bitwise_and(frame, imgInv)
    frame = cv2.bitwise_or(frame, imgCanvas)

    cv2.imshow("Draw Fingers", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
