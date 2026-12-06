import cv2
import mediapipe as mp
import numpy

class HandDetector:
    def __init__(self, mode=False, maxHands=2, detectionCon=0.5, trackCon=0.5):
        self.mode = mode
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxHands,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon
        )
        self.mpDraw = mp.solutions.drawing_utils
        self.listTopFingers = [4, 8, 12, 16, 20]

    def process_image(self, image, draw=True):

        video = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.result = self.hands.process(video)

        if draw:
            if self.result.multi_hand_landmarks:
                for handLms in self.result.multi_hand_landmarks:
                    self.mpDraw.draw_landmarks(image, handLms, self.mpHands.HAND_CONNECTIONS)

        return image

    def findPosition(self, image, handLms=0):

        self.lmList = []

        if self.result.multi_hand_landmarks:
            finHand = self.result.multi_hand_landmarks[handLms]
            for id, lm in enumerate(finHand.landmark):
                h, w, c = image.shape
                cx, cy = int(lm.x * w), int(lm.y * h)

                self.lmList.append([id, cx, cy])

        return self.lmList

    def findPositionFingers(self):

        countFingers = []

        if self.lmList[self.listTopFingers[0]][1] < self.lmList[self.listTopFingers[0] - 1][1]:
            countFingers.append(1)
        else:
            countFingers.append(0)

        for i in range(1, 5):
            if self.lmList[self.listTopFingers[i]][2] < self.lmList[self.listTopFingers[i] - 2][2]:
                countFingers.append(1)
            else:
                countFingers.append(0)

        return countFingers


def main():
    cap = cv2.VideoCapture(0)

    detector = HandDetector()

    while True:
        ret, video = cap.read()
        video = cv2.flip(video, 1)

        detector.process_image(video)

        cv2.imshow('Kaido', video)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
