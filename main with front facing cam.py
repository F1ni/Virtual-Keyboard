import cv2
import mediapipe as mp
import time
import pyautogui

# Define QWERTY rows (letters only)
keys = [
    list("QWERTYUIOP"),
    list("ASDFGHJKL"),
    list("ZXCVBNM"),

]

# Keyboard parameters
row_offset = [0, 40, 80]
key_width = 80
key_height = 80
start_x = 150   # left margin
start_y = 200   # top margin
gap = 10       # spacing between keys

class Button():
    def __init__(self, label, x, y, w=80, h=80):
        self.label = label
        self.x = x
        self.y = y
        self.w = w
        self.h = h


    def draw(self, img, color=(255, 255, 255), pressed=False):
        if pressed:
            color = (0, 255, 0)


        cv2.rectangle(img, (self.x, self.y), (self.x + self.w, self.y + self.h), color, 2)
        cv2.putText(img, self.label,
                    (self.x + 10, self.y + 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1, color, 2)

    def contains(self, px, py):
        return self.x <= px <= self.x + self.w and self.y <= py <= self.y + self.h


buttons = []
for row_index, row in enumerate(keys):
    for col_index, key in enumerate(row):
        x = start_x + row_offset[row_index] + col_index * (key_width + gap)
        y = start_y + row_index * (key_height + gap)
        buttons.append(Button(key, x, y, key_width, key_height))

# Spacebar: wide button
space_x = start_x + 100  # shift to the right a bit
space_y = start_y + 3 * (key_height + gap)  # below the 3rd row
space_w = 400            # make it wide
buttons.append(Button("SPACE", space_x, space_y, space_w, key_height))

# Enter key: tall button on the right
enter_x = space_x + space_w + 20  # right of spacebar
enter_y = space_y
enter_w = 150
buttons.append(Button("ENTER", enter_x, enter_y, enter_w, key_height))

# backspace
back_x = enter_x + enter_w + 20
back_y = enter_y
back_w = 175
buttons.append(Button("Remove", back_x, back_y, back_w, key_height))


# initalise the hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cam = cv2.VideoCapture(0)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)



frame_width = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))

fingertip_id_for_mediapipe = [4, 8, 12, 16, 20]
finger_names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]


last_hovered_key = {}
finger_extended =  {}

def is_finger_extended(hand_landmarks, fingertip_id, handedness):
    if fingertip_id == 4:  # Thumb
        if handedness == "Right":
            return hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x
        else:  # Left thumb is mirrored
            return hand_landmarks.landmark[4].x > hand_landmarks.landmark[3].x
    else:
        # For other fingers: tip above the joint → extended
        return hand_landmarks.landmark[fingertip_id].y < hand_landmarks.landmark[fingertip_id - 2].y



if not cam.isOpened():
    print("error cannot open webcam")
    exit()


with mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.7) as hands:
    while True:
        success, frame = cam.read()
        if not success:
            print("cannot grab frame")
            break


        # also works with flip code -1
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # process it
        results = hands.process(rgb_frame)
        # Default: no hover
        hovered = set()
        current_time = time.time()
        key_states = {button.label: {'pressed': False, "hovered": None} for button in buttons}


        # draw landmarks
        if results.multi_hand_landmarks and results.multi_handedness:
            currently_pressed = set()
            for hand_id, hand_landmarks in enumerate(results.multi_hand_landmarks):
                handedness = results.multi_handedness[hand_id].classification[0].label
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                for fingertip_id in fingertip_id_for_mediapipe:
                    finger = hand_landmarks.landmark[fingertip_id]
                    fingerAndHandId = (handedness, fingertip_id)
                    finger_x, finger_y = int(finger.x * w), int(finger.y * h)
                    finger_z = finger.z
                    hovered_key = None
                    for button in buttons:
                        if button.contains(finger_x, finger_y):
                            key_states[button.label]['hovered'] = True
                            hovered_key = button.label
                            break

                    extented_now = is_finger_extended(hand_landmarks, fingertip_id, handedness)

                    if fingerAndHandId not in finger_extended:
                        finger_extended[fingerAndHandId] = False
                        last_hovered_key[fingerAndHandId] = None


                    if extented_now:
                        last_hovered_key[fingerAndHandId] = hovered_key



                    if finger_extended[fingerAndHandId] and not extented_now:
                        if last_hovered_key[fingerAndHandId]:
                            print("pressed" + last_hovered_key[fingerAndHandId])
                            keyToPrint = last_hovered_key[fingerAndHandId].lower()
                            key_states[last_hovered_key[fingerAndHandId]]['pressed'] = True
                            last_hovered_key[fingerAndHandId] = None

                            if keyToPrint == "space":
                                pyautogui.press('space')
                            elif keyToPrint == "enter":
                                pyautogui.press('enter')
                            elif keyToPrint == "remove":
                                pyautogui.press('backspace')
                            else:
                                pyautogui.typewrite(keyToPrint.lower())


                    finger_extended[fingerAndHandId] = extented_now



        # draw the buttons
        for button in buttons:
            is_pressed = key_states[button.label]['hovered']
            if is_pressed:
                button.draw(frame, pressed=True)  # green
            else:
                button.draw(frame)


        cv2.imshow("Webcam", frame)


        if cv2.waitKey(1) & 0xff == ord('q'):
            break

cam.release()
cv2.destroyAllWindows()


