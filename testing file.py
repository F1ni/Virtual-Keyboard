import cv2
import mediapipe as mp
import time

from main import fingertip_id_for_mediapipe

# Define QWERTY rows (letters only)
keys = [
    list("QWERTYUIOP"),
    list("ASDFGHJKL"),
    list("ZXCVBNM"),

]

# Keyboard parameters
row_offset = [0, 40, 80]
key_width = 50
key_height = 50
start_x = 200   # left margin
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


# buttons = []
# for row_index, row in enumerate(keys):
#     for col_index, key in enumerate(row):
#         x = start_x + row_offset[row_index] + col_index * (key_width + gap)
#         y = start_y + row_index * (key_height + gap)
#         buttons.append(Button(key, x, y, key_width, key_height))
#
# # Spacebar: wide button
# space_x = start_x + 100  # shift to the right a bit
# space_y = start_y + 3 * (key_height + gap)  # below the 3rd row
# space_w = 400            # make it wide
# buttons.append(Button("SPACE", space_x, space_y, space_w, key_height))
#
# # Enter key: tall button on the right
# enter_x = space_x + space_w + 20  # right of spacebar
# enter_y = space_y
# enter_w = 150
# buttons.append(Button("ENTER", enter_x, enter_y, enter_w, key_height))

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

key_states = {button.label: {'pressed': False, "last_finger": None} for button in buttons}


if not cam.isOpened():
    print("error cannot open webcam")
    exit()


with mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.7) as hands:
    while True:
        success, frame = cam.read()
        if not success:
            print("cannot grab frame")
            break

        flipped = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # # process it
        # results = hands.process(rgb_frame)
        # # Default: no hover
        # hovered = set()
        # current_time = time.time()
        #
        # # draw landmarks
        # if results.multi_hand_landmarks and results.multi_handedness:
        #     currently_pressed = set()
        #     for hand_id, hand_landmarks in enumerate(results.multi_hand_landmarks):
        #         handedness = results.multi_handedness[hand_id].classification[0].label
        #         mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        #
        #         for fingertip_id in fingertip_id_for_mediapipe:
        #             finger = hand_landmarks.landmark[fingertip_id]
        #
        #             finger_x, finger_y = int(finger.x * w), int(finger.y * h)
        #             finger_z = finger.z
        #
        #
        #             finger_over_button = None
        #             for button in buttons:
        #                 if button.contains(finger_x, finger_y):
        #                     finger_over_button = button
        #                     break
        #
        #
        #         for button_label in key_states:
        #             if button_label not in currently_pressed:
        #                 key_states[button_label]['pressed'] = False
        #                 key_states[button_label]['last_finger'] = None
        #
        #
        # # draw the buttons
        # for button in buttons:
        #     is_pressed = key_states[button.label]['pressed']
        #     if is_pressed:
        #         button.draw(frame, pressed=True)  # green
        #     else:
        #         button.draw(frame)


        cv2.imshow("Webcam", frame)


        if cv2.waitKey(1) & 0xff == ord('q'):
            break

cam.release()
cv2.destroyAllWindows()


