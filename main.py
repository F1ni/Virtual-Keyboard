

import cv2
import mediapipe as mp
import time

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

# initalise the hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cam = cv2.VideoCapture(0)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)



frame_width = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))

# fingertips
fingertip_id_for_mediapipe = [4, 8, 12, 16, 20]
finger_names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
left_wrist_rest_z = 0
right_wrist_rest_z = 0
wrist_rest = None

# calibration storage
left_rest = {fid: None for fid in fingertip_id_for_mediapipe}
right_rest = {fid: None for fid in fingertip_id_for_mediapipe}
rest_dict = None
left_threshold = {fid: None for fid in fingertip_id_for_mediapipe}
right_threshold = {fid: None for fid in fingertip_id_for_mediapipe}

calibrating = False
calibration_step = 0
calibration_start_time = None

midpoint_left_threshold = {fid: None for fid in fingertip_id_for_mediapipe}
midpoint_right_threshold = {fid: None for fid in fingertip_id_for_mediapipe}

left_offset = 0# 0.035
right_offset = 0 # 0.035

key_states = {button.label: {'pressed': False, "last_finger": None} for button in buttons}

# delay between each press
last_press_time = {button.label: 0 for button in buttons}
delay = 0.1 # 100ms delay


press_threshold_addition = -0.025


def calibrate_hands(resultsHand):
    global left_rest, right_rest, right_wrist_rest_z, left_wrist_rest_z

    print("calibrating rest positions")
    if resultsHand.multi_hand_landmarks and resultsHand.multi_handedness:
        for hand_id, hand_handedness in enumerate(resultsHand.multi_handedness):
            which_hand = hand_handedness.classification[0].label
            landmarks = resultsHand.multi_hand_landmarks[hand_id]
            print(which_hand)

            # get the rest position of the wrist
            if which_hand == "Left":
                right_wrist_rest_z = landmarks.landmark[0].z
            elif which_hand == "Right":
                left_wrist_rest_z = landmarks.landmark[0].z

            print(right_wrist_rest_z)
            print(left_wrist_rest_z)

            for finger_id in fingertip_id_for_mediapipe:
                z = landmarks.landmark[finger_id].z

                if which_hand == "Left":
                    right_rest[finger_id] = z
                elif which_hand == "Right":
                    left_rest[finger_id] = z







if not cam.isOpened():
    print("error cannot open webcam")
    exit()


with mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.7) as hands:
    while True:
        success, frame = cam.read()
        if not success:
            print("cannot grab frame")
            break

        frame = cv2.flip(frame, -1)
        h, w, _ = frame.shape

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # process it
        results = hands.process(rgb_frame)

        if cv2.waitKey(1) & 0xff == ord('c'):
            calibrating = True
            print("calibration started")
            calibrate_hands(results)
            calibration_step = 1
            calibration_start_time = time.time()


        # calibration
        if calibrating and results.multi_hand_landmarks and results.multi_handedness:
            fid = fingertip_id_for_mediapipe[calibration_step - 1]
            name = finger_names[calibration_step - 1]
            left_min_z = 999
            right_min_z = 999

            # Display calibration instruction
            cv2.putText(frame, f"Lift BOTH {name} fingers", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            print("lift up BOTH " + name + "Fingers")

            for hand_id, handedness in enumerate(results.multi_handedness):
                which_hand = handedness.classification[0].label
                landmarks = results.multi_hand_landmarks[hand_id]
                z = landmarks.landmark[fid].z

                if which_hand == "Left":
                    right_min_z = min(right_min_z, z)
                else:
                    left_min_z = min(left_min_z, z)






            # wait 2-3 seconds for lift
            if time.time() - calibration_start_time > 4:
                for hand_id, hand_handedness in enumerate(results.multi_handedness):
                    which_hand = hand_handedness.classification[0].label
                    if right_min_z != 999:
                        right_threshold[fid] = right_min_z
                    if left_min_z != 999:
                        left_threshold[fid] = left_min_z

                calibration_step += 1
                calibration_start_time = time.time()

                if calibration_step > 5:
                    calibrating = False
                    print("Completed")
                    print(right_threshold)
                    print(left_threshold)
                    for i, fingerprint_id in enumerate(fingertip_id_for_mediapipe):
                        midpoint_right_threshold[fingerprint_id] = (right_threshold[fingerprint_id] + right_rest[fingerprint_id] - right_offset) / 2
                        midpoint_left_threshold[fingerprint_id] = (left_threshold[fingerprint_id] + left_rest[fingerprint_id] + left_offset) / 2
                    # try here by switching the signs
                    print("midpoint right" + str(midpoint_right_threshold))
                    print("midpoint left" + str(midpoint_left_threshold))


        # Default: no hover
        hovered = set()
        current_time = time.time()

        # draw landmarks
        if not calibrating and results.multi_hand_landmarks and results.multi_handedness:
            currently_pressed = set()
            for hand_id, hand_landmarks in enumerate(results.multi_hand_landmarks):
                handedness = results.multi_handedness[hand_id].classification[0].label
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                if handedness == "Left":
                    rest_dict = midpoint_left_threshold
                    wrist_rest = left_wrist_rest_z
                else:
                    rest_dict = midpoint_right_threshold
                    wrist_rest = right_wrist_rest_z
                # pressed_this_frame = set()

                for finger_idx, fingertip_id in enumerate(fingertip_id_for_mediapipe):
                    finger = hand_landmarks.landmark[fingertip_id]
                    # knuckle = hand_landmarks.landmark[knuckle_id]

                    finger_x, finger_y = int(finger.x * w), int(finger.y * h)
                    finger_z = finger.z
                    # print("resting threshold: " + str(rest_dict[fingertip_id]))
                    # print("fingerz " + str(finger_z))
                    finger_id = f"{handedness}_{finger_idx}"

                    finger_over_button = None
                    for button in buttons:
                        if button.contains(finger_x, finger_y):
                            finger_over_button = button
                            break



                    if rest_dict[fingertip_id] is not None and wrist_rest is not None and (finger_z - wrist_rest) < rest_dict[fingertip_id]:
                        currently_pressed.add(button.label)
                        # button pressed
                        # if that key is not already pressed
                        if not key_states[button.label]['pressed'] and current_time - last_press_time[button.label] > delay and finger_over_button is not None:

                            key_states[finger_over_button.label]['pressed'] = True
                            key_states[finger_over_button.label]['last_finger'] = finger_id
                            last_press_time[finger_over_button.label] = current_time

                            # hovered.add(button)
                            # print("button pressed")

                        print(f"Key pressed: {button.label}")
                        # pressed_this_frame.add(button.label)
                        # break


                for button_label in key_states:
                    if button_label not in currently_pressed:
                        key_states[button_label]['pressed'] = False
                        key_states[button_label]['last_finger'] = None

                # i think there is something wrong with the button turn off logic


        # calibration at the start or a button for the calibration

        # have a max threshold: like if rest is a z value of 0.12. then make the threshold like 0.17.
        # (just add like 0.03 and make that the threshold )
        # and then see if the finger goes above it and comes back down.
        # or just above it


        # draw the buttons
        for button in buttons:
            is_pressed = key_states[button.label]['pressed']
            if is_pressed:
                button.draw(frame, pressed=True)  # green
            else:
                button.draw(frame)


        cv2.imshow("Webcam", frame)

        if cv2.waitKey(1) & 0xff == ord('q'):
            break

cam.release()
cv2.destroyAllWindows()