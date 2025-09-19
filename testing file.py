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
start_x = 200  # left margin
start_y = 200  # top margin
gap = 10  # spacing between keys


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
space_w = 400  # make it wide
buttons.append(Button("SPACE", space_x, space_y, space_w, key_height))

# Enter key: tall button on the right
enter_x = space_x + space_w + 20  # right of spacebar
enter_y = space_y
enter_w = 150
buttons.append(Button("ENTER", enter_x, enter_y, enter_w, key_height))

# Initialize the hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cam = cv2.VideoCapture(0)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

frame_width = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Fingertips and reference points for top-down view
fingertip_id_for_mediapipe = [4, 8, 12, 16, 20]
finger_names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]

# For top-down view, we'll use wrist (0) or palm center as stable reference
WRIST_ID = 0

# TOP-DOWN APPROACH 1: Relative to stable hand reference point (wrist/palm)
# Store z-distances relative to wrist - this accounts for wrist movement
left_rest_relative_to_wrist = {fid: None for fid in fingertip_id_for_mediapipe}
right_rest_relative_to_wrist = {fid: None for fid in fingertip_id_for_mediapipe}
left_press_relative_to_wrist = {fid: None for fid in fingertip_id_for_mediapipe}
right_press_relative_to_wrist = {fid: None for fid in fingertip_id_for_mediapipe}

# Calibration variables
calibrating = False
calibration_step = 0
calibration_start_time = None

midpoint_left_threshold = {fid: None for fid in fingertip_id_for_mediapipe}
midpoint_right_threshold = {fid: None for fid in fingertip_id_for_mediapipe}

# Sensitivity settings for top-down view
press_sensitivity = 0.015  # How much finger must move down relative to wrist to register press

# Button state tracking
key_states = {button.label: {'pressed': False, 'last_finger': None} for button in buttons}
last_press_time = {button.label: 0 for button in buttons}
debounce_delay = 0.1  # 100ms debounce


def get_finger_z_relative_to_wrist(landmarks, fingertip_id):
    """
    For top-down camera: Calculate finger z-position relative to wrist.
    This makes measurements independent of overall hand height changes.
    """
    wrist_z = landmarks.landmark[WRIST_ID].z
    finger_z = landmarks.landmark[fingertip_id].z

    # Return relative z-distance (finger_z - wrist_z)
    # Positive values mean finger is further from camera than wrist
    # Negative values mean finger is closer to camera than wrist
    return finger_z - wrist_z


def calibrate_hands(results_hand):
    """Calibrate rest positions - measure finger positions relative to wrist"""
    global left_rest_relative_to_wrist, right_rest_relative_to_wrist

    print("Calibrating rest positions (hands relaxed, fingers hovering)...")
    if results_hand.multi_hand_landmarks and results_hand.multi_handedness:
        for hand_id, hand_handedness in enumerate(results_hand.multi_handedness):
            which_hand = hand_handedness.classification[0].label
            landmarks = results_hand.multi_hand_landmarks[hand_id]
            print(f"Calibrating {which_hand} hand")

            for finger_id in fingertip_id_for_mediapipe:
                relative_z = get_finger_z_relative_to_wrist(landmarks, finger_id)

                if which_hand == "Left":
                    right_rest_relative_to_wrist[finger_id] = relative_z
                elif which_hand == "Right":
                    left_rest_relative_to_wrist[finger_id] = relative_z


if not cam.isOpened():
    print("Error: Cannot open webcam")
    exit()

typed_text = ""  # Track what's been typed

with mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.7) as hands:
    while True:
        success, frame = cam.read()
        if not success:
            print("Cannot grab frame")
            break

        frame = cv2.flip(frame, -1)
        h, w, _ = frame.shape

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        # Calibration trigger
        key = cv2.waitKey(1) & 0xff
        if key == ord('c'):
            calibrating = True
            print("Calibration started")
            calibrate_hands(results)
            calibration_step = 1
            calibration_start_time = time.time()

        # Calibration process for top-down view
        if calibrating and results.multi_hand_landmarks and results.multi_handedness:
            if calibration_step <= len(fingertip_id_for_mediapipe):
                fid = fingertip_id_for_mediapipe[calibration_step - 1]
                name = finger_names[calibration_step - 1]
                left_max_relative_z = -999  # Most positive (furthest from camera)
                right_max_relative_z = -999

                # Display calibration instruction
                cv2.putText(frame, f"PRESS DOWN {name} fingers (simulate key press)", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(frame, f"Hold for 4 seconds", (50, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                for hand_id, handedness in enumerate(results.multi_handedness):
                    which_hand = handedness.classification[0].label
                    landmarks = results.multi_hand_landmarks[hand_id]
                    relative_z = get_finger_z_relative_to_wrist(landmarks, fid)

                    if which_hand == "Left":
                        right_max_relative_z = max(right_max_relative_z, relative_z)
                    else:
                        left_max_relative_z = max(left_max_relative_z, relative_z)

                # Wait for finger press
                if time.time() - calibration_start_time > 4:
                    if right_max_relative_z > -999:
                        right_press_relative_to_wrist[fid] = right_max_relative_z
                    if left_max_relative_z > -999:
                        left_press_relative_to_wrist[fid] = left_max_relative_z

                    calibration_step += 1
                    calibration_start_time = time.time()

                    if calibration_step > len(fingertip_id_for_mediapipe):
                        calibrating = False
                        print("Calibration completed!")

                        # Calculate thresholds for top-down view
                        for fingerprint_id in fingertip_id_for_mediapipe:
                            # For right hand
                            if (right_press_relative_to_wrist[fingerprint_id] is not None and
                                    right_rest_relative_to_wrist[fingerprint_id] is not None):
                                rest_z = right_rest_relative_to_wrist[fingerprint_id]
                                press_z = right_press_relative_to_wrist[fingerprint_id]

                                # Threshold is midpoint between rest and press positions
                                midpoint_right_threshold[fingerprint_id] = (rest_z + press_z) / 2

                            # For left hand
                            if (left_press_relative_to_wrist[fingerprint_id] is not None and
                                    left_rest_relative_to_wrist[fingerprint_id] is not None):
                                rest_z = left_rest_relative_to_wrist[fingerprint_id]
                                press_z = left_press_relative_to_wrist[fingerprint_id]

                                midpoint_left_threshold[fingerprint_id] = (rest_z + press_z) / 2

                        print("Calibration data:")
                        print(f"Right thresholds: {midpoint_right_threshold}")
                        print(f"Left thresholds: {midpoint_left_threshold}")

        # Main detection logic for top-down view
        hovered_buttons = set()
        current_time = time.time()

        if not calibrating and results.multi_hand_landmarks and results.multi_handedness:
            currently_pressed = set()

            for hand_id, hand_landmarks in enumerate(results.multi_hand_landmarks):
                handedness = results.multi_handedness[hand_id].classification[0].label
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Get the appropriate threshold dictionary
                if handedness == "Left":
                    threshold_dict = midpoint_left_threshold
                else:
                    threshold_dict = midpoint_right_threshold

                # Process each finger individually
                for finger_idx, fingertip_id in enumerate(fingertip_id_for_mediapipe):
                    finger = hand_landmarks.landmark[fingertip_id]
                    finger_x, finger_y = int(finger.x * w), int(finger.y * h)

                    # Calculate current z-position relative to wrist
                    current_relative_z = get_finger_z_relative_to_wrist(hand_landmarks, fingertip_id)

                    finger_id = f"{handedness}_{finger_idx}"

                    # Find which button this specific finger is over (if any)
                    finger_over_button = None
                    for button in buttons:
                        if button.contains(finger_x, finger_y):
                            finger_over_button = button
                            hovered_buttons.add(button)
                            break

                    # Only check for press if this finger is over a button
                    if finger_over_button is not None:
                        # For top-down view: finger is "pressed" when it moves down (positive z relative to wrist)
                        # compared to the calibrated threshold
                        finger_is_pressed = (threshold_dict[fingertip_id] is not None and
                                             current_relative_z > threshold_dict[fingertip_id])

                        if finger_is_pressed:
                            currently_pressed.add(finger_over_button.label)

                            # Only register new key press if not already pressed
                            if (not key_states[finger_over_button.label]['pressed'] and
                                    current_time - last_press_time[finger_over_button.label] > debounce_delay):

                                key_states[finger_over_button.label]['pressed'] = True
                                key_states[finger_over_button.label]['last_finger'] = finger_id
                                last_press_time[finger_over_button.label] = current_time

                                # Handle the key press
                                if finger_over_button.label == "SPACE":
                                    typed_text += " "
                                elif finger_over_button.label == "ENTER":
                                    typed_text += "\n"
                                else:
                                    typed_text += finger_over_button.label.lower()

                                print(f"Key pressed: {finger_over_button.label} by finger {finger_idx} ({handedness})")
                                print(
                                    f"  Relative Z: {current_relative_z:.4f}, Threshold: {threshold_dict[fingertip_id]:.4f}")

            # Reset button states for buttons not currently being pressed
            for button_label in key_states:
                if button_label not in currently_pressed:
                    if key_states[button_label]['pressed']:
                        print(f"Key released: {button_label}")
                    key_states[button_label]['pressed'] = False
                    key_states[button_label]['last_finger'] = None

        # Draw the keyboard
        for button in buttons:
            is_pressed = key_states[button.label]['pressed']
            if button in hovered_buttons and is_pressed:
                button.draw(frame, pressed=True)  # Green for pressed
            elif button in hovered_buttons:
                button.draw(frame, color=(255, 255, 0))  # Yellow for hover
            else:
                button.draw(frame)  # White for normal

        # Display typed text
        if typed_text:
            lines = typed_text.split('\n')
            for i, line in enumerate(lines[-5:]):  # Show last 5 lines
                cv2.putText(frame, line[:50], (50, frame_height - 150 + i * 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Show calibration status and instructions
        if not calibrating:
            if any(v is not None for v in midpoint_left_threshold.values()) or \
                    any(v is not None for v in midpoint_right_threshold.values()):
                cv2.putText(frame, "Calibrated - Ready to type", (50, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(frame, "Press keys by moving fingers DOWN", (50, 130),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            else:
                cv2.putText(frame, "Press 'c' to calibrate for top-down view", (50, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(frame, "1. First: hands relaxed, fingers hovering", (50, 130),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, "2. Then: press each finger down when prompted", (50, 160),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("Virtual Keyboard - Top-Down View", frame)

        if key == ord('q'):
            break
        elif key == ord('r'):  # Reset typed text
            typed_text = ""

cam.release()
cv2.destroyAllWindows()

print("Final typed text:")
print(typed_text)