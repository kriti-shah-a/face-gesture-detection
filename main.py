import cv2
import math
import mediapipe as mp

# ---- Setup MediaPipe ----
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles
mp_holistic = mp.solutions.holistic
mp_face = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
mp_pose  = mp.solutions.pose

# ---- Load images to toggle ----
img_closed = cv2.imread("nailong1.png")  # shown when mouth CLOSED
img_open   = cv2.imread("nailong2.png")  # shown when mouth OPEN
img_open_hand = cv2.imread("nailong3.png") # mouth OPEN + hand detected
img_closed_hand = cv2.imread("images.png") # mouth CLOSED + hand detected



if img_closed is None or img_open is None:
    raise FileNotFoundError("Make sure picture1.png and picture2.png are in this folder (or use full paths).")

# Optionally resize the toggle window to something reasonable
TARGET_W, TARGET_H = 480, 360
img_closed = cv2.resize(img_closed, (TARGET_W, TARGET_H))
img_open   = cv2.resize(img_open,   (TARGET_W, TARGET_H))
img_open_hand = cv2.resize(img_open_hand, (TARGET_W, TARGET_H))
img_closed_hand = cv2.resize(img_closed_hand, (TARGET_W, TARGET_H))

# ---- Helpers ----
def l2(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def get_xy(landmark, w, h):
    return (landmark.x * w, landmark.y * h)

# Indices we use (MediaPipe Face Mesh):
UPPER_LIP = 13
LOWER_LIP = 14
EYE_RIGHT_OUTER = 33   # subject's right eye outer corner
EYE_LEFT_OUTER  = 263  # subject's left eye outer corner

# Add mouth corners for smile detection
MOUTH_LEFT = 61
MOUTH_RIGHT = 291

# Thresholds (tweak if needed)
MOUTH_OPEN_THRESHOLD = 0.065   # normalized by inter-ocular distance
HYSTERESIS = 0.008             # prevents flicker (use a band around the threshold)

SMILE_RATIO_THRESHOLD = 1.00  

# Anti-flicker state
mouth_is_open = False
stable_frames_required = 3
stability_counter = 0

cap = cv2.VideoCapture(0)

with mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as holistic:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(rgb)
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # # Draw landmarks
        # if results.face_landmarks:
        #     mp_drawing.draw_landmarks(
        #         image, results.face_landmarks,
        #         mp_face.FACEMESH_TESSELATION,
        #         mp_styles.get_default_face_mesh_tesselation_style(),
        #         mp_styles.get_default_face_mesh_tesselation_style()
        #     )
        # if results.left_hand_landmarks:
        #     mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_hands.HAND_CONNECTIONS)
        # if results.right_hand_landmarks:
        #     mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_hands.HAND_CONNECTIONS)
        # if results.pose_landmarks:
        #     mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        # ---- Mouth open/close detection ----
        state_for_frame = mouth_is_open  # default to current state
        show_img = img_closed

        if results.face_landmarks:
            h, w = image.shape[:2]
            lm = results.face_landmarks.landmark

            # Get key points
            upper = get_xy(lm[UPPER_LIP], w, h)
            lower = get_xy(lm[LOWER_LIP], w, h)
            eye_r = get_xy(lm[EYE_RIGHT_OUTER], w, h)
            eye_l = get_xy(lm[EYE_LEFT_OUTER],  w, h)

            mouth_gap = l2(upper, lower)
            eye_width = l2(eye_r, eye_l) + 1e-6  # avoid div by zero
            mouth_open_ratio = mouth_gap / eye_width

            # smile width ratio
            mouth_left = get_xy(lm[MOUTH_LEFT], w, h)
            mouth_right = get_xy(lm[MOUTH_RIGHT], w, h)
            mouth_smile_ratio = l2(mouth_left, mouth_right) / eye_width

            # Hysteresis band to reduce flicker
            open_thr  = MOUTH_OPEN_THRESHOLD + HYSTERESIS/2
            close_thr = MOUTH_OPEN_THRESHOLD - HYSTERESIS/2

            is_smiling = mouth_smile_ratio > SMILE_RATIO_THRESHOLD

            if mouth_is_open:
                # close if clearly below close_thr OR clearly smiling
                if (mouth_open_ratio < close_thr) or is_smiling:
                    stability_counter += 1
                else:
                    stability_counter = 0
                if stability_counter >= stable_frames_required:
                    state_for_frame = False
                    stability_counter = 0
            else:
                # open only if above open_thr AND not smiling
                if (mouth_open_ratio > open_thr) and (not is_smiling):
                    stability_counter += 1
                else:
                    stability_counter = 0
                if stability_counter >= stable_frames_required:
                    state_for_frame = True
                    stability_counter = 0

            # Debug (optional)
            cv2.putText(image, f"OpenRatio: {mouth_open_ratio:.3f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2, cv2.LINE_AA)
            cv2.putText(image, f"SmileRatio: {mouth_smile_ratio:.3f}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2, cv2.LINE_AA)
            


        mouth_is_open = state_for_frame
        hand_present = (results.left_hand_landmarks is not None) or \
                       (results.right_hand_landmarks is not None)

        if mouth_is_open and hand_present:
            show_img = img_open_hand          # nailong3.jpg
        elif (not mouth_is_open) and hand_present:
            show_img = img_closed_hand        # nailong4.png (NEW)
        elif mouth_is_open:
            show_img = img_open               # nailong2.png
        else:
            show_img = img_closed             # nailong1.png

        # ---- Show windows ----
        cv2.imshow("Holistic Webcam Feed", image)
        cv2.imshow("Mouth State", show_img)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
