import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # hide TF logs

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
import argparse
import time
from collections import deque, Counter
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

OUT_CSV = "sign_data.csv"
MODEL_FILE = "model.joblib"

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def landmarks_to_features(landmarks):
    base_x, base_y, base_z = landmarks[0].x, landmarks[0].y, landmarks[0].z
    feat = []
    for lm in landmarks:
        feat.extend([lm.x - base_x, lm.y - base_y, lm.z - base_z])
    return feat

def ensure_csv():
    if not os.path.exists(OUT_CSV):
        header = [f"f{i}" for i in range(63)] + ["label"]
        pd.DataFrame(columns=header).to_csv(OUT_CSV, index=False)
def collect_mode():
    ensure_csv()
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                           min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(0)
    current_label = input("Enter initial label to record (e.g., 1, 2, 3...): ").strip()
    print("SPACE = capture sample, 'n' = change label, ESC = quit")
    saved = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Cannot access camera.")
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)

        if res.multi_hand_landmarks:
            for handlms in res.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, handlms, mp_hands.HAND_CONNECTIONS)

        cv2.putText(frame, f"Label: {current_label}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Collect (SPACE save)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        elif key == ord('n'):
            current_label = input("Enter new label: ").strip()
            print("Switched label to:", current_label)
        elif key == 32:  # SPACE capture
            if res.multi_hand_landmarks:
                lm = res.multi_hand_landmarks[0].landmark
                features = landmarks_to_features(lm)
                row = features + [current_label]
                df = pd.DataFrame([row])
                df.to_csv(OUT_CSV, mode='a', header=False, index=False)
                saved += 1
                print(f"[{saved}] Saved sample for '{current_label}'")
            else:
                print("No hand detected. Try again.")
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("Collection finished. File:", OUT_CSV)

def train_mode():
    if not os.path.exists(OUT_CSV):
        print("No data file found. Run collect mode first.")
        return

    df = pd.read_csv(OUT_CSV)
    df = df.dropna()
    print("Total samples:", len(df))

    if df.shape[0] < 10:
        print("Too few samples. Collect more data.")
        return

    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values

    # No stratify (handles small dataset)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42
    )

    clf = RandomForestClassifier(n_estimators=150, random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    print("Accuracy on test set:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))
    joblib.dump(clf, MODEL_FILE)
    print("Model saved to", MODEL_FILE)

def run_mode():
    if not os.path.exists(MODEL_FILE):
        print("Model not found. Run train mode first.")
        return

    clf = joblib.load(MODEL_FILE)
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                           min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(0)
    WINDOW = 7
    preds_window = deque(maxlen=WINDOW)

    print("Running realtime recognition (Sign ➜ Text). Press ESC to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Camera error.")
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)
        pred_label = None
        if res.multi_hand_landmarks:
            handlms = res.multi_hand_landmarks[0].landmark
            mp_drawing.draw_landmarks(frame, res.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)
            feat = np.array(landmarks_to_features(handlms)).reshape(1, -1)
            try:
                pred_label = clf.predict(feat)[0]
                preds_window.append(pred_label)
            except Exception:
                preds_window.append(None)
        else:
            preds_window.append(None)
        window_items = [p for p in preds_window if p is not None]
        final = None
        if window_items:
            final = Counter(window_items).most_common(1)[0][0]
        h, w, _ = frame.shape
        cv2.rectangle(frame, (0, h - 150), (w, h), (0, 0, 0), -1)
        cv2.putText(frame, "Detected Sign:", (20, h - 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        if final:
            # Convert prediction safely to string (handles numeric labels too)
            text_display = str(final).upper()
            cv2.putText(frame, text_display, (20, h - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 255, 0), 4, cv2.LINE_AA)
        else:
            cv2.putText(frame, "NO HAND", (20, h - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 255), 4, cv2.LINE_AA)
        cv2.imshow("Sign to Text", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
def main():
    parser = argparse.ArgumentParser(description="Sign Language -> Text single-file tool")
    parser.add_argument("mode", choices=["collect", "train", "run"], help="Mode: collect / train / run")
    args = parser.parse_args()
    if args.mode == "collect":
        collect_mode()
    elif args.mode == "train":
        train_mode()
    elif args.mode == "run":
        run_mode()
if __name__ == "__main__":
    main()
