import pickle
import numpy as np
import os
import cv2
import cv2.face
from datetime import datetime

from biometrics import DATA_DIR, NAMES_PATH, FACES_PATH, TRAINER_PATH, ID_MAP_PATH


def train_and_optimize():
    print("--- Secure LBPH Training Started ---")
    os.makedirs(DATA_DIR, exist_ok=True)

    if not os.path.exists(NAMES_PATH) or not os.path.exists(FACES_PATH):
        print("Error: No biometric data found to train. Please register voters first.")
        return False

    try:
        with open(NAMES_PATH, 'rb') as f:
            voter_ids = pickle.load(f)
        with open(FACES_PATH, 'rb') as f:
            faces = pickle.load(f)

        if len(voter_ids) != len(faces):
            print(f"Error: Mismatched biometric data counts ({len(voter_ids)} IDs vs {len(faces)} faces).")
            return False

        print(f"Loaded {len(faces)} samples from {len(set(voter_ids))} registered voters.")

        # Guard for empty voter_ids list/faces
        if not voter_ids or len(faces) == 0:
            print("No samples left. Deleting trainer and id_map files.")
            for p in [TRAINER_PATH, ID_MAP_PATH]:
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except Exception as err:
                        print(f"Error removing {p}: {err}")
            return True

        # LBPH requires integer labels
        unique_ids = sorted(list(set(str(vid) for vid in voter_ids)))
        id_to_label = {vid: i for i, vid in enumerate(unique_ids)}
        label_to_id = {i: vid for i, vid in enumerate(unique_ids)}

        with open(ID_MAP_PATH, 'wb') as f:
            pickle.dump(label_to_id, f)

        labels = np.array([id_to_label[str(vid)] for vid in voter_ids], dtype=np.int32)

        recognizer = cv2.face.LBPHFaceRecognizer.create()
        face_images = [cv2.equalizeHist(np.asarray(face, dtype=np.uint8).reshape(100, 100)) for face in faces]

        recognizer.train(face_images, labels)
        recognizer.save(TRAINER_PATH)

        print(f"Secure LBPH Training Complete. Trainer saved to: {TRAINER_PATH}")
        print(f"System robustness improved. Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        return True

    except Exception as e:
        print(f"Error during secure training: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    train_and_optimize()
