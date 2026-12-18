import hashlib
import os
import pickle
import cv2
import cv2.face
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
NAMES_PATH = os.path.join(DATA_DIR, "names.pkl")
FACES_PATH = os.path.join(DATA_DIR, "faces_data.pkl")
TRAINER_PATH = os.path.join(DATA_DIR, "trainer.yml")
ID_MAP_PATH = os.path.join(DATA_DIR, "id_map.pkl")

FACE_SIZE = (100, 100)


def preprocess_face(crop_img):
    """Resize and histogram-equalize a grayscale face crop to 100x100 uint8."""
    if crop_img.ndim == 3:
        crop_img = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(crop_img, FACE_SIZE)
    return cv2.equalizeHist(resized)


def extract_face_feature(face_100):
    """Extract an L2-normalized multi-cue (intensity + Sobel edge) feature vector."""
    if face_100.shape != FACE_SIZE:
        face_100 = preprocess_face(face_100)
    else:
        face_100 = cv2.equalizeHist(face_100)

    center = face_100[10:90, 10:90].astype(np.float32)

    intensity = cv2.resize(center, (40, 40)).flatten()
    intensity = intensity - float(np.mean(intensity))
    i_norm = float(np.linalg.norm(intensity))
    if i_norm > 1e-6:
        intensity = intensity / i_norm

    gx = cv2.Sobel(center, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(center, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    grad_vec = cv2.resize(grad, (32, 32)).flatten()
    g_norm = float(np.linalg.norm(grad_vec))
    if g_norm > 1e-6:
        grad_vec = grad_vec / g_norm

    combined = np.concatenate([intensity * 0.7, grad_vec * 0.3]).astype(np.float32)
    c_norm = float(np.linalg.norm(combined))
    if c_norm > 1e-8:
        combined = combined / c_norm
    return combined


def compute_biometric_hash(face_samples):
    """Compute a deterministic SHA-256 signature from a voter's mean quantized face template."""
    if not face_samples:
        return None
    stacked = np.asarray([preprocess_face(f) for f in face_samples], dtype=np.float32)
    mean_face = np.mean(stacked, axis=0)
    small = cv2.resize(mean_face, (16, 16), interpolation=cv2.INTER_AREA)
    quantized = np.clip((small // 16).astype(np.uint8), 0, 15).tobytes()
    return hashlib.sha256(quantized).hexdigest()


def check_frame_quality(gray_crop, min_size=70, min_sharpness=25.0):
    """Validate face crop size and focus sharpness to reject blurry or tiny captures."""
    if gray_crop is None or gray_crop.size == 0:
        return False, "Empty face crop"
    h, w = gray_crop.shape[:2]
    if w < min_size or h < min_size:
        return False, f"Move closer to camera (face too small: {w}x{h})"
    lap_var = float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())
    if lap_var < min_sharpness:
        return False, "Image too blurry, hold steady in good lighting"
    return True, "OK"


def check_liveness_motion(face_samples, min_mean_diff=0.8):
    """Reject frozen frames or static printed/screen photos with near-zero micro-motion."""
    if len(face_samples) < 5:
        return False, 0.0
    diffs = []
    for idx in range(1, len(face_samples)):
        prev_img = np.asarray(face_samples[idx - 1], dtype=np.float32)
        curr_img = np.asarray(face_samples[idx], dtype=np.float32)
        diffs.append(float(np.mean(np.abs(curr_img - prev_img))))
    avg_diff = float(np.mean(diffs)) if diffs else 0.0
    return avg_diff >= min_mean_diff, avg_diff


def _compute_centroid(images):
    vecs = [extract_face_feature(img) for img in images]
    if not vecs:
        return None
    centroid = np.mean(vecs, axis=0).astype(np.float32)
    norm = float(np.linalg.norm(centroid))
    if norm > 1e-8:
        centroid = centroid / norm
    return centroid


def load_biometric_index(registered_voter_ids=None):
    """Load LBPH recognizer, id_map, and per-voter normalized feature centroids."""
    recognizer = None
    id_map = {}
    centroids = {}

    if os.path.exists(TRAINER_PATH) and os.path.exists(ID_MAP_PATH):
        try:
            rec = cv2.face.LBPHFaceRecognizer.create()
            rec.read(TRAINER_PATH)
            with open(ID_MAP_PATH, "rb") as f:
                loaded_map = pickle.load(f)
            if isinstance(loaded_map, dict) and loaded_map:
                recognizer = rec
                id_map = loaded_map
        except Exception as e:
            print("Error loading LBPH trainer:", e)

    if os.path.exists(NAMES_PATH) and os.path.exists(FACES_PATH):
        try:
            with open(NAMES_PATH, "rb") as f:
                names = pickle.load(f)
            with open(FACES_PATH, "rb") as f:
                faces = pickle.load(f)
            if len(names) == len(faces) and len(names) > 0:
                grouped = {}
                for vid, flat in zip(names, faces):
                    vid_str = str(vid)
                    grouped.setdefault(vid_str, []).append(np.asarray(flat, dtype=np.uint8).reshape(FACE_SIZE))
                for vid_str, imgs in grouped.items():
                    c = _compute_centroid(imgs)
                    if c is not None:
                        centroids[vid_str] = c
        except Exception as e:
            print("Error loading facial templates:", e)

    # Fallback: index saved dataset images for registered voters missing from faces_data.pkl
    if os.path.exists(DATASET_DIR):
        allowed = set(str(v) for v in registered_voter_ids) if registered_voter_ids is not None else None
        for entry in os.listdir(DATASET_DIR):
            if allowed is not None and entry not in allowed:
                continue
            if entry in centroids:
                continue
            voter_dir = os.path.join(DATASET_DIR, entry)
            if not os.path.isdir(voter_dir):
                continue
            imgs = []
            for fname in sorted(os.listdir(voter_dir)):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    im = cv2.imread(os.path.join(voter_dir, fname), cv2.IMREAD_GRAYSCALE)
                    if im is not None:
                        imgs.append(preprocess_face(im))
            if imgs:
                c = _compute_centroid(imgs)
                if c is not None:
                    centroids[entry] = c

    return {
        "recognizer": recognizer,
        "id_map": id_map,
        "centroids": centroids,
    }


def identify_face(face_100, biometric_index, claimed_voter_id=None):
    """Run dual LBPH + cosine similarity matching on a single preprocessed 100x100 face."""
    recognizer = biometric_index.get("recognizer")
    id_map = biometric_index.get("id_map", {})
    centroids = biometric_index.get("centroids", {})

    lbph_id = "Unknown"
    lbph_conf = 999.0
    if recognizer is not None and id_map:
        try:
            label, conf = recognizer.predict(face_100)
            lbph_conf = float(conf)
            lbph_id = str(id_map.get(label, "Unknown"))
        except Exception:
            lbph_id = "Unknown"
            lbph_conf = 999.0

    feat = extract_face_feature(face_100)
    cos_scores = {vid: float(np.dot(feat, c)) for vid, c in centroids.items()}
    sorted_cos = sorted(cos_scores.items(), key=lambda kv: kv[1], reverse=True)

    cos_id = sorted_cos[0][0] if sorted_cos else None
    cos_score = sorted_cos[0][1] if sorted_cos else 0.0
    cos_second_score = sorted_cos[1][1] if len(sorted_cos) > 1 else 0.0
    cos_margin = cos_score - cos_second_score
    claimed_cos_score = cos_scores.get(str(claimed_voter_id), 0.0) if claimed_voter_id is not None else 0.0
    lbph_cos_score = cos_scores.get(lbph_id, 0.0) if lbph_id != "Unknown" else 0.0

    duplicate_match_id = None
    if claimed_voter_id is None or lbph_id != str(claimed_voter_id):
        if lbph_id != "Unknown" and lbph_conf < 70.0 and (not centroids or lbph_cos_score >= 0.78):
            duplicate_match_id = lbph_id
        elif (
            lbph_id != "Unknown"
            and cos_id == lbph_id
            and lbph_conf < 78.0
            and cos_score >= 0.82
        ):
            duplicate_match_id = lbph_id
    if duplicate_match_id is None and cos_id is not None:
        if claimed_voter_id is None or cos_id != str(claimed_voter_id):
            if cos_score >= 0.87 and (len(centroids) == 1 or cos_margin >= 0.03):
                duplicate_match_id = cos_id

    verified_match = False
    if claimed_voter_id is not None and duplicate_match_id is None:
        claimed_str = str(claimed_voter_id)
        if lbph_id == claimed_str and lbph_conf < 70.0 and (not centroids or claimed_cos_score >= 0.78):
            verified_match = True
        elif (
            cos_id == claimed_str
            and claimed_cos_score >= 0.86
            and (recognizer is None or lbph_id == claimed_str or lbph_conf < 80.0)
        ):
            verified_match = True

    return {
        "lbph_id": lbph_id,
        "lbph_conf": lbph_conf,
        "cos_id": cos_id,
        "cos_score": cos_score,
        "cos_margin": cos_margin,
        "claimed_cos_score": claimed_cos_score,
        "duplicate_match_id": duplicate_match_id,
        "verified_match": verified_match,
    }


def verify_batch_not_duplicate(face_samples, exclude_voter_id, biometric_index, cosine_threshold=0.87):
    """Compare full captured face batch against all existing voters to block duplicate enrollment."""
    centroids = biometric_index.get("centroids", {})
    recognizer = biometric_index.get("recognizer")
    id_map = biometric_index.get("id_map", {})

    batch_imgs = [preprocess_face(f) for f in face_samples]
    batch_centroid = _compute_centroid(batch_imgs)
    if batch_centroid is not None and centroids:
        best_id = None
        best_sim = -1.0
        for vid, c in centroids.items():
            if exclude_voter_id is not None and str(vid) == str(exclude_voter_id):
                continue
            sim = float(np.dot(batch_centroid, c))
            if sim > best_sim:
                best_sim = sim
                best_id = vid
        if best_id is not None and best_sim >= cosine_threshold:
            return True, best_id, best_sim

    if recognizer is not None and id_map and batch_imgs:
        votes = {}
        for im in batch_imgs:
            try:
                label, conf = recognizer.predict(im)
                if conf < 72.0:
                    pred_id = str(id_map.get(label, "Unknown"))
                    if pred_id != "Unknown" and pred_id != str(exclude_voter_id):
                        votes[pred_id] = votes.get(pred_id, 0) + 1
            except Exception:
                continue
        if votes:
            top_id, top_count = max(votes.items(), key=lambda kv: kv[1])
            if top_count >= max(5, len(batch_imgs) // 3):
                return True, top_id, float(top_count) / len(batch_imgs)

    return False, None, 0.0

