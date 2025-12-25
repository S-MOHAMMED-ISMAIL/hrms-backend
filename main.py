# main.py
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import uvicorn
import pickle
import numpy as np
from PIL import Image
import io
import face_recognition
from typing import List, Tuple

# import the auth router (OK to import here)
from auth_login import router as auth_router

ENC_FILE = "encodings.pkl"
THRESHOLD = 0.42   # tuned value you found

# create the FastAPI app first
app = FastAPI(title="Face Recognition API (thresholded)")

# then include the auth router
app.include_router(auth_router)


# Global storage for loaded encodings
known_names: List[str] = []
known_encodings: np.ndarray = None  # shape (N, 128)


def load_encodings(enc_file: str = ENC_FILE) -> Tuple[List[str], np.ndarray]:
    """Load encodings.pkl and return (names_list, encodings_array)."""
    with open(enc_file, "rb") as f:
        enc_map = pickle.load(f)  # dict: name -> [np arrays]
    rows = []
    for name, arrs in enc_map.items():
        for a in arrs:
            rows.append((name, np.asarray(a, dtype=np.float32)))
    if not rows:
        return [], np.zeros((0, 128), dtype=np.float32)

    names = [r[0] for r in rows]
    encs = np.stack([r[1] for r in rows], axis=0).astype(np.float32)
    return names, encs


@app.on_event("startup")
def startup():
    global known_names, known_encodings
    known_names, known_encodings = load_encodings(ENC_FILE)
    print(f"Loaded {len(known_encodings)} known encodings for {len(set(known_names))} people.")


def best_match_for_encoding(query_enc: np.ndarray, threshold: float = THRESHOLD):
    """
    Compare single 128-d query to all known encodings.
    Returns (best_name_or_unknown, best_dist, matched_bool, best_idx)
    """
    if known_encodings is None or known_encodings.shape[0] == 0:
        return "unknown", None, False, None

    # L2 distance to each known encoding
    dists = np.linalg.norm(known_encodings - query_enc, axis=1)
    best_idx = int(np.argmin(dists))
    best_dist = float(dists[best_idx])
    best_name = known_names[best_idx]
    matched = best_dist <= threshold
    return (best_name if matched else "unknown", best_dist, matched, best_idx)


@app.post("/recognize-file")
async def recognize_file(file: UploadFile = File(...)):
    """
    Accepts a single image file upload (multipart/form-data).
    Returns list of faces found with name/dist/match.
    """
    contents = await file.read()
    try:
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")

    arr = np.asarray(img)  # H,W,3 uint8
    # find face locations and encodings
    locations = face_recognition.face_locations(arr)  # list of (top,right,bottom,left)
    encs = face_recognition.face_encodings(arr, known_face_locations=locations)

    results = []
    for loc, enc in zip(locations, encs):
        name, dist, matched, idx = best_match_for_encoding(np.asarray(enc, dtype=np.float32))
        results.append({
            "name": name,
            "distance": None if dist is None else round(dist, 4),
            "matched": bool(matched),
            "location": {"top": loc[0], "right": loc[1], "bottom": loc[2], "left": loc[3]},
            "matched_index": idx  # index into known_encodings, useful for debug
        })

    return JSONResponse({"faces_found": len(results), "results": results})


@app.get("/show-threshold")
def show_threshold():
    return {"threshold": THRESHOLD}


if __name__ == "__main__":
    # change host/port as needed; use workers=1 since face_recognition is CPU-bound and not async-friendly
    uvicorn.run("main:app", host="0.0.0.0", port=8000, log_level="info")
