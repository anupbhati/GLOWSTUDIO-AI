"""Download only published pretrained weights; photo data is never sent."""
from pathlib import Path
import hashlib
import shutil
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
MODELS=ROOT/"models"
ASSETS={
    "face": ("face_landmarker.task",
       "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
       "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"),
    "hair": ("selfie_multiclass_256x256.tflite",
       "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite",
       "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"),
}

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def ensure_model(name):
    filename,url,digest=ASSETS[name]
    MODELS.mkdir(parents=True,exist_ok=True)
    path=MODELS/filename
    if path.is_file() and sha(path)==digest:
        return path
    temp=path.with_suffix(path.suffix+".download")
    try:
        with urllib.request.urlopen(url,timeout=90) as response, temp.open("wb") as f:
            shutil.copyfileobj(response,f)
        if sha(temp)!=digest:
            raise RuntimeError("Model checksum mismatch. Download aborted; see README for sources.")
        temp.replace(path)
    except Exception as exc:
        temp.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download {filename}. Connect to the internet or download the exact model from {url} into models/.") from exc
    return path

def main():
    for key in ASSETS:
        print(f"Ready: {ensure_model(key)}")

if __name__=="__main__":
    main()
