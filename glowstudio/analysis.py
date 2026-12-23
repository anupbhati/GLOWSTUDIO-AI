"""Face landmark geometry; no face-recognition or biometric identity matching."""
from dataclasses import dataclass
import numpy as np
from PIL import Image, ImageDraw
from .assets import ensure_model

# MediaPipe Face Mesh landmark contour indices.
OVAL = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,
        400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]
LEFT_EYE = [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246]
RIGHT_EYE = [362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398]
LIPS = [61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146]
NOSE = [168,6,197,195,5,4,1,19,94,2,97,98,129,49,48,64,102,240,99,60,75,
        290,305,309,250,328,294,278,279,358,327]
GUIDES = [("Face length",10,152),("Cheek width",234,454),("Forehead width",54,284),("Jaw width",172,397)]

@dataclass
class FaceResult:
    points: np.ndarray
    shape: str
    ratios: dict
    warnings: list[str]

class PortraitError(ValueError):
    pass

def classify_ratios(length_ratio, forehead_ratio, jaw_ratio):
    """Transparent hand-tuned rules, not a trained face-shape classifier."""
    if length_ratio >= 1.57:
        return "Oblong"
    if forehead_ratio >= .88 and jaw_ratio <= .73:
        return "Heart"
    if forehead_ratio < .82 and jaw_ratio < .79 and length_ratio > 1.19:
        return "Diamond"
    if length_ratio <= 1.23:
        return "Square" if jaw_ratio >= .83 else "Round"
    if jaw_ratio >= .87 and length_ratio <= 1.40:
        return "Square"
    return "Oval"

def analyze_points(points, size):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[0] < 468 or p.shape[1] != 2 or not np.isfinite(p).all():
        raise PortraitError("Invalid facial landmarks.")
    def dist(a,b): return float(np.linalg.norm(p[a]-p[b]))
    length, width, forehead, jaw = (dist(a,b) for _,a,b in GUIDES)
    if width < 30:
        raise PortraitError("Face is too small. Move closer and use a clear portrait.")
    ratios = {"Length / cheek": length / width, "Forehead / cheek": forehead / width, "Jaw / cheek": jaw / width}
    shape = classify_ratios(*ratios.values())
    w,h = size
    warnings=[]
    if width < .20*w or length < .20*h:
        warnings.append("The face is small in the frame; a closer head-and-shoulders photo gives better results.")
    eye_line = p[263] - p[33]
    roll = abs(np.degrees(np.arctan2(eye_line[1], eye_line[0])))
    if min(roll, abs(180-roll)) > 12:
        warnings.append("The head is tilted. Face-shape estimates and edit masks work best with an upright face.")
    left, right = dist(1,234), dist(1,454)
    if min(left,right) / max(left,right,1) < .68:
        warnings.append("The face appears turned. Try a front-facing photo for better proportions.")
    if min(p[10][1],p[152][1],p[234][0],w-p[454][0]) < 8:
        warnings.append("The face is near an image edge. Include the full head, chin and some background.")
    return FaceResult(p,shape,ratios,warnings)

def detect_face(image: Image.Image) -> FaceResult:
    import mediapipe as mp
    path=ensure_model("face")
    opts=mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=2, min_face_detection_confidence=.5, min_face_presence_confidence=.5)
    arr=np.ascontiguousarray(np.asarray(image.convert("RGB")))
    mp_img=mp.Image(image_format=mp.ImageFormat.SRGB,data=arr)
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as model:
        faces=model.detect(mp_img).face_landmarks
    if len(faces) != 1:
        raise PortraitError("No face detected. Try brighter lighting and one clear frontal face." if not faces else "More than one face detected. Crop to one person first.")
    w,h=image.size
    points=np.array([(v.x*w,v.y*h) for v in faces[0]])
    return analyze_points(points,image.size)

def annotated_photo(image, result):
    im=image.convert("RGB").copy()
    d=ImageDraw.Draw(im)
    p=result.points
    contour=[tuple(p[i]) for i in OVAL]
    width=max(2,round(im.width/260))
    d.line(contour+[contour[0]], fill="#42e6b3", width=width)
    colors=["#57e6cf","#ffce8b","#bfa9ff","#ff8e8e"]
    for (_,a,b),c in zip(GUIDES,colors):
        d.line([tuple(p[a]),tuple(p[b])],fill=c,width=width)
        for i in (a,b):
            x,y=p[i]; r=max(3,width*1.6)
            d.ellipse((x-r,y-r,x+r,y+r),fill=c)
    return im
