"""Generate automatic localized edit masks, plus user-supplied region controls."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops
from .analysis import OVAL, LEFT_EYE, RIGHT_EYE, LIPS
from .assets import ensure_model

# This semantic model has labels: background, hair, body-skin, face-skin, clothes, others.
def segment_hair(image):
    import mediapipe as mp
    p=ensure_model("hair")
    opts=mp.tasks.vision.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(p)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        output_category_mask=True, output_confidence_masks=False)
    with mp.tasks.vision.ImageSegmenter.create_from_options(opts) as model:
        rgb=np.ascontiguousarray(np.asarray(image.convert("RGB")))
        result=model.segment(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
        labels=result.category_mask.numpy_view().copy()
    if labels.ndim==3:
        labels=labels[...,0]
    return Image.fromarray((labels==1).astype(np.uint8)*255).resize(image.size,Image.Resampling.NEAREST)

def _polygon(size, vertices):
    m=Image.new("L",size)
    ImageDraw.Draw(m).polygon([tuple(v) for v in vertices],fill=255)
    return m

def _dilate(mask, amount):
    radius=int(max(0,min(64,round(amount))))
    if not radius:
        return mask
    try:
        import cv2
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
        return Image.fromarray(cv2.dilate(np.asarray(mask),kernel))
    except ImportError:
        return mask.filter(ImageFilter.MaxFilter(2*radius+1))

def _ellipse(size, box):
    m=Image.new("L",size)
    ImageDraw.Draw(m).ellipse(tuple(box),fill=255)
    return m

def _bbox(p, ids, pad):
    pts=p[ids]; low=pts.min(axis=0)-pad; high=pts.max(axis=0)+pad
    return (*low,*high)

def masks_for(image, face, hair_seg=None, expansion=.16, volume=False, full_beard=False):
    """Mask selected hair or beard while protecting landmarks. Inputs are pixel coordinates.

    Hair masks include segmented existing hair plus a head halo for changing silhouette.
    Beard masks include lower cheeks, chin and mustache and preserve the lips/nose.
    """
    size=image.size
    p=face.points
    fw=max(1,np.linalg.norm(p[234]-p[454]))
    fh=max(1,np.linalg.norm(p[10]-p[152]))
    x=float((p[234,0]+p[454,0])/2)
    top=float(p[10,1])
    chin=float(p[152,1])
    eye_y=float((p[33,1]+p[263,1])/2)
    lip_y=float((p[0,1]+p[17,1])/2)
    expand=float(np.clip(expansion,0,.45))
    oval=_polygon(size,p[OVAL])
    faceguard=_dilate(oval,fw*.015)
    # A smooth ellipsoidal cap allows a new haircut to occupy nearby background or bare scalp.
    halo=_ellipse(size,(x-fw*(.55+expand*.38),top-fh*(.45+expand+(.16 if volume else 0)),
                        x+fw*(.55+expand*.38),eye_y+fh*.05))
    # Semantic hair is limited to a neighborhood of the head, rejecting unrelated hair.
    region=Image.new("L",size); d=ImageDraw.Draw(region)
    d.rectangle((x-fw*(.85+expand),top-fh*.95,x+fw*(.85+expand),chin+fh*.42),fill=255)
    existing=Image.new("L",size)
    if hair_seg is not None:
        seg=hair_seg.convert("L").resize(size,Image.Resampling.NEAREST).point(lambda v:255 if v>127 else 0)
        existing=ImageChops.multiply(seg,region)
        existing=_dilate(existing,fw*(.025+expand*.05))
    hair=ImageChops.subtract(ImageChops.lighter(existing,halo),faceguard)

    # Lower jaw shape, with diagonal cheek limits from face contour to mouth corners.
    lower_ids=OVAL[OVAL.index(454):OVAL.index(234)+1]
    lower=p[lower_ids].copy()
    # Expand slightly beyond the jaw; fuller styles get more room below the chin.
    if full_beard:
        low_scale=np.clip((lower[:,1]-eye_y)/max(1,chin-eye_y),0,1)
        lower[:,0]+=(lower[:,0]-x)*.10*low_scale
        lower[:,1]+=fh*.12*low_scale
    else:
        low_scale=np.clip((lower[:,1]-lip_y)/max(1,chin-lip_y),0,1)
        lower[:,1]+=fh*.022*low_scale
    # Coordinates traverse right cheek -> chin -> left cheek -> left mouth -> right mouth.
    upper=np.array([p[61]+[-fw*.065,-fh*.055],
                    [p[61,0],lip_y-fh*.025],
                    [p[291,0],lip_y-fh*.025],
                    p[291]+[fw*.065,-fh*.055]])
    beard=_polygon(size,np.concatenate([lower,upper]))
    # Mustache band stays narrow; avoids the shape of eyes and nose.
    nose_y=float(p[2,1]); upper_lip=float(p[0,1])
    if upper_lip>nose_y:
        mustache=_ellipse(size,(min(p[61,0],p[291,0])-fw*.035,nose_y-fh*.005,
                                max(p[61,0],p[291,0])+fw*.035,upper_lip+fh*.045))
        beard=ImageChops.lighter(beard,mustache)
    # Guard the actual lip outline, nose and eyes, not the whole lower face.
    lip_guard=_dilate(_polygon(size,p[LIPS]),fw*.024)
    nose_guard=_ellipse(size,_bbox(p,[168,1,2,98,327,129,358],fw*.009))
    eye_guard=_dilate(ImageChops.lighter(_polygon(size,p[LEFT_EYE]),_polygon(size,p[RIGHT_EYE])),fw*.05)
    protection=ImageChops.lighter(lip_guard,ImageChops.lighter(nose_guard,eye_guard))
    beard=ImageChops.subtract(beard,protection)
    # Do not allow hair or beard masks to touch core features.
    hair=ImageChops.subtract(hair,protection)
    return {"hair":hair,"beard":beard,"hair_protection":faceguard,"feature_protection":protection}

def get_edit_mask(masks, hair=False, beard=False):
    if not hair and not beard:
        raise ValueError("Select at least one grooming edit.")
    out=Image.new("L",masks["hair"].size)
    if hair:
        out=ImageChops.lighter(out,masks["hair"])
    if beard:
        out=ImageChops.lighter(out,masks["beard"])
    if not out.getbbox():
        raise ValueError("The edit area is empty. Use a better-framed portrait.")
    return out
