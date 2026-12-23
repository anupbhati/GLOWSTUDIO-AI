"""Photo loading, padding and exact preservation of unmasked pixels."""
from io import BytesIO
from PIL import Image, ImageOps, ImageFilter
import numpy as np

def read_photo(data: bytes) -> Image.Image:
    with Image.open(BytesIO(data)) as src:
        if src.width*src.height > 36_000_000:
            raise ValueError("Photo is too large. Use an image under 36 megapixels.")
        im=ImageOps.exif_transpose(src).convert("RGB")
    if min(im.size)<128:
        raise ValueError("Photo is too small. Use at least 128 pixels per side.")
    im.thumbnail((1600,1600),Image.Resampling.LANCZOS)
    return im

def png_bytes(image):
    b=BytesIO(); image.save(b,format="PNG")
    return b.getvalue()

def letterbox(image, mask, resolution):
    """Preserve aspect ratio; edge padding provides natural context for inpainting."""
    if image.size != mask.size:
        raise ValueError("Image and mask must have identical dimensions.")
    w,h=image.size
    scale=min(resolution/w,resolution/h)
    nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
    x,y=(resolution-nw)//2,(resolution-nh)//2
    resized=image.convert("RGB").resize((nw,nh),Image.Resampling.LANCZOS)
    arr=np.asarray(resized)
    arr=np.pad(arr,((y,resolution-nh-y),(x,resolution-nw-x),(0,0)),mode="edge")
    work=Image.fromarray(arr)
    workmask=Image.new("L",(resolution,resolution))
    workmask.paste(mask.convert("L").resize((nw,nh),Image.Resampling.NEAREST),(x,y))
    return work,workmask,(x,y,x+nw,y+nh)

def preserve_unmasked(original, generated, mask, feather=3):
    """Blend inward only: wherever mask == 0, pixel values remain byte-identical."""
    orig=original.convert("RGB")
    gen=generated.convert("RGB").resize(orig.size,Image.Resampling.LANCZOS)
    binary=mask.convert("L").point(lambda v: 255 if v>127 else 0)
    alpha=binary.filter(ImageFilter.GaussianBlur(feather)) if feather else binary
    alpha=Image.fromarray(np.minimum(np.asarray(alpha),np.asarray(binary)))
    return Image.composite(gen,orig,alpha)

def overlay_mask(image,mask):
    tint=Image.new("RGB",image.size,"#3dd9b1")
    alpha=mask.convert("L").point(lambda val: int(val*.58))
    return Image.composite(tint,image.convert("RGB"),alpha)

def compare_images(original, edited):
    w,h=original.size
    combined=Image.new("RGB",(2*w,h),"white")
    combined.paste(original,(0,0)); combined.paste(edited.resize((w,h)),(w,0))
    return combined


def context_box(mask, margin=.75):
    """Crop around the editable region with enough surrounding portrait context."""
    bbox=mask.getbbox()
    if bbox is None: raise ValueError("Empty edit mask.")
    x0,y0,x1,y1=bbox
    width,height=mask.size
    cx,cy=(x0+x1)/2,(y0+y1)/2
    side=max(x1-x0,y1-y0)*(1+2*margin)
    def interval(center,bound):
        target=min(bound,max(1,round(side)))
        left=max(0,min(bound-target,round(center-target/2)))
        return left,left+target
    a,b=interval(cx,width)
    c,d=interval(cy,height)
    return a,c,b,d
