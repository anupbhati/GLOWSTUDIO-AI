"""Local Stable Diffusion inpainting. Model imports and downloads are lazy."""
import os
# Use CPU for unsupported MPS operations, not remote inference.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK","1")
import threading
from PIL import Image
from .images import letterbox, preserve_unmasked, context_box

MODEL_ID="stable-diffusion-v1-5/stable-diffusion-inpainting"
NEGATIVE="different person, distorted face, altered eyes, altered nose, distorted lips, extra face, wig, cartoon, painting, blurry, low quality, artificial plastic skin"
_LOCK=threading.Lock()
_PIPE=None
_DEVICE=None

def choose_device(requested="auto"):
    import torch
    if requested=="cpu": return "cpu"
    if requested=="auto":
        if torch.backends.mps.is_available(): return "mps"
        if torch.cuda.is_available(): return "cuda"
        return "cpu"
    if requested=="mps" and torch.backends.mps.is_available(): return "mps"
    if requested=="cuda" and torch.cuda.is_available(): return "cuda"
    raise RuntimeError(f"{requested} is not available. Select Auto or CPU.")

def load_pipeline(device="auto"):
    global _PIPE,_DEVICE
    try:
        import torch
        from diffusers import StableDiffusionInpaintPipeline
    except ImportError as exc:
        raise RuntimeError("Install the AI dependencies with python -m pip install -r requirements-ai.txt") from exc
    actual=choose_device(device)
    if _PIPE is not None and _DEVICE==actual:
        return _PIPE,actual
    if _PIPE is not None:
        _PIPE=None
        import gc
        gc.collect()
        if torch.backends.mps.is_available(): torch.mps.empty_cache()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    kwargs={"torch_dtype":torch.float32 if actual=="cpu" else torch.float16,"use_safetensors":True}
    kwargs["variant"]="fp16"
    pipe=StableDiffusionInpaintPipeline.from_pretrained(MODEL_ID,**kwargs)
    pipe=pipe.to(actual)
    if actual=="mps":
        pipe.enable_attention_slicing()
    pipe.enable_vae_slicing()
    pipe.set_progress_bar_config(disable=True)
    _PIPE,_DEVICE=pipe,actual
    return pipe,actual

def generate(original, mask, prompt, *, seed=42, steps=24, strength=.94, resolution=512, device="auto", progress=None):
    """Returns an edited original-sized RGB photo. No pixels outside hard mask change."""
    if resolution not in (384,512):
        raise ValueError("Resolution must be 384 or 512.")
    if not 10<=steps<=45 or not .5<=strength<=1:
        raise ValueError("Invalid generation settings.")
    if not mask.getbbox():
        raise ValueError("The selected edit mask is empty.")
    if device == "cloudflare":
        from .cloud_generator import generate_cloud
        return generate_cloud(
            original, mask, prompt,
            seed=seed,
            resolution=resolution,
            progress=progress
        )
    import torch
    crop_box=context_box(mask)
    crop=original.crop(crop_box)
    crop_mask=mask.crop(crop_box)
    work,workmask,box=letterbox(crop,crop_mask,resolution)
    with _LOCK:
        if progress: progress(0,"Loading pretrained model (first launch downloads weights)...")
        pipe,actual=load_pipeline(device)
        rng=torch.Generator(device="cpu").manual_seed(int(seed))
        if progress: progress(.04,f"Generating locally on {actual.upper()}...")
        total=max(1,min(int(steps*strength),steps))
        def on_step(pipeline, step, timestep, callback_kwargs):
            if progress:
                progress(min(.97,.05+.92*(step+1)/total),f"Diffusion step {step+1} of {total}")
            return callback_kwargs
        with torch.inference_mode():
            response=pipe(prompt=prompt,negative_prompt=NEGATIVE,image=work,mask_image=workmask,
                width=resolution,height=resolution, num_inference_steps=steps,
                strength=strength,guidance_scale=7.5,generator=rng,
                callback_on_step_end=on_step)
        if response.nsfw_content_detected and any(response.nsfw_content_detected):
            raise RuntimeError("The safety checker rejected the generated image. Try a different clear portrait or style.")
        result=response.images
        if not result or not isinstance(result[0],Image.Image):
            raise RuntimeError("The model did not return an image.")
        out=result[0].crop(box)
        if progress: progress(.99,"Restoring the unchanged original pixels...")
        patch=preserve_unmasked(crop,out,crop_mask,feather=max(2,round(min(crop.size)/220)))
        merged=original.convert("RGB").copy()
        merged.paste(patch,crop_box[:2])
        if progress: progress(1.0,"Complete")
        return merged,actual

def preload():
    with _LOCK:
        _,device=load_pipeline()
        print(f"Pretrained inpainting model ready on {device.upper()}.")


def generate_look(original, masks, hair, beard, color, *, progress=None, **settings):
    """Render hair and beard separately so the two prompts don't compete spatially."""
    from .catalog import prompt_for
    tasks=[]
    if hair: tasks.append(("Hairstyle",masks["hair"],prompt_for(hair=hair,color=color)))
    if beard: tasks.append(("Beard",masks["beard"],prompt_for(beard=beard)))
    if not tasks: raise ValueError("Select a hairstyle or beard style.")
    edited=original
    actual=None
    for i,(name,mask,prompt) in enumerate(tasks):
        def update(value,message):
            if progress:
                progress((i+value)/len(tasks),f"{name}: {message}")
        edited,actual=generate(edited,mask,prompt,progress=update,**settings)
    return edited,actual
