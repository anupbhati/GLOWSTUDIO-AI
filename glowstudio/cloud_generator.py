import os
import base64
import requests
from io import BytesIO
from PIL import Image
from .images import letterbox, preserve_unmasked, png_bytes

MODEL = "@cf/black-forest-labs/flux-2-klein-4b"

def generate_cloud(original, mask, prompt, *,
                   seed=42, resolution=512, progress=None):

    account = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    token = os.getenv("CLOUDFLARE_API_TOKEN")

    if not account or not token:
        raise RuntimeError("Cloudflare credentials are missing.")

    if not mask.getbbox():
        raise ValueError("The selected edit mask is empty.")

    work, workmask, box = letterbox(original, mask, 384)

    url = (
        f"https://api.cloudflare.com/client/v4/accounts/"
        f"{account}/ai/run/{MODEL}"
    )

    if progress:
        progress(0.1, "Connecting to Cloudflare AI...")

    response = requests.post(
        url,
        headers={"Authorization": f"Bearer {token}"},
        data={
            "prompt": (
                "Edit the supplied portrait. "
                + prompt +
                ". Preserve the same person, face, pose, "
                "lighting and background. Change only "
                "the requested grooming style."
            ),
            "width": str(resolution),
            "height": str(resolution),
            "seed": str(seed),
        },
        files={
            "input_image_0": (
                "portrait.png",
                png_bytes(work),
                "image/png"
            )
        },
        timeout=180
    )

    if not response.ok:
        raise RuntimeError(
            f"Cloudflare API error {response.status_code}: "
            f"{response.text[:500]}"
        )

    if progress:
        progress(0.8, "Processing AI result...")

    if response.headers.get("Content-Type", "").startswith("image/"):
        raw = response.content
    else:
        payload = response.json()
        result = payload.get("result", {})
        encoded = result.get("image")
        if not encoded:
            raise RuntimeError("Cloudflare returned no image.")
        if encoded.startswith("data:"):
            encoded = encoded.split(",", 1)[1]
        raw = base64.b64decode(encoded)

    edited = Image.open(BytesIO(raw)).convert("RGB")
    edited = edited.resize(work.size, Image.Resampling.LANCZOS)
    edited = edited.crop(box)

    final = preserve_unmasked(original, edited, mask)

    if progress:
        progress(1.0, "Cloudflare generation complete")

    return final, "cloudflare"
