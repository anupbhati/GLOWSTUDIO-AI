# GlowStudio AI
### Face-shape analysis, personalized grooming recommendations and local generative virtual try-on

GlowStudio is a fresh computer-vision and generative AI project built in Python for a student demonstration. It accepts an uploaded portrait or a webcam snapshot, estimates facial proportions, suggests hairstyles and beard styles, and **generates an actual edited photo using a pretrained Stable Diffusion inpainting model**. It does not use stock images, a fake overlay in place of generation, or a paid image-generation API.

## 1. Run on an Apple Silicon Mac

Use an ARM64 (native Apple Silicon) Python 3.11 environment. Since you already have Conda, open Terminal and run the commands below. Extract the ZIP first; replace the path if you extracted it somewhere other than Downloads.

```bash
cd ~/Downloads/GlowStudio
conda create -n glowstudio python=3.11 -y
conda activate glowstudio
python -c "import platform; print(platform.machine())"
python -m pip install --upgrade pip
python -m pip install -r requirements-ai.txt
python download_models.py
python -m streamlit run app.py
```

The architecture check should print `arm64`; if it prints `x86_64`, use a native ARM64 Conda installation rather than Rosetta. The Streamlit server opens at **http://localhost:8501**. Press Ctrl+C in Terminal to stop the app.

On subsequent launches:

```bash
cd ~/Downloads/GlowStudio
conda activate glowstudio
python -m streamlit run app.py
```

### Lighter setup (face analysis and edit-mask preview only)

```bash
python -m pip install -r requirements.txt
python download_models.py
python -m streamlit run app.py
```

For actual generated images, install `requirements-ai.txt` as well. You can pre-download the AI model while online with:

```bash
python download_models.py --ai
```

Alternatively, clicking **Generate my look** automatically downloads it on first use. Public model weights are cached by Hugging Face (normally in `~/.cache/huggingface`); the small MediaPipe weights go in `models/`. The package intentionally excludes third-party weights and virtual environments.

### Hardware

- Mac with Apple Silicon, native arm64 Python; MPS is selected automatically when available.
- 16 GB unified memory is a practical starting point, not a guarantee. More is helpful. Keep at least 12–15 GB of free disk space for dependencies and model cache.
- Actual diffusion generation may take minutes per style, depending on memory, device, image resolution and settings. CPU works but is substantially slower.
- If using a Windows/Linux NVIDIA machine, select Auto or CUDA with a compatible PyTorch installation.

## 2. Using the app

1. In **Portrait**, upload a bright frontal head-and-shoulders image or take a photo with your webcam. Keep your complete hairline and chin visible, with background space above the head.
2. Select **Analyze portrait**. Inspect the face contour, proportional measurements and estimated shape. You may override the estimate manually.
3. Open **Style studio**. Select a hairstyle, beard or both. Face-shape suggestions appear first; every style is selectable. Hair color is optional.
4. Inspect the mint-colored **edit preview**. It identifies the pixels the model may modify, not the final appearance. Adjust hair editing area under Generation settings if needed. If the mask is incomplete, use a better photograph.
5. Check the permission box and click **Generate my look**. The real diffusion model runs locally and produces a before/after comparison. A hair-and-beard request performs two separate inpainting passes to avoid competing prompts.
6. Download your generated photo or use **Lookbook** to compare all session results. The gallery holds up to 12 looks in memory. Closing or restarting the app may erase them.
7. Use **Grooming routine** to maintain a simple daily checklist and write downloadable barber notes. It does not diagnose skin conditions.

## 3. What makes this an AI project?

| Module | Technique |
|---|---|
| Face localization | Pretrained MediaPipe Face Landmarker (478 landmarks) |
| Face-shape estimation | Explainable rules based on length, cheek, forehead and jaw ratios |
| Personalized recommendations | Editable face-shape-to-style knowledge base |
| Hair localization | Pretrained MediaPipe Selfie Multiclass semantic segmentation + geometry |
| Beard localization | Lower-face geometry derived from landmarks |
| Generation | Pretrained Stable Diffusion 1.5 Inpainting (Diffusers / PyTorch) |
| Identity-aware preservation | Guarded facial landmarks and compositing with original unmasked pixels |
| Interface | Streamlit; photo upload, camera snapshot, results, history and PNG exports |

### Architecture

```text
                            Single portrait / webcam
                                       |
                    Pretrained facial landmark detector
                                       |
                       Proportions + face shape estimate
                                       |
                         Personalized style catalog
                                       |
                      Selected hairstyle / beard / color
                                       |
         Hair segmentation + localized beard mask + facial protection
                                       |
                  Crop edit region, preserving surrounding context
                                       |
                     Stable Diffusion masked inpainting
                                       |
                   Restore exact original unmasked pixels
                                       |
                   Before / after image + local lookbook
```

**No training phase is required.** This is an application integration project using pretrained machine learning models and explainable rules. The recommendation table and shape classifier are authored heuristics, not a trained or clinically validated classifier.

### Identity-aware editing

Mask values are binary: white is editable and black is protected. The face contour is protected during hairstyle editing; the eyes, nose and lips are protected in both editing modes. Beard edits necessarily modify parts of the lower face. The final implementation blends only inside the editable mask and restores the exact source RGB pixels everywhere else (after the app's normal photo orientation/resizing). It does not perform face recognition, create face embeddings or use an identity-specific model.

**There is no guarantee of perfect facial identity or haircut accuracy:** generated hair, sideburns, cheek texture, jaw silhouette and surrounding background can look imperfect. Bangs, long hair, unusual poses, hats and severely cropped pictures can be challenging because the face-protection mask is conservative. Preview the mask; treat generated images as style inspiration, not a promised barber result.

### Source files

```text
GlowStudio/
├── app.py                         Streamlit application
├── demo.py                        Command-line generation demo
├── download_models.py             Pretrained weight downloader
├── requirements.txt               Face analysis dependencies
├── requirements-ai.txt            Full generation dependencies
├── RUN_GLOWSTUDIO.ipynb             Optional Jupyter launcher
├── .streamlit/config.toml          UI theme and local-server settings
├── glowstudio/
│   ├── analysis.py                Landmark-based proportions and shape rules
│   ├── assets.py                  Model downloads with SHA-256 checking
│   ├── catalog.py                 Style catalog, recommendations, prompt builder
│   ├── masks.py                   Segmentation and protected edit masks
│   ├── images.py                  Crop, letterbox, compositing and downloads
│   └── generator.py               Local diffusion inference and device handling
├── models/                        Cached MediaPipe weights (downloaded on use)
└── tests/test_core.py              Offline regression tests
```

## 4. Optional command-line demo

After installing the AI dependencies, use your own portrait (replace the example path).

```bash
python demo.py --photo ~/Pictures/portrait.jpg --hair "Modern quiff" --beard "Short boxed" --output my-look.png
```

To generate only the edit mask (no diffusion weights required):

```bash
python demo.py --photo ~/Pictures/portrait.jpg --hair "Modern quiff" --mask-only --output my-mask.png
```

For a lower-memory generation, add `--resolution 384 --steps 20`. Each result uses a repeatable seed; identical seed behavior can still vary across hardware and versions.

## 5. Testing and limitations

Run regression tests from the project directory:

```bash
python -m unittest discover -s tests -v
```

Validated during development:
- All 9 offline core tests pass: face-shape rules, recommendations, image decoding, edit masks, crop padding, protected pixels, and two-pass generation orchestration (mock renderer).
- Python source compiles.
- The base dependencies installed successfully in a Linux Python 3.12 test environment; all four Streamlit pages loaded.
- Both MediaPipe models were downloaded and checked against their SHA-256 hashes. A real sample portrait was processed through Face Landmarker and Selfie Multiclass segmentation; the generated hair/beard masks and style studio were checked.

Not validated here:
- Full multi-gigabyte diffusion inference, resulting image realism, or exact memory/speed on your MacBook M5. Those need a live test after installing and downloading the AI model.
- Native MPS runtime behavior. The code uses PyTorch's MPS backend when available; choose CPU or lower resolution if GPU memory is insufficient.
- Face shape accuracy across diverse face shapes; the classification is simply a rule-based estimate.

### Troubleshooting

- **No module named ...:** Activate your `glowstudio` Conda environment, then reinstall requirements using `python -m pip`.
- **No face / multiple faces:** Use one upright frontal face, clear lighting, no filters, and a closer crop.
- **Model download error:** Check your internet connection; run `python download_models.py` again. The exact model URLs are in the next section. For Hugging Face weights, ensure enough disk space and that the model repository is accessible.
- **MPS error or memory pressure:** Close other apps, set resolution to 384, try a single edit rather than Both, or choose CPU. For persistent installation issues check the architecture (arm64).
- **Camera blocked:** Allow camera permissions for localhost in your browser and macOS Privacy & Security, or choose Upload.
- **Hair/beard appears inaccurate:** Increase or reduce the mask size, use a better portrait, adjust change intensity and try a different seed.
- **Address in use:** Start with `python -m streamlit run app.py --server.port 8502`.

## 6. Project references and model credits

- MediaPipe Face Landmarker: https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker
- MediaPipe Image Segmenter: https://developers.google.com/edge/mediapipe/solutions/vision/image_segmenter
- Face model: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
- Selfie Multiclass model: https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite
- Selfie Multiclass model card: https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Multiclass
- Stable Diffusion inpainting (mirror of the deprecated RunwayML repo; CreativeML OpenRAIL-M license): https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting
- Diffusers inpainting API: https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/inpaint
- Apple Silicon MPS support: https://huggingface.co/docs/diffusers/optimization/mps

The third-party models are downloaded from their publishers or public model hosts; consult their model cards and licenses before redistribution. Use portraits you have permission to edit. No external inference API receives your portrait; the app runs locally on the computer hosting Streamlit, and downloads model weights as needed.
