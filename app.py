"""GlowStudio — run with python -m streamlit run app.py."""
import hashlib
import json
import random
from datetime import datetime
import streamlit as st
from glowstudio import __version__
from glowstudio.analysis import detect_face, annotated_photo, PortraitError, GUIDES
from glowstudio.catalog import HAIR, BEARD, SHAPES, recommended
from glowstudio.images import read_photo, png_bytes, overlay_mask, compare_images
from glowstudio.masks import segment_hair, masks_for, get_edit_mask

st.set_page_config(page_title="GlowStudio AI",page_icon="✦",layout="wide",initial_sidebar_state="expanded")
st.markdown("""
<style>
.block-container {max-width:1180px; padding-top:2rem; padding-bottom:4rem;}
h1,h2,h3 {letter-spacing:-.025em;}
[data-testid="stSidebar"] {border-right:1px solid #364240;}
[data-testid="stSidebarContent"] {padding:1.4rem .8rem;}
[data-testid="stMetric"] {background:#20292A; border:1px solid #354341; padding:14px; border-radius:12px;}
[data-testid="stMetricValue"] {font-size:1.5rem;}
[data-testid="stImage"] img {border-radius:13px;}
[data-testid="stFileUploaderDropzone"] {border:1px dashed #58756d; border-radius:14px;}
[data-testid="stMarkdownContainer"] p {line-height:1.57}
.hero {padding:22px 25px 20px; border:1px solid #405b54; border-radius:18px;
background:linear-gradient(120deg,#203b35 0%,#182726 70%); margin:0 0 20px;}
.hero h1 {font-size:clamp(30px,4vw,45px); margin:0; color:#F1F4F2;}
.hero p {color:#c1d9cf; margin:7px 0 0; font-size:1.04rem;}
.small-label {color:#83e7c9; font-size:.83rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase;}
</style>
""",unsafe_allow_html=True)

DEFAULTS={"photo":None,"photo_id":None,"face":None,"hair_seg":None,
          "segment_attempted":False,"seg_warning":None,"gallery":[],"nav":"Portrait"}
for k,v in DEFAULTS.items():
    if k not in st.session_state: st.session_state[k]=v
S=st.session_state

def change_page(name):
    S.nav=name

def hero(title,subtitle):
    st.markdown(f'<div class="hero"><div class="small-label">GLOWSTUDIO AI</div><h1>{title}</h1><p>{subtitle}</p></div>',unsafe_allow_html=True)

def intake_photo(data):
    photo_id=hashlib.sha256(data).hexdigest()
    if S.photo_id==photo_id: return
    S.photo=read_photo(data); S.photo_id=photo_id
    S.face=None; S.hair_seg=None; S.segment_attempted=False; S.seg_warning=None

def randomize_seed(key):
    S[key]=random.randint(0,2**31-1)

def reset_portrait():
    S.photo=None; S.photo_id=None; S.face=None; S.hair_seg=None
    S.segment_attempted=False; S.seg_warning=None
    S.source_version=S.get("source_version",0)+1

def shape_picker():
    predicted=S.face.shape
    return st.selectbox("Face shape used for styling",list(SHAPES),index=list(SHAPES).index(predicted),
        key=f"shape_{S.photo_id}",help="The automatic classification is an estimate. Override it if necessary.")

def ensure_analysis():
    if S.photo is None or S.face is None:
        st.info("Add and analyze a portrait first.")
        st.button("Go to Portrait",on_click=change_page,args=("Portrait",),type="primary")
        return False
    return True

with st.sidebar:
    st.title("✦ GlowStudio")
    st.caption("AI grooming & virtual try-on")
    st.radio("Workspace",["Portrait","Style studio","Lookbook","Grooming routine"],key="nav",label_visibility="collapsed")
    st.divider()
    st.markdown("**Current portrait**")
    if S.face:
        st.success(f"{S.face.shape} · analyzed")
    elif S.photo:
        st.caption("Ready to analyze")
    else:
        st.caption("No portrait selected")
    if S.photo:
        st.button("Remove current portrait",on_click=reset_portrait)
    st.divider()
    st.caption(f"v{__version__} · Local inference")
    st.caption("Your portrait stays on the machine running this app. Model downloads require internet.")

if S.nav=="Portrait":
    hero("Find your next look.","Start with a clear portrait. Discover styles based on your face shape.")
    left,right=st.columns([1,1.12],gap="large")
    with left:
        st.subheader("01 · Your portrait")
        version=S.get("source_version",0)
        source=st.radio("Photo source",["Upload photo","Take a photo"],horizontal=True,key=f"src_{version}")
        if source=="Upload photo":
            file=st.file_uploader("Choose JPG, PNG or WebP",type=["jpg","jpeg","png","webp"],key=f"upload_{version}")
        else:
            file=st.camera_input("Take a front-facing photo",key=f"camera_{version}")
        if file is not None:
            try:
                intake_photo(file.getvalue())
            except Exception as exc:
                st.error(f"Could not open this photo: {exc}")
        if S.photo:
            st.image(S.photo,caption="Current portrait",use_container_width=True)
            if st.button("Analyze portrait",type="primary",use_container_width=True):
                with st.spinner("Detecting facial landmarks..."):
                    try:
                        S.face=detect_face(S.photo)
                        S.hair_seg=None; S.segment_attempted=False; S.seg_warning=None
                    except PortraitError as exc:
                        S.face=None
                        st.error(str(exc))
                    except Exception as exc:
                        S.face=None
                        st.error(f"Face model could not run: {exc}")
                if S.face is not None: st.rerun()
        else:
            st.info("Choose a single-person photo with the full hairline and chin in frame.")
    with right:
        st.subheader("02 · Face analysis")
        if S.face is None:
            st.markdown("Use good lighting, look straight into the camera, and keep your head upright. Leave space around your hair for higher-volume hairstyles.")
            st.caption("The pretrained landmark model is downloaded automatically on the first analysis.")
            st.divider()
            st.markdown("**What we measure**")
            st.markdown("- Face length compared with cheek width\n- Forehead and jaw proportions\n- Approximate face shape")
        else:
            face=S.face
            st.markdown(f"### {face.shape} face")
            chosen=shape_picker()
            st.caption(SHAPES[chosen][2])
            for msg in face.warnings: st.warning(msg)
            cols=st.columns(3)
            for col,(label,value) in zip(cols,face.ratios.items()):
                col.metric(label,f"{value:.2f}")
            with st.expander("See landmark measurements"):
                st.image(annotated_photo(S.photo,face),use_container_width=True)
                st.caption("Green contour; teal = face length, gold = cheeks, purple = forehead, pink = jaw.")
                st.caption("Landmark ratios and hand-written shape rules are approximate, not a medical or biometric assessment.")
            st.markdown("**Recommended hairstyles**")
            for name in SHAPES[chosen][0]:
                st.markdown(f"- **{name}:** {HAIR[name].description}")
            st.markdown("**Recommended beard styles**")
            for name in SHAPES[chosen][1]:
                st.markdown(f"- **{name}:** {BEARD[name].description}")
            report={"estimated_face_shape":face.shape,"selected_face_shape":chosen,"ratios":face.ratios,
                    "recommended_hairstyles":SHAPES[chosen][0],"recommended_beards":SHAPES[chosen][1],
                    "notes":face.warnings,"method":"Face landmarks + heuristic proportions"}
            c1,c2=st.columns(2)
            c1.button("Open style studio",type="primary",use_container_width=True,on_click=change_page,args=("Style studio",))
            c2.download_button("Download analysis",json.dumps(report,indent=2),"glowstudio-analysis.json","application/json",use_container_width=True)

elif S.nav=="Style studio":
    hero("Try it before you cut it.","Generate a realistic preview by editing the selected hair and beard areas.")
    if ensure_analysis():
        face=S.face; photo=S.photo
        controls,preview=st.columns([.86,1.14],gap="large")
        with controls:
            st.subheader("Design your look")
            shape=shape_picker()
            mode=st.radio("What should change?",["Hairstyle","Beard","Both"],horizontal=True)
            use_hair=mode in ("Hairstyle","Both")
            use_beard=mode in ("Beard","Both")
            hair=beard=None; color="Keep natural color"
            if use_hair:
                hair=st.selectbox("Hairstyle",recommended(shape,"Hair"),format_func=lambda n:n+(" · suggested" if n in SHAPES[shape][0] else ""))
                st.caption(HAIR[hair].description)
                color=st.selectbox("Hair color",["Keep natural color","Black","Dark brown","Light brown","Auburn","Blonde","Silver"])
            if use_beard:
                beard=st.selectbox("Beard style",recommended(shape,"Beard"),format_func=lambda n:n+(" · suggested" if n in SHAPES[shape][1] else ""))
                st.caption(BEARD[beard].description)
            with st.expander("Generation settings"):
                expand=st.slider("Hair editing area",0.0,.45,.16,.03,disabled=not use_hair,help="Increase for bigger silhouettes; decrease to protect more background.")
                resolution=st.select_slider("Resolution",options=[384,512],value=512,help="384 uses less memory; 512 is the model's native resolution.")
                steps=st.slider("Diffusion steps",10,40,24,2)
                strength=st.slider("Change intensity",.55,1.0,.94,.01,help="Higher settings make larger changes.")
                device=st.selectbox("Compute device",["cloudflare","auto","mps","cpu","cuda"],format_func=lambda d:{"cloudflare":"Cloudflare AI (Cloud)","auto":"Auto (local)","mps":"Apple Silicon GPU","cpu":"CPU (slow)","cuda":"NVIDIA GPU"}[d])
                if f"seed_{S.photo_id}" not in S: S[f"seed_{S.photo_id}"]=42
                st.number_input("Reproducible seed",min_value=0,max_value=2**31-1,step=1,key=f"seed_{S.photo_id}")
                st.button("Randomize seed",on_click=randomize_seed,args=(f"seed_{S.photo_id}",))
                seed=S[f"seed_{S.photo_id}"]
            st.caption("The first generation downloads several GB of pretrained weights. On a MacBook, generation may take minutes.")
            consent=st.checkbox("I have permission to edit this portrait.",value=False,key=f"consent_{S.photo_id}")
        with preview:
            st.subheader("Edit preview")
            if use_hair and not S.segment_attempted:
                with st.spinner("Finding existing hair with the pretrained segmentation model..."):
                    try: S.hair_seg=segment_hair(photo)
                    except Exception as exc:
                        S.seg_warning=str(exc)
                    S.segment_attempted=True
            if use_hair and S.seg_warning:
                st.warning("Hair segmentation unavailable. The preview uses a geometric scalp mask; check it carefully before generating.")
                with st.expander("Segmentation details"): st.caption(S.seg_warning)
                if st.button("Retry hair segmentation"):
                    S.segment_attempted=False; S.seg_warning=None; st.rerun()
            masks=masks_for(photo,face,S.hair_seg,expand,volume=bool(hair and HAIR[hair].area=="volume"),
                            full_beard=bool(beard and BEARD[beard].area=="full"))
            mask=get_edit_mask(masks,hair=use_hair,beard=use_beard)
            a,b=st.columns(2)
            a.image(photo,caption="Original portrait",use_container_width=True)
            b.image(overlay_mask(photo,mask),caption="Mint area = editable pixels",use_container_width=True)
            st.caption("The eyes, nose and lips stay protected. For a hairstyle edit the entire face outline is protected. Inspect the mask: the generated result can only alter the highlighted region.")
            st.download_button("Download edit mask",png_bytes(mask),"glowstudio-mask.png","image/png")
            label=" + ".join(x for x in (hair,beard) if x)
            if st.button("Generate my look",type="primary",disabled=not consent,use_container_width=True):
                bar=st.progress(0,text="Preparing generation...")
                def update(value, message):
                    bar.progress(float(value),text=message)
                try:
                    from glowstudio.generator import generate_look
                    generated,actual=generate_look(photo,masks,hair,beard,color,seed=seed,steps=steps,
                                              strength=strength,resolution=resolution,device=device,progress=update)
                    S.gallery.insert(0,{"id":f"{datetime.now().strftime('%Y%m%d%H%M%S%f')}",
                        "photo_id":S.photo_id,"original":photo.copy(),"edited":generated,"mask":mask.copy(),
                        "label":label,"seed":seed,"device":actual,"shape":shape,
                        "time":datetime.now().strftime("%d %b %Y, %H:%M")})
                    S.gallery=S.gallery[:12]
                    st.success("Generated successfully. Original pixels outside the editable region were restored.")
                except Exception as exc:
                    bar.empty()
                    st.error(f"Generation could not complete: {exc}")
                    st.caption("Check that the AI dependencies are installed, model access is available, and you have enough RAM and disk space. Try 384 resolution or CPU if necessary.")
            matching=[item for item in S.gallery if item["photo_id"]==S.photo_id]
            if matching:
                latest=matching[0]
                st.divider()
                st.subheader("Your latest look")
                c1,c2=st.columns(2)
                c1.image(latest["original"],caption="Before",use_container_width=True)
                c2.image(latest["edited"],caption="After · "+latest["label"],use_container_width=True)
                st.download_button("Download generated photo",png_bytes(latest["edited"]),"glowstudio-look.png","image/png",type="primary")
                st.button("See all generated looks",on_click=change_page,args=("Lookbook",))

elif S.nav=="Lookbook":
    hero("Your lookbook.","Compare, download or remove generated portraits from this session.")
    if not S.gallery:
        st.info("No generated looks yet. Create one in the Style studio.")
        st.button("Open Style studio",type="primary",on_click=change_page,args=("Style studio",))
    else:
        st.caption(f"{len(S.gallery)} saved in this browser session (maximum 12). Download anything you want to keep before closing the app.")
        for item in S.gallery:
            with st.container(border=True):
                c1,c2,c3=st.columns([1,1,.95])
                c1.image(item["original"],caption="Before",use_container_width=True)
                c2.image(item["edited"],caption="After",use_container_width=True)
                with c3:
                    st.subheader(item["label"])
                    st.caption(f'{item["shape"]} · seed {item["seed"]} · {item["device"].upper()}')
                    st.caption(item["time"])
                    st.download_button("Download look",png_bytes(item["edited"]),f'glowstudio-{item["id"]}.png',"image/png",key=f'download_{item["id"]}')
                    st.download_button("Download comparison",png_bytes(compare_images(item["original"],item["edited"])),f'comparison-{item["id"]}.png',"image/png",key=f'comparison_{item["id"]}')
                    if st.button("Remove look",key=f'forget_{item["id"]}'):
                        S.gallery=[x for x in S.gallery if x["id"]!=item["id"]]; st.rerun()
        if st.button("Clear all session looks"):
            S.gallery=[]; st.rerun()

else:
    hero("Your grooming routine.","Create a simple personal checklist and keep a note for your next haircut.")
    c1,c2=st.columns(2,gap="large")
    with c1:
        st.subheader("Daily grooming")
        items=["Hair styled or brushed","Face gently cleansed","Beard combed or trimmed as desired","Grooming tools cleaned"]
        for i,item in enumerate(items): st.checkbox(item,key=f"routine_{i}")
        st.caption(f"{sum(bool(S.get(f'routine_{i}',False)) for i in range(len(items)))} of {len(items)} completed.")
    with c2:
        st.subheader("Barber notes")
        default=""
        if S.gallery: default=f'Preferred look: {S.gallery[0]["label"]}\nFace-shape estimate: {S.gallery[0]["shape"]}\n'
        note=st.text_area("Your style preferences",value=default,height=180,placeholder="Length, sides, beard trim...")
        st.download_button("Download notes",note,"glowstudio-barber-notes.txt","text/plain")
    st.caption("This section is a personal checklist, not a medical skin assessment.")
