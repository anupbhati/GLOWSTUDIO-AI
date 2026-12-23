"""Optional command-line demo using real pretrained models, no Streamlit required."""
import argparse
from pathlib import Path
from glowstudio.analysis import detect_face
from glowstudio.catalog import HAIR, BEARD
from glowstudio.images import read_photo, compare_images
from glowstudio.masks import masks_for, segment_hair, get_edit_mask

def main():
    p=argparse.ArgumentParser(description="Local identity-aware hairstyle and beard try-on.")
    p.add_argument("--photo",required=True,type=Path)
    p.add_argument("--hair",choices=HAIR)
    p.add_argument("--beard",choices=BEARD)
    p.add_argument("--output",type=Path,default=Path("generated-look.png"))
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=24)
    p.add_argument("--resolution",type=int,choices=[384,512],default=512)
    p.add_argument("--device",choices=["auto","cpu","mps","cuda"],default="auto")
    p.add_argument("--mask-only",action="store_true",help="Only save the mask (no diffusion model required).")
    args=p.parse_args()
    if not (args.hair or args.beard):
        p.error("Select --hair or --beard.")
    im=read_photo(args.photo.read_bytes())
    face=detect_face(im)
    print("Estimated shape:",face.shape,"Ratios:",face.ratios)
    seg=segment_hair(im) if args.hair else None
    masks=masks_for(im,face,seg,volume=bool(args.hair and HAIR[args.hair].area=="volume"),
                    full_beard=bool(args.beard and BEARD[args.beard].area=="full"))
    mask=get_edit_mask(masks,hair=bool(args.hair),beard=bool(args.beard))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.mask_only:
        mask.save(args.output);print("Mask saved:",args.output);return
    from glowstudio.generator import generate_look
    out,device=generate_look(im,masks,args.hair,args.beard,"Keep natural color",seed=args.seed,
        steps=args.steps,resolution=args.resolution,device=args.device,
        progress=lambda value,msg:print(f"{value:.0%}: {msg}",flush=True))
    out.save(args.output)
    comparison=args.output.with_name(args.output.stem+"-comparison.png")
    compare_images(im,out).save(comparison)
    print("Generated via",device,"Saved:",args.output,comparison)

if __name__=="__main__": main()
