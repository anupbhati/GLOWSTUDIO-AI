"""Run once while online; diffusion can also be downloaded when first generating."""
import argparse
from glowstudio.assets import main
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--ai",action="store_true",help="also cache the diffusion model (several GB)")
    args=parser.parse_args()
    main()
    if args.ai:
        from glowstudio.generator import preload
        preload()
