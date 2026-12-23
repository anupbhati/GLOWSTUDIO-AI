"""Offline regression tests: model weights and real portraits are not required."""
import unittest
import numpy as np
from PIL import Image, ImageDraw
from glowstudio.analysis import analyze_points, classify_ratios, OVAL, LIPS, LEFT_EYE, RIGHT_EYE, PortraitError
from glowstudio.catalog import SHAPES, HAIR, BEARD, prompt_for, recommended
from glowstudio.images import letterbox, preserve_unmasked, read_photo, png_bytes, compare_images, context_box
from glowstudio.masks import masks_for, get_edit_mask

def simulated_front_face():
    p=np.full((478,2),[128.,128.])
    # Distances correspond to geometry, not a real person's biometric information.
    for j,i in enumerate(OVAL):
        angle=-np.pi/2+2*np.pi*j/len(OVAL)
        p[i]=(128+53*np.cos(angle),128+70*np.sin(angle))
    p[10]=[128,58]; p[152]=[128,198]
    p[234]=[75,128]; p[454]=[181,128]
    p[54]=[83,81]; p[284]=[173,81]
    p[172]=[88,165]; p[397]=[168,165]
    for ids,cx,cy,rx,ry in [(LEFT_EYE,104,113,11,5),(RIGHT_EYE,152,113,11,5),(LIPS,128,153,15,6)]:
        for j,i in enumerate(ids):
            a=2*np.pi*j/len(ids); p[i]=[cx-rx*np.cos(a),cy-ry*np.sin(a)]
    p[33]=[93,113]; p[263]=[163,113]
    p[61]=[113,153]; p[291]=[143,153]; p[0]=[128,147]; p[17]=[128,159]
    p[168]=[128,108]; p[1]=[128,136]; p[2]=[128,140]
    p[98]=[120,138]; p[327]=[136,138]; p[129]=[119,130]; p[358]=[137,130]
    return analyze_points(p,(256,256))

class CoreTests(unittest.TestCase):
    def test_shapes(self):
        examples=[((1.65,.9,.8),"Oblong"),((1.30,.9,.65),"Heart"),((1.35,.75,.7),"Diamond"),
                  ((1.12,.88,.79),"Round"),((1.18,.9,.87),"Square"),((1.42,.86,.82),"Oval")]
        for args,expected in examples: self.assertEqual(classify_ratios(*args),expected)

    def test_all_recommendations_valid(self):
        for shape in SHAPES:
            self.assertEqual(set(recommended(shape,"Hair")),set(HAIR))
            self.assertEqual(set(recommended(shape,"Beard")),set(BEARD))
        self.assertIn("quiff",prompt_for("Modern quiff","Goatee","Black"))
        self.assertIn("goatee",prompt_for("Modern quiff","Goatee","Black"))

    def test_geometry(self):
        face=simulated_front_face()
        self.assertIn(face.shape,SHAPES)
        self.assertAlmostEqual(face.ratios["Length / cheek"],140/106)
        with self.assertRaises(PortraitError): analyze_points(np.zeros((5,2)),(256,256))

    def test_photo_read(self):
        im=Image.new("RGB",(200,140),"red")
        self.assertEqual(read_photo(png_bytes(im)).size,im.size)
        with self.assertRaises(ValueError): read_photo(png_bytes(Image.new("RGB",(50,50))))

    def test_letterbox(self):
        im=Image.new("RGB",(200,400),"red")
        m=Image.new("L",im.size,255)
        work,wm,box=letterbox(im,m,512)
        self.assertEqual(work.size,(512,512));self.assertEqual(wm.size,(512,512))
        self.assertEqual(box,(128,0,384,512))
        self.assertEqual(wm.getpixel((0,0)),0)
        self.assertEqual(wm.getpixel((256,256)),255)

    def test_context_crop(self):
        mask=Image.new("L",(400,600))
        ImageDraw.Draw(mask).rectangle((100,50,180,140),fill=255)
        l,t,r,b=context_box(mask)
        self.assertTrue(l<=100 and t<=50 and r>=181 and b>=141)
        self.assertLess((r-l)*(b-t),400*600)

    def test_pixel_identity(self):
        rng=np.random.default_rng(234)
        im=Image.fromarray(rng.integers(0,256,(150,180,3),dtype=np.uint8))
        fake=Image.new("RGB",im.size,"magenta")
        mask=Image.new("L",im.size,0);ImageDraw.Draw(mask).rectangle((40,30,130,100),fill=255)
        merged=preserve_unmasked(im,fake,mask,feather=4)
        a,b,c=np.asarray(im),np.asarray(merged),np.asarray(mask)
        self.assertTrue(np.array_equal(a[c==0],b[c==0]))
        self.assertGreater(np.count_nonzero(np.any(a!=b,axis=-1)),0)
        self.assertEqual(compare_images(im,merged).size,(360,150))

    def test_masks_identity(self):
        photo=Image.new("RGB",(256,256),"#a6a7a8")
        face=simulated_front_face()
        hair=Image.new("L",photo.size)
        ImageDraw.Draw(hair).ellipse((60,24,196,100),fill=255)
        out=masks_for(photo,face,hair)
        h=np.asarray(out["hair"]);b=np.asarray(out["beard"])
        protected=np.asarray(out["feature_protection"]);face_guard=np.asarray(out["hair_protection"])
        self.assertTrue(h.any());self.assertTrue(b.any())
        self.assertFalse(np.any(h[face_guard>0]))
        self.assertFalse(np.any(b[protected>0]))
        self.assertFalse(np.any(h[protected>0]))
        self.assertEqual(out["beard"].getpixel((128,153)),0)
        merged=np.asarray(get_edit_mask(out,hair=True,beard=True))
        self.assertTrue(np.array_equal(merged,np.maximum(h,b)))
        with self.assertRaises(ValueError): get_edit_mask(out)
        fallback=masks_for(photo,face,None)
        self.assertIsNotNone(fallback["hair"].getbbox())

    def test_generation_orchestration(self):
        from unittest.mock import patch
        from glowstudio.generator import generate_look
        im=Image.new("RGB",(128,128),"black")
        masks={"hair":Image.new("L",im.size,255),"beard":Image.new("L",im.size,255)}
        progress=[]
        def fake(photo, mask, prompt, progress=None, **kwargs):
            progress(1.0,"Done")
            return Image.new("RGB",photo.size,"cyan"),"cpu"
        with patch("glowstudio.generator.generate",side_effect=fake) as mock:
            result,device=generate_look(im,masks,"Modern quiff","Goatee","Keep natural color",
                progress=lambda n,msg:progress.append(n),seed=123)
        self.assertEqual(mock.call_count,2)
        self.assertEqual(progress,[.5,1.])
        self.assertEqual(result.size,im.size)
        self.assertEqual(device,"cpu")

if __name__=="__main__":
    unittest.main()
