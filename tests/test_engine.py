import base64,io,unittest
from PIL import Image, ImageDraw
from pyembroidery import EmbPattern, STITCH, JUMP, END
from engine import digitize, FORMATS
def sample():
    im=Image.new('RGBA',(240,180))
    d=ImageDraw.Draw(im);d.rectangle((10,10,230,170),fill='#124c36')
    d.rectangle((70,55,170,125),fill=(0,0,0,0))
    d.rectangle((90,68,150,112),fill='#e2b052')
    b=io.BytesIO();im.save(b,format='PNG')
    return base64.b64encode(b.getvalue()).decode()
class TestEngine(unittest.TestCase):
    def test_formats(self):
        for fmt in FORMATS:
            with self.subTest(fmt=fmt):
                out=digitize(dict(image=sample(),width=75,format=fmt,colors=2))
                self.assertGreater(out['stats']['stitches'],100)
                self.assertEqual(len(out['threads']),2)
                self.assertEqual(out['commands'][-1][2],END)
                reader=getattr(EmbPattern,'read_'+fmt)
                p=reader(io.BytesIO(base64.b64decode(out['file'])))
                self.assertIsNotNone(p)
                self.assertGreater(len(p.stitches),100)
                for a,b in zip(out['commands'],out['commands'][1:]):
                    if b[2]==STITCH:
                        self.assertLessEqual(((a[0]-b[0])**2+(a[1]-b[1])**2)**.5,72)
    def test_hoop(self):
        with self.assertRaisesRegex(ValueError,'hoop'):
            digitize(dict(image=sample(),width=120,hoop=[100,100]))
    def test_custom(self):
        a=digitize(dict(image=sample(),width=75,colors=2,mode='custom',density=.3,underlay=False))
        b=digitize(dict(image=sample(),width=75,colors=2,mode='custom',density=.7,underlay=False))
        self.assertGreater(a['stats']['stitches'],b['stats']['stitches'])
if __name__=='__main__':unittest.main()
