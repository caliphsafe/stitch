import base64,io,unittest
from PIL import Image, ImageDraw
from pyembroidery import EmbPattern, STITCH, JUMP, END
from engine import digitize, analyze, palette, merge_thread_colors, FORMATS
import numpy as np
from pyembroidery import COLOR_CHANGE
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
class TestPalette(unittest.TestCase):
    @staticmethod
    def encode(im):
        buf=io.BytesIO();im.save(buf,format='PNG')
        return base64.b64encode(buf.getvalue()).decode()
    def test_antialiased_black_white(self):
        im=Image.new('RGB',(640,480),'white')
        d=ImageDraw.Draw(im);d.ellipse((40,40,600,440),fill='black')
        d.polygon(((140,240),(320,70),(500,240),(320,390)),fill='white')
        im=im.resize((197,149),Image.Resampling.LANCZOS)
        data=dict(image=self.encode(im),background='keep')
        result=analyze(data)
        self.assertEqual({p['color'] for p in result['palette']},{'#000000','#ffffff'})
        out=digitize(dict(data,width=60))
        self.assertEqual(out['stats']['colors'],2)
        self.assertEqual(sum(c[2]==COLOR_CHANGE for c in out['commands']),1)
    def test_real_gray_is_preserved(self):
        im=Image.new('RGB',(300,140),'black')
        d=ImageDraw.Draw(im);d.rectangle((100,0,199,139),fill='#808080');d.rectangle((200,0,299,139),fill='white')
        result=analyze(dict(image=self.encode(im),background='keep'))
        self.assertEqual({p['color'] for p in result['palette']},{'#000000','#808080','#ffffff'})
    def test_thin_black_strokes(self):
        im=Image.new('RGB',(200,100),'white')
        d=ImageDraw.Draw(im);d.line((5,50,195,50),fill='black',width=1)
        result=analyze(dict(image=self.encode(im),background='keep'))
        self.assertEqual({p['color'] for p in result['palette']},{'#000000','#ffffff'})
    def test_merge_and_recolor_automatic(self):
        data=dict(image=sample(),width=60,background='keep',colors=2)
        source=analyze(data)['palette']
        self.assertEqual(len(source),2)
        overrides={p['id']:'#ff0000' for p in source}
        out=digitize(dict(data,threadColors=overrides))
        self.assertEqual(out['palette'],source)
        self.assertEqual(out['threads'],['#ff0000'])
        self.assertEqual(out['stats']['colors'],1)
        self.assertEqual(sum(c[2]==COLOR_CHANGE for c in out['commands']),0)
        p=EmbPattern.read_dst(io.BytesIO(base64.b64decode(out['file'])))
        self.assertFalse(any(s[2]==COLOR_CHANGE for s in p.stitches))
    def test_merge_preserves_union_and_transparency(self):
        labels=np.array([[0,1,255],[2,1,0]],dtype=np.uint8)
        colors={0:'#000000',1:'#808080',2:'#ffffff'}
        merged,final=merge_thread_colors(labels,colors,{'1':'#000000'})
        self.assertEqual(final,{0:'#000000',1:'#ffffff'})
        np.testing.assert_array_equal(merged,[[0,0,255],[1,0,0]])
    def test_color_limit_does_not_invent_shades(self):
        im=Image.new('RGB',(100,100),'black')
        ImageDraw.Draw(im).rectangle((50,0,99,99),fill='white')
        result=analyze(dict(image=self.encode(im),background='keep',colors=4))
        self.assertEqual(len(result['palette']),2)
class TestPlannerV2(unittest.TestCase):
    def test_rectangle_routing(self):
        im=Image.new('RGB',(200,120),'black')
        out=digitize(dict(image=TestPalette.encode(im),width=60,background='keep'))
        self.assertEqual(out['engine'],'2.0')
        self.assertEqual(len(out['objects']),1)
        self.assertLessEqual(out['stats']['trims'],5)
        self.assertGreater(out['stats']['stitches'],500)
    def test_object_overrides(self):
        data=dict(image=sample(),width=60,background='keep',colors=2)
        a=digitize(data)
        oid=a['objects'][0]['id']
        b=digitize(dict(data,mode='custom',objects={oid:{'kind':'fill','density':.65,'angle':90,'underlay':'none'}}))
        obj=next(o for o in b['objects'] if o['id']==oid)
        self.assertEqual(obj['kind'],'fill')
        self.assertEqual(obj['density'],.65)
        self.assertEqual(obj['angle'],90)
        self.assertEqual(obj['underlay'],'none')
    def test_route_respects_hole(self):
        from planner import Router,clear_line
        mask=np.ones((80,80),dtype=bool);mask[20:60,30:50]=False
        r=Router(mask,8,0)
        a=np.array([25.,40.]);b=np.array([55.,40.])
        route=r.connect(a,b)
        self.assertIsNotNone(route)
        self.assertTrue(all(clear_line(r.allowed,p,q) for p,q in zip([a]+route[:-1],route)))
    def test_satin_straight(self):
        from planner import object_paths
        mask=np.zeros((120,70),bool);mask[10:110,25:45]=True
        kind,style,paths,fallback,_=object_paths(mask,8,'auto',.42,.18,2.8,30,True,1.8)
        self.assertEqual(kind,'satin')
        self.assertFalse(fallback)
        self.assertTrue(any(p[0]=='cover' for p in paths))
    def test_curved_satin(self):
        from planner import object_paths
        y,x=np.indices((160,160))
        radius=np.hypot(x-80,y-80)
        theta=np.arctan2(y-80,x-80)
        mask=(radius>=45)&(radius<=65)&(np.abs(theta)>.65)
        kind,style,paths,fallback,_=object_paths(mask,8,'satin',.42,.18,2.8,30,True,1.8)
        self.assertEqual(kind,'satin')
        self.assertFalse(fallback)
        cover=next(p[1] for p in paths if p[0]=='cover')
        delta=np.diff(cover,axis=0)
        angles=np.arctan2(delta[:,1],delta[:,0])
        self.assertGreater(np.std(np.cos(2*angles)),.4)
    def test_badge_benchmark(self):
        im=Image.new('RGBA',(400,320));d=ImageDraw.Draw(im)
        d.polygon([(200,8),(382,104),(382,216),(200,312),(18,216),(18,104)],fill='#165b42')
        d.polygon([(200,52),(332,126),(332,194),(200,268),(68,194),(68,126)],fill='#f5ddae')
        d.polygon([(102,180),(160,115),(194,151),(224,106),(300,180)],fill='#165b42')
        d.rounded_rectangle((125,196,275,205),radius=4,fill='#165b42')
        data=dict(image=TestPalette.encode(im),width=88.9,background='auto',colors=2)
        source=analyze(data)['palette']
        out=digitize(dict(data,threadColors={p['id']:'#165b42' for p in source}))
        print('BADGE BENCHMARK',out['stats'])
        self.assertEqual(out['stats']['colors'],1)
        self.assertLess(out['stats']['trims'],35)
    def test_boundary_hole(self):
        from planner import boundary_loops
        mask=np.ones((40,40),bool);mask[10:30,10:30]=False
        self.assertEqual(len(boundary_loops(mask)),2)
if __name__=='__main__':unittest.main()
