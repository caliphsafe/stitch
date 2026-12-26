"""Raster-to-stitch planning. Coordinates in mm until machine serialization."""
import io, math, base64
from collections import Counter
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi
from pyembroidery import EmbPattern, STITCH, JUMP, TRIM, COLOR_CHANGE, END

FORMATS = ('dst','pes','exp','jef','vp3','pec','xxx','u01')
PRESETS = {
    'woven': (.42, .18, 2.8, 1.8),
    'tee': (.44, .25, 2.6, 1.7),
    'polo': (.40, .28, 2.6, 1.6),
    'fleece': (.40, .30, 2.8, 1.5),
    'canvas': (.43, .15, 3.0, 2.0),
    'towel': (.38, .30, 2.5, 1.4),
    'cap': (.43, .25, 2.5, 1.7),
}
Image.MAX_IMAGE_PIXELS = 20_000_000

def number(value, lo, hi, name):
    try: v = float(value)
    except (ValueError, TypeError): raise ValueError('Invalid ' + name)
    if not math.isfinite(v) or not lo <= v <= hi:
        raise ValueError(f'{name} must be between {lo} and {hi}.')
    return v

def get_image(encoded, background, warnings):
    raw = base64.b64decode(encoded, validate=True)
    if len(raw) > 2_800_000: raise ValueError('Image exceeds the upload limit.')
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGBA')
    im.thumbnail((1100,1100), Image.Resampling.LANCZOS)
    a = np.array(im)
    fg = a[:,:,3] >= 128
    rgb = a[:,:,:3]
    if background != 'keep' and (background != 'auto' or fg.all()):
        border = np.concatenate((rgb[0],rgb[-1],rgb[:,0],rgb[:,-1]))
        keys = (border//16).astype(np.int32)
        _, counts = np.unique(keys, axis=0, return_counts=True)
        if background != 'auto' or counts.max()/len(border) >= .65:
            bg = np.median(border, axis=0)
            same = np.linalg.norm(rgb.astype(np.float32)-bg,axis=2) <= 35
            if background == 'matching':
                fg &= ~same
            else:
                seeds = np.zeros_like(fg)
                seeds[0] = same[0]; seeds[-1] = same[-1]
                seeds[:,0] = same[:,0]; seeds[:,-1] = same[:,-1]
                fg &= ~ndi.binary_propagation(seeds, mask=same)
    if not fg.any(): raise ValueError('No artwork remains. Try keeping the background.')
    yy,xx = np.where(fg)
    sl = np.s_[yy.min():yy.max()+1,xx.min():xx.max()+1]
    return rgb[sl],fg[sl]

def palette(rgb,fg,requested):
    pixels = rgb[fg]
    sample = pixels[::max(1,len(pixels)//50000)][:50000]
    sample_image = Image.fromarray(sample.reshape(1,-1,3).astype('uint8'),'RGB')
    choices = [requested] if requested else [1,2,3,4,5,6,8,10,12]
    prev = None
    for n in choices:
        q = sample_image.quantize(colors=n,method=Image.Quantize.MEDIANCUT,dither=Image.Dither.NONE)
        approx = np.array(q.convert('RGB')).reshape(-1,3)
        error = float(np.sqrt(np.mean((sample.astype(np.float32)-approx)**2)))
        if requested or error < 9 or (prev is not None and prev-error < 1.5 and n>=4): break
        prev = error
    # Only use actual palette entries, avoiding unused black entries in padded palettes.
    indices=np.unique(np.asarray(q))
    pal=np.asarray(q.getpalette(),dtype=np.int32).reshape(-1,3)[indices]
    labels=np.full(fg.shape,255,dtype=np.uint8)
    assigned=np.empty(len(pixels),dtype=np.uint8)
    for offset in range(0,len(pixels),32768):
        chunk=pixels[offset:offset+32768].astype(np.int32)
        nearest=np.argmin(((chunk[:,None,:]-pal[None,:,:])**2).sum(axis=2),axis=1)
        assigned[offset:offset+len(chunk)]=nearest
    labels[fg]=assigned
    colors={int(i): '#%02x%02x%02x'%tuple(pal[int(i)]) for i in np.unique(assigned)}
    return labels, colors, error

def geometry(mask, ppm):
    y,x=np.where(mask)
    coords=np.column_stack((x,y)).astype(float)
    center=coords.mean(axis=0)
    cov=np.cov(coords.T) if len(coords)>2 else np.eye(2)
    vals,vec=np.linalg.eigh(cov)
    major=vec[:,-1]; angle=math.degrees(math.atan2(major[1],major[0]))
    dist=ndi.distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]
    thickness=2*float(np.quantile(dist[mask],.85))/ppm
    elongation=math.sqrt(max(vals[-1],.01)/max(vals[0],.01))
    return center, angle, thickness, elongation

def rotated(mask,angle):
    # Output coordinates (u,v): u along needle travel, v across rows.
    h,w=mask.shape; c=math.cos(math.radians(angle)); s=math.sin(math.radians(angle))
    corners=np.array([[0,0],[w-1,0],[0,h-1],[w-1,h-1]],float)
    u=corners[:,0]*c+corners[:,1]*s
    v=-corners[:,0]*s+corners[:,1]*c
    u0=math.floor(u.min())-2; v0=math.floor(v.min())-2
    shape=(math.ceil(v.max())-v0+3,math.ceil(u.max())-u0+3)
    mat=np.array([[c,s],[-s,c]])
    offset=[s*u0+c*v0,c*u0-s*v0]
    out=ndi.affine_transform(mask.astype(np.uint8),mat,offset=offset,output_shape=shape,order=0)>0
    def to_xy(x,y):
        return np.array([c*(x+u0)-s*(y+v0),s*(x+u0)+c*(y+v0)])
    return out,to_xy

def row_tracks(mask,step):
    tracks=[]; active={}
    nonempty=np.flatnonzero(mask.any(axis=1))
    if not len(nonempty): return tracks
    start,end=int(nonempty[0]),int(nonempty[-1])
    rows=sorted(set(int(round(y)) for y in np.arange(start,end+.001,max(1.,step))))
    if end-rows[-1] > step*.6: rows.append(end)
    for y in rows:
        edges=np.flatnonzero(np.diff(np.r_[False,mask[y],False]))
        spans=[(int(a),int(b-1)) for a,b in zip(edges[::2],edges[1::2])]
        new={}; used=set()
        for a,b in spans:
            options=[(max(0,min(b,oldb)-max(a,olda)+1),-abs(a+b-olda-oldb),i) for i,(olda,oldb) in active.items() if i not in used and min(b,oldb)>=max(a,olda)]
            if options:
                i=max(options)[2]; used.add(i)
            else:
                i=len(tracks); tracks.append([])
            tracks[i].append((y,a,b)); new[i]=(a,b)
        active=new
    return tracks

def plan_paths(mask,ppm,angle,spacing,length,comp,kind):
    rot,xy=rotated(mask,angle)
    paths=[]; split=False
    for track in row_tracks(rot,spacing*ppm):
        if kind=='run':
            path=[xy((a+b)/2,y) for y,a,b in track]
            # Keep center path on shape; resample later.
            if len(path)==1:
                y,a,b=track[0]; path=[xy(a,y),xy(b,y)]
            paths.append(path); continue
        if kind=='satin' and max((b-a)/ppm+2*comp for _,a,b in track)>7:
            split=True
        for j,(y,a,b) in enumerate(track):
            width=(b-a)/ppm
            if width < .25: continue
            extend=min(comp*ppm,(b-a)*.20)
            a-=extend; b+=extend
            if j%2: a,b=b,a
            if kind=='satin' and abs(b-a)/ppm<=7:
                points=[a,b]
            else:
                # Offset penetration points on alternating rows without long stitches.
                stride=length*ppm; span=abs(b-a); sign=1 if b>a else -1
                offset=stride*(.5 if j%2 else 1.)
                points=[a]+[a+sign*t for t in np.arange(offset,span-.4*ppm,stride)]+[b]
            paths.append([xy(x,y) for x in points])
    return paths,split

class Builder:
    def __init__(self,ppm,w,h,trim_at):
        self.ppm=ppm; self.center=np.array([(w-1)/2,(h-1)/2])
        self.trim_at=trim_at; self.commands=[]; self.pos=None
        self.blocks=[]; self.current=None
    def cmd(self,point,command):
        p=np.rint((point-self.center)*10/self.ppm).astype(int)
        if command==STITCH and self.commands and self.commands[-1]==(int(p[0]),int(p[1]),STITCH): return
        self.commands.append((int(p[0]),int(p[1]),command))
        if len(self.commands)>130000: raise ValueError('Design is too complex. Reduce size or colors.')
        self.pos=np.asarray(point,float)
    def stitch_to(self,p,maxmm=3.5):
        if self.pos is None: self.cmd(p,JUMP)
        start=self.pos.copy()
        distance=np.linalg.norm(p-start)/self.ppm
        for t in np.linspace(0,1,max(1,math.ceil(distance/maxmm))+1)[1:]:
            self.cmd(start+(p-start)*t,STITCH)
    def safe(self,a,b,mask,allow=.15):
        d=np.linalg.norm(b-a)
        pts=np.linspace(a,b,max(2,math.ceil(d)+1))
        ij=np.rint(pts).astype(int)
        x,y=ij[:,0],ij[:,1]
        good=(x>=0)&(y>=0)&(x<mask.shape[1])&(y<mask.shape[0])
        vals=np.zeros(len(x),bool); vals[good]=mask[y[good],x[good]]
        # Permit tiny pull-compensation overhangs only at endpoints.
        margin=min(math.ceil(allow*self.ppm),max(0,(len(vals)-3)//2))
        return bool(vals[margin:len(vals)-margin if margin else len(vals)].all())
    def tie(self,a,b):
        delta=b-a; dist=np.linalg.norm(delta)
        if dist<.35*self.ppm:return
        p=a+delta*min(.7,.65*self.ppm/dist)
        self.stitch_to(p); self.stitch_to(a)
    def stop_path(self,trim=False):
        if self.current is not None and self.pos is not None:
            last=self.pos.copy(); self.tie(last,self.current)
            if trim:self.cmd(last,TRIM)
        self.current=None
    def color(self,color):
        if self.blocks:
            self.stop_path(True)
            self.cmd(self.pos,COLOR_CHANGE)
        self.blocks.append(color)
    def add_paths(self,paths,mask,maxmm):
        for path in paths:
            if len(path)<2: continue
            a=np.asarray(path[0]); b=np.asarray(path[1])
            if np.linalg.norm(a-b)<.1*self.ppm and len(path)==2:continue
            # Reverse paths when doing so keeps a short, hidden connection.
            if self.current is not None:
                last=np.asarray(path[-1])
                if np.linalg.norm(last-self.pos)<np.linalg.norm(a-self.pos) and self.safe(self.pos,last,mask):
                    path=path[::-1]; a=np.asarray(path[0]); b=np.asarray(path[1])
            connected=self.current is not None and self.safe(self.pos,a,mask) and np.linalg.norm(a-self.pos)<=4*self.ppm
            if connected:
                if np.linalg.norm(a-self.pos)>.08*self.ppm:self.stitch_to(a)
            else:
                if self.pos is not None:
                    self.stop_path(np.linalg.norm(a-self.pos)>=self.trim_at*self.ppm or not self.safe(self.pos,a,mask))
                self.cmd(a,JUMP); self.cmd(a,STITCH); self.tie(a,b)
            for p in path[1:]:
                p=np.asarray(p)
                if not self.safe(self.pos,p,mask,allow=.65):
                    self.stop_path(True); self.cmd(p,JUMP); self.cmd(p,STITCH)
                    self.current=None
                else:
                    previous=self.pos.copy(); self.stitch_to(p,maxmm); self.current=previous
    def finish(self):
        self.stop_path(True)
        if self.pos is not None:self.cmd(self.pos,END)

def digitize(data):
    warnings=[]
    fmt=data.get('format','dst')
    if fmt not in FORMATS: raise ValueError('Unsupported machine format.')
    fabric=data.get('fabric','woven')
    if fabric not in PRESETS:raise ValueError('Choose a fabric.')
    density,comp,length,under_spacing=PRESETS[fabric]
    width=number(data.get('width',90),10,250,'Width')
    hoop=data.get('hoop',[100,100])
    hw=number(hoop[0],40,360,'Hoop width'); hh=number(hoop[1],40,360,'Hoop height')
    background=data.get('background','auto')
    if background not in ('auto','keep','edge','matching'):raise ValueError('Invalid background setting.')
    count=int(number(data.get('colors',0),0,16,'Colors'))
    custom=data.get('mode')=='custom'
    angle_override=None; kind_override='auto'; under=True; trim_at=3.
    if custom:
        density=number(data.get('density',density),.28,.85,'Row spacing')
        comp=number(data.get('compensation',comp),0,.6,'Pull compensation')
        length=number(data.get('length',length),1.5,4,'Stitch length')
        trim_at=number(data.get('trim',3),1,12,'Trim distance')
        under=bool(data.get('underlay',True))
        kind_override=data.get('kind','auto')
        if kind_override not in ('auto','fill','satin','run'):raise ValueError('Invalid stitch type.')
        if data.get('angle') not in (None,''):angle_override=number(data['angle'],0,180,'Angle')
    rgb,fg=get_image(data['image'],background,warnings)
    height=width*rgb.shape[0]/rgb.shape[1]
    if height>250 or width+2*comp>hw or height+2*comp>hh:raise ValueError('Artwork plus compensation does not fit the selected hoop. Reduce width or choose a larger hoop.')
    # Physical raster resolution independent of source image dimensions.
    ppm=min(7.,1300/max(width,height)); w=max(2,round(width*ppm)); h=max(2,round(height*ppm))
    labels,colors,error=palette(rgb,fg,count)
    labels=np.asarray(Image.fromarray(labels).resize((w,h),Image.Resampling.NEAREST)).copy()
    if error>14:warnings.append('Artwork contains many shades. Simplified thread colors may lose detail.')
    if fabric=='cap':warnings.append('Cap preset is experimental. Verify center-out sequence and cap frame fit on the machine.')
    if fabric=='towel':warnings.append('High-pile fabric may need topping and additional underlay.')
    if fmt=='dst':warnings.append('DST does not reliably store thread colors. Use the included thread order.')
    if fmt in ('jef','pes','pec'):warnings.append('Verify the selected hoop and thread mapping on your machine.')
    if fmt in ('exp','u01'):warnings.append('Use the separate thread chart and confirm machine color-change and trim behavior.')
    builder=Builder(ppm,w,h,trim_at)
    components=[]; dropped=0; tiny=0; split_count=0
    min_area=max(2,round(.25*ppm*ppm))
    for i,color in colors.items():
        mask=labels==i
        lab,n=ndi.label(mask)
        sizes=np.bincount(lab.ravel())
        objs=ndi.find_objects(lab)
        items=[]
        for k,box in enumerate(objs,1):
            if box is None:continue
            if sizes[k]<min_area:dropped+=1;continue
            # Geometry on a tight padded region, not a full-image distance transform.
            local=(lab[box]==k)
            center,axis,thickness,elong=geometry(local,ppm)
            center+=np.array([box[1].start,box[0].start])
            items.append((k,box,int(sizes[k]),center,axis,thickness,elong))
        if items:components.append((i,color,lab,items))
    if not components:raise ValueError('All details are too small at this size.')
    if sum(len(c[3]) for c in components)>350:raise ValueError('Too many isolated shapes. Use cleaner artwork or fewer colors.')
    components.sort(key=lambda c:-sum(t[2] for t in c[3]))
    summary=Counter(); thread_overrides=data.get('threadColors',{}) if custom else {}
    for idx,color,lab,items in components:
        replacement=thread_overrides.get(str(idx),color)
        if isinstance(replacement,str) and len(replacement)==7 and replacement.startswith('#'):
            try:int(replacement[1:],16);color=replacement
            except ValueError:pass
        # Plan largest shapes first, then nearest remaining object.
        items.sort(key=lambda x:-x[2])
        planned=[]
        pos=np.array([w/2,h/2]) if builder.pos is None else builder.pos
        while items:
            j=0 if not planned else min(range(len(items)),key=lambda z:np.linalg.norm(items[z][3]-pos))
            it=items.pop(j);planned.append(it);pos=it[3]
        builder.color(color)
        before=len(builder.commands)
        for k,box,area,center,axis,thickness,elong in planned:
            mask=lab==k
            if thickness<.7:tiny+=1
            kind=kind_override
            if kind=='auto':
                kind='run' if thickness<.75 and elong>3 else ('satin' if .75<=thickness<=5.5 and elong>2.7 else 'fill')
            angle=angle_override if angle_override is not None else (axis+90 if kind in ('satin','run') else (30 if len(builder.blocks)%2 else -30))
            # Generate on a cropped region to bound scan cost; map back to the design.
            pad=max(3,math.ceil(comp*ppm)+2)
            y0=max(0,box[0].start-pad); x0=max(0,box[1].start-pad)
            y1=min(h,box[0].stop+pad); x1=min(w,box[1].stop+pad)
            local=mask[y0:y1,x0:x1]
            offset=np.array([x0,y0])
            def global_paths(paths):return [[p+offset for p in path] for path in paths]
            if under and kind!='run':
                distance=ndi.distance_transform_edt(np.pad(local,1))[1:-1,1:-1]
                inset=distance>=max(1.0,.45*ppm)
                if kind=='satin':
                    base,_=plan_paths(inset,ppm,angle,max(.8,under_spacing*.65),3.0,0,'run')
                else:
                    base,_=plan_paths(inset,ppm,angle+90,under_spacing,3.2,0,'fill')
                builder.add_paths(global_paths(base),mask,3.2)
            spacing=max(.45,length*.65) if kind=='run' else density
            paths,split=plan_paths(local,ppm,angle,spacing,length,0 if kind=='run' else comp,kind)
            if split:split_count+=1
            builder.add_paths(global_paths(paths),mask,7.0 if kind=='satin' else length)
            summary[kind]+=1
        if not any(c[2]==STITCH for c in builder.commands[before:]):
            raise ValueError('A thread layer has no sewable stitches. Reduce colors or enlarge the artwork.')
    builder.finish()
    if dropped:warnings.append(f'{dropped} isolated specks were removed.')
    if tiny:warnings.append(f'{tiny} narrow regions may need manual cleanup or a larger design.')
    if split_count:warnings.append('Wide satin spans were split into shorter stitches.')
    commands=builder.commands
    stitches=[p for p in commands if p[2]==STITCH]
    if not stitches:raise ValueError('No stitches generated. Try a larger design.')
    # Check actual needle penetrations against centered hoop bounds.
    if any(abs(x)>hw*5 or abs(y)>hh*5 for x,y,_ in stitches):raise ValueError('Stitches exceed the hoop boundary.')
    if len(stitches)>65000:warnings.append('High stitch count. Check the machine limit and fabric stability.')
    jumps=sum(c[2]==JUMP for c in commands); trims=sum(c[2]==TRIM for c in commands)
    if trims>max(30,len(stitches)/100):warnings.append('Many trims are required. Simplify artwork or review the stitch sequence.')
    pattern=EmbPattern()
    pattern.metadata('name','STITCH')
    for color in builder.blocks:pattern.add_thread(color)
    for x,y,cmd in commands:pattern.add_stitch_absolute(cmd,x,y)
    stream=io.BytesIO()
    writer=getattr(EmbPattern,'write_'+fmt)
    writer(pattern,stream)
    file=stream.getvalue()
    if not file:raise ValueError('The machine export is empty.')
    # Compact preview: commands are identical to the pre-encoding needle plan.
    xs=[s[0] for s in stitches]; ys=[s[1] for s in stitches]
    return {'format':fmt,'file':base64.b64encode(file).decode(),'commands':commands,
        'threads':builder.blocks,'palette':[{'id':str(i),'color':c} for i,c,_,_ in components],
        'stats':{'width':round((max(xs)-min(xs))/10,1),'height':round((max(ys)-min(ys))/10,1),
        'stitches':len(stitches),'jumps':jumps,'trims':trims,'colors':len(builder.blocks),
        'minutes':round(len(stitches)/650+trims*.05+max(0,len(builder.blocks)-1)*.2,1),'types':dict(summary)},
        'warnings':warnings,'hoop':[hw,hh]}
