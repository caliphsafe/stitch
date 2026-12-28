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
                removed=ndi.binary_propagation(seeds, mask=same)
                if background!='auto' or (fg & ~removed).any():fg &= ~removed
    if not fg.any(): raise ValueError('No artwork remains. Try keeping the background.')
    yy,xx = np.where(fg)
    sl = np.s_[yy.min():yy.max()+1,xx.min():xx.max()+1]
    return rgb[sl],fg[sl]

def palette(rgb,fg,requested):
    """Choose observed solid colors, treating antialiasing as coverage, not thread."""
    # A stable interior is surrounded by similar pixels. Exclude alpha edges too.
    # A 5px neighborhood removes the usual 1-2px antialiasing fringe.
    stable=fg.copy()
    for channel in range(3):
        plane=rgb[:,:,channel]
        stable &= (ndi.maximum_filter(plane,size=5).astype(np.int16)-
                   ndi.minimum_filter(plane,size=5).astype(np.int16))<=14
    stable &= ndi.binary_erosion(fg,iterations=2,border_value=1)
    if stable.sum()<max(8,fg.sum()*.05):
        stable=fg.copy()
        for channel in range(3):
            plane=rgb[:,:,channel]
            stable &= (ndi.maximum_filter(plane,size=3).astype(np.int16)-
                       ndi.minimum_filter(plane,size=3).astype(np.int16))<=18
    training=rgb[stable] if stable.sum()>=max(4,fg.sum()*.02) else rgb[fg]
    # Histogram observed RGB values (5 bits per channel). Each representative is
    # an actual pixel color, never a synthetic average of black and white.
    values=training.astype(np.int32)
    codes=(values[:,0]>>3)*1024+(values[:,1]>>3)*32+(values[:,2]>>3)
    counts=np.bincount(codes,minlength=32768)
    bins=np.flatnonzero(counts)
    # Pick a modal exact RGB value per occupied bin, with deterministic ties.
    packed=(values[:,0]<<16)|(values[:,1]<<8)|values[:,2]
    exact,frequency=np.unique(packed,return_counts=True)
    rr=(exact>>16)&255; gg=(exact>>8)&255; bb=exact&255
    exact_bins=(rr>>3)*1024+(gg>>3)*32+(bb>>3)
    order=np.lexsort((exact,-frequency,exact_bins))
    sorted_bins=exact_bins[order]
    first=order[np.r_[True,sorted_bins[1:]!=sorted_bins[:-1]]]
    reps=np.zeros((32768,3),dtype=np.int32)
    reps[exact_bins[first]]=np.column_stack((rr[first],gg[first],bb[first]))
    representatives=reps[bins]
    weights=counts[bins]
    remaining=np.ones(len(bins),dtype=bool)
    chosen=[]
    # Subtle edge shades and near-duplicates should not become sewing stops.
    # Explicit color count is a maximum, not an instruction to invent shades.
    limit=requested or 12
    threshold=32**2
    min_support=max(2,int(len(training)*.003))
    for _ in range(limit):
        if not remaining.any():break
        available=np.where(remaining,weights,0)
        i=int(np.argmax(available))
        if chosen and weights[remaining].sum()<min_support:break
        # Do not add a weak isolated bin unless its neighboring shades also
        # represent enough stable artwork.
        d=((representatives-representatives[i])**2).sum(axis=1)
        if chosen and weights[remaining & (d<=threshold)].sum()<min_support:
            remaining[i]=False
            # Reconsider other candidates without consuming a color slot.
            while remaining.any():
                i=int(np.argmax(np.where(remaining,weights,0)))
                d=((representatives-representatives[i])**2).sum(axis=1)
                if weights[remaining & (d<=threshold)].sum()>=min_support:break
                remaining[i]=False
            if not remaining.any():break
        chosen.append(representatives[i])
        remaining &= d>threshold
    # Black/white artwork can have thin strokes with no 5px interior. Keep
    # observed endpoint colors if both are present and there is no substantial
    # stable gray region. Do not apply this override to an explicit 1-color limit.
    full=rgb[fg].astype(np.int32)
    neutral=np.ptp(full,axis=1)<=12
    dark=neutral & (full.max(axis=1)<=25)
    light=neutral & (full.min(axis=1)>=230)
    mid=training.astype(np.int32)
    stable_middle=((mid.min(axis=1)>25)&(mid.max(axis=1)<230)).mean()
    if (requested!=1 and neutral.mean()>=.995 and
        dark.sum()>=max(2,len(full)*.002) and light.sum()>=max(2,len(full)*.002) and
        stable_middle<.003):
        def observed_mode(pixels):
            packed=(pixels[:,0]<<16)|(pixels[:,1]<<8)|pixels[:,2]
            vals,cnt=np.unique(packed,return_counts=True)
            v=int(vals[np.argmax(cnt)])
            return [(v>>16)&255,(v>>8)&255,v&255]
        chosen=[observed_mode(full[dark]),observed_mode(full[light])]
    pal=np.asarray(chosen,dtype=np.int32)
    labels=np.full(fg.shape,255,dtype=np.uint8)
    pixels=rgb[fg]
    assigned=np.empty(len(pixels),dtype=np.uint8)
    total_error=0.
    for offset in range(0,len(pixels),32768):
        chunk=pixels[offset:offset+32768].astype(np.int32)
        distances=((chunk[:,None,:]-pal[None,:,:])**2).sum(axis=2)
        nearest=np.argmin(distances,axis=1)
        assigned[offset:offset+len(chunk)]=nearest
        total_error+=float(distances[np.arange(len(chunk)),nearest].sum())
    labels[fg]=assigned
    colors={int(i): '#%02x%02x%02x'%tuple(pal[int(i)]) for i in np.unique(assigned)}
    return labels, colors, math.sqrt(total_error/(3*len(pixels)))

def source_palette(colors):
    return [{'id':str(i),'color':c} for i,c in colors.items()]

def artwork_palette(data):
    background=data.get('background','auto')
    if background not in ('auto','keep','edge','matching'):raise ValueError('Invalid background setting.')
    count=int(number(data.get('colors',0),0,16,'Colors'))
    rgb,fg=get_image(data['image'],background,[])
    labels,colors,error=palette(rgb,fg,count)
    return rgb,labels,colors,error

def analyze(data):
    _,labels,colors,error=artwork_palette(data)
    rgba=np.zeros((*labels.shape,4),dtype=np.uint8)
    for i,color in colors.items():
        rgba[labels==i]=[int(color[j:j+2],16) for j in (1,3,5)]+[255]
    preview=io.BytesIO()
    Image.fromarray(rgba,'RGBA').save(preview,format='PNG')
    return {'palette':source_palette(colors),'preview':base64.b64encode(preview.getvalue()).decode()}

def merge_thread_colors(labels,colors,overrides):
    """Union all source masks assigned to the same final RGB before planning."""
    if not isinstance(overrides,dict):raise ValueError('Invalid thread color settings.')
    grouped=np.full(labels.shape,255,dtype=np.uint8)
    final={}
    lookup={}
    for i,color in colors.items():
        replacement=overrides.get(str(i),color)
        if not isinstance(replacement,str) or len(replacement)!=7 or not replacement.startswith('#'):
            raise ValueError('Invalid thread color.')
        try:int(replacement[1:],16)
        except ValueError:raise ValueError('Invalid thread color.')
        replacement=replacement.lower()
        if replacement not in lookup:
            idx=len(final);lookup[replacement]=idx;final[idx]=replacement
        grouped[labels==i]=lookup[replacement]
    return grouped,final

from planner import Needle, Router, object_paths, boundary_loops, simplify

def digitize(data):
    warnings=[]
    fmt=data.get('format','dst')
    if fmt not in FORMATS:raise ValueError('Unsupported machine format.')
    fabric=data.get('fabric','woven')
    if fabric not in PRESETS:raise ValueError('Choose a fabric.')
    density,comp,stitch,under_spacing=PRESETS[fabric]
    width=number(data.get('width',90),10,250,'Width')
    hoop=data.get('hoop',[100,100])
    hw=number(hoop[0],40,360,'Hoop width');hh=number(hoop[1],40,360,'Hoop height')
    custom=data.get('mode')=='custom'
    kind='auto';angle=None;under=True;trim=3.
    kinds=('auto','fill','satin','run','bean')
    styles=('auto','none','center','edge','zigzag','edge+zigzag','edge+fill')
    if custom:
        density=number(data.get('density',density),.28,.85,'Row spacing')
        comp=number(data.get('compensation',comp),0,.6,'Pull compensation')
        stitch=number(data.get('length',stitch),1.5,4,'Stitch length')
        trim=number(data.get('trim',3),1,12,'Trim distance')
        under=bool(data.get('underlay',True))
        kind=data.get('kind','auto')
        if kind not in kinds:raise ValueError('Invalid stitch type.')
        if data.get('angle') not in (None,''):angle=number(data['angle'],0,180,'Angle')
    rgb,labels,colors,error=artwork_palette(data)
    original_palette=source_palette(colors)
    labels,colors=merge_thread_colors(labels,colors,data.get('threadColors',{}))
    height=width*rgb.shape[0]/rgb.shape[1]
    if height>250 or width+2*comp>hw or height+2*comp>hh:raise ValueError('Artwork plus compensation does not fit the selected hoop. Reduce width or choose a larger hoop.')
    ppm=min(8.,1500/max(width,height));w=max(2,round(width*ppm));h=max(2,round(height*ppm))
    labels=np.asarray(Image.fromarray(labels).resize((w,h),Image.Resampling.NEAREST)).copy()
    if error>14:warnings.append('Artwork contains many shades. Simplified thread colors may lose detail.')
    if fabric=='cap':warnings.append('Cap sequence is experimental. Verify center-out sewing and cap frame fit.')
    if fabric=='towel':warnings.append('High-pile fabric may need topping and additional underlay.')
    if fmt=='dst':warnings.append('DST does not reliably store thread colors. Use the included thread order.')
    if fmt in ('jef','pes','pec','exp','u01'):warnings.append('Verify hoop, thread mapping and trim behavior on your machine.')
    overrides=data.get('objects',{})
    if not isinstance(overrides,dict) or len(overrides)>350:raise ValueError('Invalid object settings.')
    groups=[];dropped=0
    for i,color in colors.items():
        lab,n=ndi.label(labels==i)
        sizes=np.bincount(lab.ravel());items=[]
        for k,box in enumerate(ndi.find_objects(lab),1):
            if box is None:continue
            if sizes[k]<max(2,round(.16*ppm*ppm)):dropped+=1;continue
            y0=max(0,box[0].start-5);x0=max(0,box[1].start-5)
            y1=min(h,box[0].stop+5);x1=min(w,box[1].stop+5)
            # Pad outside the image as well, preserving compensation at the design edge.
            mask=np.pad(lab[y0:y1,x0:x1]==k,5)
            off=np.array([x0-5,y0-5])
            yy,xx=np.where(mask);center=np.array([xx.mean(),yy.mean()])+off
            items.append((f'{i}:{k}',mask,off,center,int(sizes[k])))
        if items:groups.append((color,items))
    if not groups:raise ValueError('All details are too small at this size.')
    if sum(len(g[1]) for g in groups)>350:raise ValueError('Too many isolated shapes. Use cleaner artwork or fewer colors.')
    # Larger background masses first; color blocks remain contiguous.
    groups.sort(key=lambda g:-sum(t[4] for t in g[1]))
    needle=Needle(ppm,w,h,trim);objects=[];types=Counter();fallbacks=0;short=0
    for color,items in groups:
        items.sort(key=lambda t:-t[4])
        if fabric=='cap':items.sort(key=lambda t:abs(t[3][0]-w/2))
        first=True
        while items:
            index=0 if first or needle.pos is None else min(range(len(items)),key=lambda j:np.linalg.norm(items[j][3]-needle.pos))
            oid,mask,off,center,area=items.pop(index);first=False
            options=overrides.get(oid,{}) if custom else {}
            if not isinstance(options,dict):raise ValueError('Invalid object settings.')
            okind=options.get('kind',kind)
            if okind not in kinds:raise ValueError('Invalid object stitch type.')
            d=number(options.get('density',density),.28,.85,'Object row spacing')
            c=number(options.get('compensation',comp),0,.6,'Object pull compensation')
            l=number(options.get('length',stitch),1.5,4,'Object stitch length')
            a=options.get('angle',angle)
            if a in ('',None):a=30 if len(needle.threads)%2==0 else 150
            else:a=number(a,0,180,'Object angle')
            style=options.get('underlay','auto')
            if style not in styles:raise ValueError('Invalid object underlay.')
            actual,ustyle,paths,fallback,covermask=object_paths(mask,ppm,okind,d,c,l,a,under,under_spacing,style)
            if fallback:fallbacks+=1
            if not paths:dropped+=1;continue
            router=Router(mask|covermask,ppm,c)
            # Separate physical objects always get a new start, never a visible travel stitch.
            if needle.active:needle.finish_thread()
            needle.color(color);before=len(needle.commands)
            for phase,p,maxlen,reverse in paths:needle.path(p,router,off,maxlen,reverse)
            if not any(t[2]==STITCH for t in needle.commands[before:]):continue
            types[actual]+=1
            rings=[]
            for ring in boundary_loops(mask):
                ring=simplify(ring,.18*ppm)
                if len(ring)>2:rings.append(np.round((ring+off-needle.center)*10/ppm,1).tolist())
            objects.append({'id':oid,'color':color,'kind':actual,'underlay':ustyle,'density':d,'angle':a,'length':l,'compensation':c,'area':round(area/(ppm*ppm),1),'rings':rings,'start':before,'end':len(needle.commands)})
    needle.finish()
    commands=needle.commands;stitches=[p for p in commands if p[2]==STITCH]
    if not stitches:raise ValueError('No stitches generated. Try a larger design.')
    if any(abs(x)>hw*5 or abs(y)>hh*5 for x,y,_ in stitches):raise ValueError('Stitches exceed the hoop boundary.')
    if dropped:warnings.append(f'{dropped} tiny or unsewable shapes were omitted.')
    if fallbacks:warnings.append(f'{fallbacks} shapes could not form safe satin columns and used a different stitch type.')
    if len(stitches)>65000:warnings.append('High stitch count. Check machine limits and fabric stability.')
    jumps=sum(p[2]==JUMP for p in commands);trims=sum(p[2]==TRIM for p in commands)
    if trims>max(30,len(stitches)/100):warnings.append('Many trims are required. Review object sequence.')
    moves=[math.hypot(b[0]-a[0],b[1]-a[1])/10 for a,b in zip(commands,commands[1:]) if b[2]==STITCH and a[2]==STITCH]
    short=sum(0<m<.35 for m in moves)
    if short>len(stitches)*.12:warnings.append('Many short stitches. Inspect fine details before sewing.')
    pattern=EmbPattern();pattern.metadata('name','STITCH')
    for color in needle.threads:pattern.add_thread(color)
    for x,y,cmd in commands:pattern.add_stitch_absolute(cmd,x,y)
    stream=io.BytesIO();getattr(EmbPattern,'write_'+fmt)(pattern,stream)
    file=stream.getvalue()
    if not file:raise ValueError('The machine export is empty.')
    xs=[s[0] for s in stitches];ys=[s[1] for s in stitches]
    return {'engine':'2.0','format':fmt,'file':base64.b64encode(file).decode(),'commands':commands,'threads':needle.threads,'palette':original_palette,'objects':objects,
      'stats':{'width':round((max(xs)-min(xs))/10,1),'height':round((max(ys)-min(ys))/10,1),'stitches':len(stitches),'jumps':jumps,'trims':trims,'colors':len(needle.threads),'minutes':round(len(stitches)/650+trims*.05+max(0,len(needle.threads)-1)*.2,1),'types':dict(types),'shortStitches':short,'objects':len(objects)},'warnings':warnings,'hoop':[hw,hh]}
