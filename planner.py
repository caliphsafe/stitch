"""Object-based embroidery planning. All geometry is in design pixels (ppm)."""
import math, heapq
from collections import defaultdict
import numpy as np
from scipy import ndimage as ndi
from pyembroidery import STITCH,JUMP,TRIM,COLOR_CHANGE,END

def length(a,b):
    return math.hypot(float(a[0]-b[0]),float(a[1]-b[1]))

def simplify(points, tolerance):
    if len(points)<3:return np.asarray(points,float)
    p=np.asarray(points,float); keep={0,len(p)-1}; stack=[(0,len(p)-1)]
    while stack:
        a,b=stack.pop()
        if b-a<2:continue
        v=p[b]-p[a]; delta=p[a+1:b]-p[a]; norm=np.dot(v,v)
        t=np.clip(delta@v/max(norm,1e-12),0,1)
        d=np.linalg.norm(delta-t[:,None]*v,axis=1)
        k=int(np.argmax(d))
        if d[k]>tolerance:
            j=a+1+k;keep.add(j);stack.extend([(a,j),(j,b)])
    return p[sorted(keep)]

def resample(points,step):
    p=np.asarray(points,float)
    if len(p)<2:return p
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    keep=np.r_[True,np.diff(d)>1e-8];d=d[keep];p=p[keep]
    if len(p)<2:return p
    t=np.linspace(0,d[-1],max(2,math.ceil(d[-1]/step)+1))
    return np.column_stack([np.interp(t,d,p[:,i]) for i in (0,1)])

def inside(mask,p):
    x,y=np.rint(p).astype(int)
    return 0<=y<mask.shape[0] and 0<=x<mask.shape[1] and bool(mask[y,x])

def clear_line(mask,a,b):
    n=max(2,math.ceil(length(a,b)*2)+1)
    pts=np.rint(np.linspace(a,b,n)).astype(int);x,y=pts.T
    if (x<0).any() or (y<0).any() or (x>=mask.shape[1]).any() or (y>=mask.shape[0]).any():return False
    return bool(mask[y,x].all())

def boundary_loops(mask):
    """Trace directed pixel edges, preserving exterior and interior rings."""
    a=np.pad(mask,1); h,w=mask.shape
    edges=defaultdict(list)
    for cond,start,end in [
        (mask & ~a[:-2,1:-1],(0,0),(1,0)),
        (mask & ~a[1:-1,2:],(1,0),(1,1)),
        (mask & ~a[2:,1:-1],(1,1),(0,1)),
        (mask & ~a[1:-1,:-2],(0,1),(0,0))]:
        yy,xx=np.where(cond)
        for x,y in zip(xx.tolist(),yy.tolist()):
            edges[(x+start[0],y+start[1])].append((x+end[0],y+end[1]))
    loops=[]
    while edges:
        start=next(iter(edges));p=start;loop=[p]
        while p in edges:
            q=edges[p].pop()
            if not edges[p]:del edges[p]
            loop.append(q);p=q
            if p==start:break
        if len(loop)>=4 and loop[-1]==start:
            loops.append(np.asarray(loop,float)-.5)
    return loops

def scan_rows(mask,angle,spacing,stitch,ppm):
    """Continuous serpentine chains with staggered needle penetrations."""
    c,s=math.cos(math.radians(angle)),math.sin(math.radians(angle))
    h,w=mask.shape
    corners=np.array([[0,0],[w-1,0],[0,h-1],[w-1,h-1]],float)
    u=corners[:,0]*c+corners[:,1]*s;v=-corners[:,0]*s+corners[:,1]*c
    u0=math.floor(u.min())-2;v0=math.floor(v.min())-2
    shape=(math.ceil(v.max())-v0+3,math.ceil(u.max())-u0+3)
    rot=ndi.affine_transform(mask.astype(np.uint8),[[c,s],[-s,c]],[s*u0+c*v0,c*u0-s*v0],output_shape=shape,order=0)>0
    def xy(x,y):return np.array([c*(x+u0)-s*(y+v0),s*(x+u0)+c*(y+v0)])
    ys=np.flatnonzero(rot.any(axis=1))
    if not len(ys):return []
    # Center first/last row inside the coverage, rather than on a tangent tip.
    n=max(1,round((ys[-1]-ys[0]+1)/max(1,spacing*ppm)))
    rows=np.unique(np.rint(np.linspace(ys[0],ys[-1],n+2)[1:-1]).astype(int))
    chains=[];active={}
    for row,y in enumerate(rows):
        cuts=np.flatnonzero(np.diff(np.r_[False,rot[y],False]))
        spans=[(int(a),int(b-1)) for a,b in zip(cuts[::2],cuts[1::2]) if b-a>=2]
        nxt={};used=set()
        for a,b in spans:
            options=[(min(b,ob)-max(a,oa),i) for i,(oa,ob) in active.items() if i not in used and min(b,ob)>=max(a,oa)-1]
            if options:i=max(options)[1];used.add(i)
            else:i=len(chains);chains.append([])
            nxt[i]=(a,b)
            step=stitch*ppm;phase=(row%4+1)*step/4
            x=[a]+[a+t for t in np.arange(phase,b-a-.3*ppm,step) if t>=.3*ppm]+[b]
            if len(chains[i])%2:x.reverse()
            chains[i].append(np.asarray([xy(t,y) for t in x]))
        active=nxt
    return [p for chain in chains for p in chain]

def skeleton(mask):
    """Zhang-Suen thinning of a binary region; no external runtime dependency."""
    a=np.pad(mask.astype(np.uint8),1)
    for _ in range(max(mask.shape)):
        changed=False
        for phase in (0,1):
            p=[a[:-2,1:-1],a[:-2,2:],a[1:-1,2:],a[2:,2:],a[2:,1:-1],a[2:,:-2],a[1:-1,:-2],a[:-2,:-2]]
            n=sum(p);trans=sum((p[i]==0)&(p[(i+1)%8]==1) for i in range(8))
            test=(a[1:-1,1:-1]==1)&(n>=2)&(n<=6)&(trans==1)
            if phase==0:test&=(p[0]*p[2]*p[4]==0)&(p[2]*p[4]*p[6]==0)
            else:test&=(p[0]*p[2]*p[6]==0)&(p[0]*p[4]*p[6]==0)
            if test.any():a[1:-1,1:-1][test]=0;changed=True
        if not changed:break
    return a[1:-1,1:-1].astype(bool)

def center_paths(mask):
    sk=skeleton(mask);ys,xs=np.where(sk);nodes=set(zip(xs.tolist(),ys.tolist()))
    graph={}
    for x,y in nodes:
        neighbors=[]
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            q=(x+dx,y+dy)
            if q not in nodes:continue
            if dx and dy and ((x+dx,y) in nodes or (x,y+dy) in nodes):continue
            neighbors.append(q)
        graph[(x,y)]=sorted(neighbors)
    visited=set();paths=[]
    def edge(a,b):return tuple(sorted((a,b)))
    def walk(a,b):
        p=[a,b];visited.add(edge(a,b))
        while len(graph[b])==2:
            q=next((q for q in graph[b] if edge(b,q) not in visited),None)
            if q is None:break
            visited.add(edge(b,q));p.append(q);a,b=b,q
        return np.asarray(p,float)
    for a in sorted(graph,key=lambda p:(len(graph[p])==2,p)):
        for b in graph[a]:
            if edge(a,b) not in visited:paths.append(walk(a,b))
    return paths

def satin_plan(mask,paths,ppm,density,comp):
    """Local normal rails along unbranched centerlines. Reject unsuitable columns."""
    if len(paths)!=1:return None
    raw=paths[0]
    if len(raw)<3:return None
    closed=length(raw[0],raw[-1])<.1
    line=resample(simplify(raw,.22*ppm),max(.5,density*ppm/2))
    if len(line)<4:return None
    # Extend an open centerline into its caps, avoiding the skeleton's end inset.
    if not closed:
        for end,other in ((0, min(3,len(line)-1)),(-1,max(0,len(line)-4))):
            direction=line[end]-line[other];norm=np.linalg.norm(direction)
            if norm<.01:continue
            direction/=norm;p=line[end].copy()
            for _ in range(math.ceil(4*ppm)):
                q=p+direction*.5
                if not inside(mask,q):break
                p=q
            if end==0:line=np.vstack([p,line])
            else:line=np.vstack([line,p])
        line=resample(line,max(.5,density*ppm/2))
    left=[];right=[]
    for i,p in enumerate(line):
        a=line[max(0,i-3)];b=line[min(len(line)-1,i+3)]
        if closed:
            a=line[(i-3)%(len(line)-1)];b=line[(i+3)%(len(line)-1)]
        tangent=b-a;norm=np.linalg.norm(tangent)
        if norm<.01:return None
        normal=np.array([-tangent[1],tangent[0]])/norm
        if not inside(mask,p):return None
        rails=[]
        for sign in (-1,1):
            d=0.
            while d<=4.1*ppm and inside(mask,p+normal*sign*(d+.25)):d+=.25
            if d>4.1*ppm:return None
            rails.append(p+normal*sign*(max(0,d-.35)+min(comp*ppm,d*.15)))
        if length(*rails)>7*ppm:return None
        left.append(rails[0]);right.append(rails[1])
    widths=np.linalg.norm(np.asarray(left)-right,axis=1)
    if np.median(widths)<.6*ppm:return None
    cover=np.asarray([left[i] if i%2==0 else right[i] for i in range(len(line))])
    # Don't force a satin column across a sharp corner or a hole.
    allowed=ndi.binary_dilation(mask,iterations=max(1,math.ceil(comp*ppm+.5)))
    if any(not clear_line(allowed,a,b) for a,b in zip(cover,cover[1:])):return None
    return line, np.asarray(left),np.asarray(right),cover

class Router:
    def __init__(self,mask,ppm,comp):
        self.mask=mask;self.ppm=ppm
        self.allowed=ndi.distance_transform_edt(~mask)<=max(.75,comp*ppm+.55)
        self.nearest=ndi.distance_transform_edt(~mask,return_distances=False,return_indices=True)
    def snap(self,p):
        x,y=np.rint(p).astype(int);x=np.clip(x,0,self.mask.shape[1]-1);y=np.clip(y,0,self.mask.shape[0]-1)
        yy,xx=self.nearest[:,y,x];return int(xx),int(yy)
    def connect(self,a,b):
        if clear_line(self.allowed,a,b):return [b]
        if length(a,b)>25*self.ppm:return None
        start=self.snap(a);goal=self.snap(b)
        if not clear_line(self.allowed,a,start) or not clear_line(self.allowed,goal,b):return None
        # A* travels inside the current object, never across exposed fabric or holes.
        heap=[(length(start,goal),0,start)];cost={start:0};parent={};seen=0
        while heap and seen<18000:
            _,g,p=heapq.heappop(heap)
            if g!=cost.get(p):continue
            seen+=1
            if p==goal:
                route=[p]
                while p!=start:p=parent[p];route.append(p)
                route.reverse();route=[np.asarray(a),*map(np.asarray,route),np.asarray(b)]
                # Greedily collapse to visible interior segments.
                out=[];i=0
                while i<len(route)-1:
                    j=min(len(route)-1,i+max(2,int(5*self.ppm)))
                    while j>i+1 and not clear_line(self.allowed,route[i],route[j]):j-=1
                    if not clear_line(self.allowed,route[i],route[j]):return None
                    out.append(route[j]);i=j
                if sum(length(x,y) for x,y in zip([a]+out[:-1],out))>35*self.ppm:return None
                return out
            x,y=p
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                q=(x+dx,y+dy);qx,qy=q
                if not (0<=qx<self.mask.shape[1] and 0<=qy<self.mask.shape[0] and self.mask[qy,qx]):continue
                if dx and dy and not (self.mask[y,qx] or self.mask[qy,x]):continue
                ng=g+(1.41421356237 if dx and dy else 1)
                if ng<cost.get(q,float('inf')):
                    cost[q]=ng;parent[q]=p;heapq.heappush(heap,(ng+length(q,goal),ng,q))
        return None

class Needle:
    def __init__(self,ppm,w,h,trim):
        self.ppm=ppm;self.center=np.array([(w-1)/2,(h-1)/2]);self.trim=trim
        self.commands=[];self.threads=[];self.pos=None;self.last=None;self.active=False
    def cmd(self,p,command):
        p=np.asarray(p,float);x,y=np.rint((p-self.center)*10/self.ppm).astype(int)
        item=(int(x),int(y),command)
        if command==STITCH and self.commands and self.commands[-1]==item:return
        self.commands.append(item);self.pos=p
        if len(self.commands)>130000:raise ValueError('Design is too complex. Reduce size or colors.')
    def stitch(self,p,limit=3):
        p=np.asarray(p,float);a=self.pos.copy()
        if length(a,p)<.06*self.ppm:return
        for q in np.linspace(a,p,max(1,math.ceil(length(a,p)/(limit*self.ppm)))+1)[1:]:
            self.last=self.pos.copy();self.cmd(q,STITCH)
    def lock(self,a,b):
        if length(a,b)<.35*self.ppm:return
        p=a+(b-a)*min(.8,.55*self.ppm/length(a,b))
        self.stitch(p);self.stitch(a)
    def finish_thread(self,trim=True):
        if self.active:
            if self.last is not None:self.lock(self.pos.copy(),self.last.copy())
            if trim:self.cmd(self.pos,TRIM)
        self.active=False;self.last=None
    def color(self,color):
        if self.threads and self.threads[-1]==color:return
        if self.threads:self.finish_thread();self.cmd(self.pos,COLOR_CHANGE)
        self.threads.append(color)
    def start(self,a,b):
        self.cmd(a,JUMP);self.cmd(a,STITCH);self.active=True;self.last=None;self.lock(a,b)
    def path(self,points,router,offset,limit,allow_reverse=False):
        pts=np.asarray(points,float)
        if len(pts)<2:return
        a,b=pts[0],pts[1]
        if self.active:
            local=self.pos-offset
            if allow_reverse and length(local,pts[-1])<length(local,a):
                pts=pts[::-1];a,b=pts[0],pts[1]
            route=router.connect(local,a)
            if route is None:
                self.finish_thread(length(local,a)>=self.trim*self.ppm or not clear_line(router.allowed,local,a))
                self.start(a+offset,b+offset)
            else:
                for p in route:self.stitch(p+offset,2.5)
        else:self.start(a+offset,b+offset)
        for p,q in zip(pts,pts[1:]):
            if clear_line(router.allowed,p,q):self.stitch(q+offset,limit)
            else:
                route=router.connect(p,q)
                if route is None:self.finish_thread();self.start(q+offset,p+offset)
                else:
                    for r in route:self.stitch(r+offset,2.5)
    def finish(self):
        self.finish_thread()
        if self.pos is not None:self.cmd(self.pos,END)

def object_paths(mask,ppm,kind,density,comp,stitch,angle,under,under_spacing,underlay_style='auto'):
    dist=ndi.distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]
    thickness=2*float(np.quantile(dist[mask],.85))/ppm
    # Skeleton topology is computed only for narrow shapes.
    centers=center_paths(mask) if kind in ('run','bean','satin') or (kind=='auto' and thickness<6) else []
    total=sum(np.linalg.norm(np.diff(p,axis=0),axis=1).sum() for p in centers)/ppm
    if kind=='auto':
        if thickness<.85 and total>1:kind='run'
        elif .85<=thickness<=5.8 and total>2:kind='satin'
        else:kind='fill'
    satin=satin_plan(mask,centers,ppm,density,comp) if kind=='satin' else None
    fallback=kind=='satin' and satin is None
    if fallback:kind='fill'
    # Pull compensation for fill is directional, not a blanket expansion.
    covermask=mask.copy()
    if kind=='fill' and comp>0:
        rad=round(comp*ppm); theta=math.radians(angle)
        for t in range(-rad,rad+1):
            dx=round(t*math.cos(theta));dy=round(t*math.sin(theta))
            covermask |= ndi.shift(mask,(dy,dx),order=0,mode='constant',cval=0,prefilter=False)
    paths=[]
    style=underlay_style
    if style=='auto':style=('center' if thickness<2 else 'edge' if thickness<3.5 else 'edge+zigzag') if kind=='satin' else ('edge+fill' if thickness>=2 else 'none')
    if not under or kind in ('run','bean'):style='none'
    if satin is None and style in ('center','zigzag','edge+zigzag'):style='edge+fill' if style!='center' else 'edge'
    if 'edge' in style:
        inset=dist>=max(1,.5*ppm)
        for loop in boundary_loops(inset):
            p=simplify(loop,.18*ppm)
            if len(p)>3:paths.append(('underlay',p,2.4,True))
    if satin is not None:
        center,left,right,cover=satin
        if style=='center' or style=='edge+zigzag' or style=='zigzag':
            paths.append(('underlay',simplify(center,.15*ppm),2.4,True))
        if 'zigzag' in style:
            step=max(1,round(under_spacing*2/density))
            zig=np.asarray([center[i]+.65*((left if j%2==0 else right)[i]-center[i]) for j,i in enumerate(range(0,len(center),step))])
            if len(zig)>1:paths.append(('underlay',zig,5.0,True))
        paths.append(('cover',cover,7.,True))
    elif kind in ('run','bean'):
        if not centers:centers=center_paths(mask)
        for p in centers:
            p=simplify(p,.12*ppm)
            if len(p)<2:continue
            if kind=='bean':
                q=resample(p,min(stitch,2.2)*ppm);p=np.asarray([q[0]]+[z for a,b in zip(q,q[1:]) for z in (b,a,b)])
            paths.append(('cover',p,stitch,True))
        if not paths:kind='fill';fallback=True
    if kind=='fill':
        if 'fill' in style:
            inset=dist>=max(1,.55*ppm)
            paths.extend(('underlay',p,3.2,True) for p in scan_rows(inset,angle+90,under_spacing,3.0,ppm))
        paths.extend(('cover',p,stitch,False) for p in scan_rows(covermask,angle,density,stitch,ppm))
        if not any(x[0]=='cover' for x in paths):
            for p in center_paths(mask):
                if len(p)>1:paths.append(('cover',p,stitch,True))
    return kind,style,paths,fallback,covermask
