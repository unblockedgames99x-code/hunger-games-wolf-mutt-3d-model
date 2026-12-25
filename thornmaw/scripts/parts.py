"""Individually modelled hard parts: teeth, claws, eyes, thorns (quad lofts)."""
import numpy as np
from anatomy import *
def loft(P,R,seg=16,flat=1.0,up=(0,0,1),ridge=0.0):
    """tapered swept tube -> quads + tip/base caps. P centreline, R radii."""
    P=np.asarray(P,float);n=len(P);T=np.gradient(P,axis=0);T/=np.linalg.norm(T,axis=1)[:,None]
    V=[];a=np.linspace(0,2*np.pi,seg,endpoint=False)
    for i in range(n):
        s=np.cross(T[i],up);s/=np.linalg.norm(s)+1e-9;u=np.cross(s,T[i])
        rr=R[i]*(1+ridge*np.cos(a*5+i*.0))
        V.append(P[i]+np.outer(np.cos(a)*rr*flat,s)+np.outer(np.sin(a)*rr,u))
    V=np.concatenate(V);F=[]
    for i in range(n-1):
        for j in range(seg):
            k=(j+1)%seg;F.append((i*seg+j,i*seg+k,(i+1)*seg+k,(i+1)*seg+j))
    for base,rev in ((0,True),((n-1)*seg,False)):   # quad caps
        for j in range(seg//2-1):
            q=(base+j,base+j+1,base+seg-j-2,base+seg-j-1)
            F.append(q[::-1] if rev else q)
    return V,np.array(F)
def curve(p0,d,L,bend,n=12):
    """arc from p0 along d curving toward bend"""
    d=np.asarray(d,float);d/=np.linalg.norm(d);b=np.asarray(bend,float);b=b-d*(b@d);b/=np.linalg.norm(b)+1e-9
    t=np.linspace(0,1,n)[:,None];return np.asarray(p0)+L*(d*t+b*t*t*.38)
def cat(L):
    V=[];F=[];o=0
    for v,f in L: V.append(v);F.append(f+o);o+=len(v)
    return np.concatenate(V),np.concatenate(F)
def mir(L): return L+[(v*[-1,1,1],f[:,::-1]) for v,f in L]
prof=lambda n,p=.75: np.maximum((1-np.linspace(0,1,n)**1.7)**p,.035)
def teeth():
    rng=np.random.default_rng(4);U=[];L=[]
    def tooth(T,A,Z,t,length,rad,sgn,bend,flat,lean=0.):
        p=A(t);p=p*[.94,.985,1]+[0,0,Z(t)-sgn*-.0+(-sgn)*.0]
        base=T(p+[0,0,-sgn*.012]);tip=T(p+np.array([lean,0,sgn*.2]));d=tip-base
        n=14;P=curve(base,d,length*S,T(p+np.array(bend))-T(p),n)
        r=rad*S*prof(n); r[:3]*=[.86,.95,1.0]
        return loft(P,r,16,flat,up=(0,1,0) if flat==1 else tuple(T(p+[1,0,0])-T(p)),ridge=.03)
    # upper: 3 incisors, canine, 4 premolar/carnassial blades
    for t,l,r in ((.045,.036,.0085),(.115,.040,.0095),(.175,.052,.0110)): U.append(tooth(H,arc_u,UZ,t,l,r,-1,(0,-1,0),1,.004))
    U.append(tooth(H,arc_u,UZ,.27,.128,.0190,-1,(0,-1,0),1,.012))
    for t,l,r in ((.42,.040,.017),(.53,.050,.021),(.655,.066,.027),(.80,.048,.023),(.91,.032,.017)): U.append(tooth(H,arc_u,UZ,t,l*(1+rng.uniform(-.06,.06)),r,-1,(0,-1,0),.62 if 0 else .6))
    for t,l,r in ((.05,.032,.0078),(.125,.036,.0088)): L.append(tooth(J,arc_l,LZ,t,l,r,1,(0,-1,0),1))
    L.append(tooth(J,arc_l,LZ,.215,.112,.0175,1,(0,-1,.0),1,.014))
    for t,l,r in ((.39,.034,.015),(.50,.042,.019),(.62,.050,.022),(.76,.058,.026),(.89,.034,.018)): L.append(tooth(J,arc_l,LZ,t,l,r,1,(0,-1,0),.6))
    return cat(mir(U)),cat(mir(L))
def claws():
    C=[]
    for P,sc,l in ((FP,1.12,.085),(HP,1.0,.066)):
        for i in range(4):
            q=toe(P,i,sc);d=q[2]-q[1];d=np.array([d[0]*.5,.9,-.05])
            C.append(loft(curve(q[2]+[0,.004,.008],d,l,(0,0,-1),14),.0145*sc*prof(14,.7),16,.72))
    C.append(loft(curve((.170,.513,.163),(-.05,.7,-.7),.042,(0,-.6,-.4),12),.0095*prof(12),12,.75))
    return cat(mir(C))
def thorns():
    C=[]; spine=np.array([(.80,1.285),(.62,1.262),(.40,1.352),(.12,1.24),(-.25,1.158),(-.60,1.150)])
    f=np.array([.74,.62,.50,.375,.25,.125,.0,-.125,-.25,-.37]);L=np.array([.075,.11,.15,.17,.16,.14,.115,.09,.07,.05])
    zz=np.interp(f,spine[::-1,0],spine[::-1,1])
    for a,z,l in zip(f,zz,L): C.append(loft(curve((0,a,z-.030),(0,-.45,1),l+.03,(0,-1,-.1),16),(.013+.075*l)*prof(16,.8),20,.55,up=(1,0,0) if 0 else (0,1,0),ridge=.05))
    E=[loft(curve((.243,.350,.700),(.60,-1,.25),.135,(0,-.2,1),14),.021*prof(14,.8),16,.8,ridge=.05)]
    return cat(C+mir(E))
def eyes(n=48):
    """sphere with +corneal bulge; returned per side with local axis for shader coords"""
    ea=RH@eye_axis(); ce=H(EYE); r=EYE_R*S*.985
    th=np.linspace(0,np.pi,n//2+1);ph=np.linspace(0,2*np.pi,n,endpoint=False)
    s=np.cross(ea,[0,0,1]);s/=np.linalg.norm(s);u=np.cross(s,ea);V=[];g=[]
    for t in th[1:-1]:
        rr=r*(1+.05*np.exp(-(t/.36)**4))
        for p in ph: V.append(ce+rr*(ea*np.cos(t)+np.sin(t)*(s*np.cos(p)+u*np.sin(p))));g.append((np.sin(t)*np.cos(p),np.sin(t)*np.sin(p),np.cos(t)))
    F=[(i*n+j,(i+1)*n+j,(i+1)*n+(j+1)%n,i*n+(j+1)%n) for i in range(n//2-2) for j in range(n)]
    for b,rev in ((0,0),((n//2-2)*n,1)):
        for j in range(n//2-1):
            q=(b+j,b+j+1,b+n-j-2,b+n-j-1);F.append(q[::-1] if rev else q)
    return np.array(V),np.array(F),np.array(g)
