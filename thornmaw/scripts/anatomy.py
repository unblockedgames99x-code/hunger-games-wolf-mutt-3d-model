"""THORNMAW - original creature. Implicit-surface anatomy -> symmetric all-quad mesh.
Coords: x lateral, f forward, z up (metres). Blender y = -f."""
import numpy as np, sys
from math import cos, sin, radians
S=.50; O=np.array([0,1.10,1.17]); PITCH=radians(-7); HINGE=np.array([0,-.06,-.10]); JAW=radians(-17)
def rot(a):  # rotation in f-z plane, +a raises nose
    return np.array([[1,0,0],[0,cos(a),-sin(a)],[0,sin(a),cos(a)]])
RH=rot(PITCH); RJ=rot(JAW)
def H(p): return O+S*(RH@np.asarray(p,float))
def Hinv(P): return ((P-O)@RH)/S
def J(p): return H(HINGE+RJ@(np.asarray(p,float)-HINGE))
def Jinv(P): return (Hinv(P)-HINGE)@RJ+HINGE
def lerp(a,b,t): return a+(b-a)*t
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)

class Field:
    def __init__(s,lo,hi,h,sym=True):
        s.h=h; n=np.ceil((np.array(hi)-lo)/h).astype(int)+1; s.lo=np.array(lo,float)
        if sym: s.lo[0]=-h/2
        s.ax=[(s.lo[i]+h*np.arange(n[i])).astype(np.float32) for i in range(3)]
        s.sym=sym; s.d=np.full(n,.3,np.float32)
    def new(s):
        o=object.__new__(Field); o.__dict__.update(s.__dict__); o.d=np.full_like(s.d,.3); return o
    def box(s,lo,hi):
        sl=tuple(slice(max(0,int((lo[i]-s.lo[i])/s.h)),max(0,min(len(s.ax[i]),int((hi[i]-s.lo[i])/s.h)+2))) for i in range(3))
        x,f,z=s.ax[0][sl[0]],s.ax[1][sl[1]],s.ax[2][sl[2]]
        if s.sym: x=np.sqrt(x*x+3.6e-5).astype(np.float32)
        return sl,x[:,None,None],f[None,:,None],z[None,None,:]
    def add(s,fn,lo,hi,k,op='u'):
        m=k+.02; sl,x,f,z=s.box(np.array(lo)-m,np.array(hi)+m)
        if min(s.d[sl].shape)==0: return
        d=fn(x,f,z).astype(np.float32); a=s.d[sl]
        if op=='s': d=-d; a=-a; d,a=d,a   # subtract: max(a,-d) = -min(-a,d)
        if op=='s': d=-d
        hh=np.clip(.5+.5*(a-d)/k,0,1); r=a+(d-a)*hh-k*hh*(1-hh)
        s.d[sl]=-r if op=='s' else r
    def cap(s,a,b,r1,r2,k=.03,op='u'):
        a=np.asarray(a,float);b=np.asarray(b,float);v=b-a;L=v@v;R=max(r1,r2)
        def fn(x,f,z):
            X,F,Z=x-a[0],f-a[1],z-a[2]; t=np.clip((X*v[0]+F*v[1]+Z*v[2])/L,0,1)
            return np.sqrt((X-t*v[0])**2+(F-t*v[1])**2+(Z-t*v[2])**2)-(r1+(r2-r1)*t)
        s.add(fn,np.minimum(a,b)-R,np.maximum(a,b)+R,k,op)
    def chain(s,P,R,k=.03,op='u'):
        for i in range(len(P)-1): s.cap(P[i],P[i+1],R[i],R[i+1],k,op)
    def ell(s,c,r,k=.03,op='u',M=None):
        c=np.asarray(c,float);r=np.asarray(r,float);M=np.eye(3) if M is None else M
        ext=np.sqrt(((M*r)**2).sum(1))
        def fn(x,f,z):
            X,F,Z=x-c[0],f-c[1],z-c[2]
            u=[(X*M[0,i]+F*M[1,i]+Z*M[2,i])/r[i] for i in range(3)]
            q=np.sqrt(u[0]**2+u[1]**2+u[2]**2); g=np.sqrt(sum((u[i]/r[i])**2 for i in range(3)))+1e-6
            return q*(q-1)/g
        s.add(fn,c-ext,c+ext,k,op)
    def merge(s,o,k):
        a,d=s.d,o.d
        for i in range(a.shape[0]):
            hh=np.clip(.5+.5*(a[i]-d[i])/k,0,1); a[i]=a[i]+(d[i]-a[i])*hh-k*hh*(1-hh)
    def mesh(s):
        d=s.d; I=d<0; n=np.array(d.shape); cnt=None
        act=np.zeros(n-1,np.int8)
        for i in (0,1):
            for j in (0,1):
                for k in (0,1): act+=I[i:n[0]-1+i,j:n[1]-1+j,k:n[2]-1+k]
        c=np.argwhere((act>0)&(act<8)); idx=np.full(n-1,-1,np.int32); idx[tuple(c.T)]=np.arange(len(c))
        acc=np.zeros((len(c),3));w=np.zeros(len(c))
        for ax in range(3):
            o1,o2=[a for a in range(3) if a!=ax]
            for u in (0,1):
                for v in (0,1):
                    p=c.copy();p[:,o1]+=u;p[:,o2]+=v;q=p.copy();q[:,ax]+=1
                    a=d[tuple(p.T)].astype(float);b=d[tuple(q.T)].astype(float);m=(a<0)!=(b<0)
                    t=np.where(m,a/np.where(m,a-b,1),0);P=p.astype(float);P[:,ax]+=t
                    acc[m]+=P[m];w[m]+=1
        V=s.lo+s.h*acc/w[:,None]; F=[]
        for ax in range(3):
            o1,o2=(ax+1)%3,(ax+2)%3
            A=np.take(I,range(n[ax]-1),ax);B=np.take(I,range(1,n[ax]),ax)
            e=np.argwhere(A!=B); e=e[(e[:,o1]>0)&(e[:,o2]>0)&(e[:,o1]<n[o1]-1)&(e[:,o2]<n[o2]-1)]
            fl=A[tuple(e.T)]; q=[]
            for u,v in ((1,1),(0,1),(0,0),(1,0)):
                p=e.copy();p[:,o1]-=u;p[:,o2]-=v;q.append(idx[tuple(p.T)])
            q=np.stack(q,1); q[~fl]=q[~fl][:,::-1]; F.append(q)
        F=np.concatenate(F)
        if s.sym:
            # drop faces lying across the mirror plane, then mirror + weld column 0
            mid=c[:,0]==0; V[mid,0]=0
            F=F[~mid[F].all(1)]
            new=np.arange(len(V)); new[~mid]=len(V)+np.arange((~mid).sum())
            V2=V[~mid]*[-1,1,1]; V=np.concatenate([V,V2]); F=np.concatenate([F,new[F][:,::-1]])
        used=np.unique(F); m=np.zeros(len(V),int); m[used]=np.arange(len(used))
        return V[used],m[F]

# ---------- shared landmarks ----------
EYE=np.array([.118,.175,.062]); EYE_R=.043
def eye_axis(): v=np.array([.50,.84,.05]); return v/np.linalg.norm(v)
def lip_u(f): return np.interp(f,[-.3,.02,.10,.18,.30,.42,.50,.56,.65],[-.9,-.5,-.17,-.122,-.090,-.054,-.043,-.066,-.075])
def arc_u(t): # t 0 front midline ->1 back; dental arch, head space
    return np.array([np.interp(t,[0,.12,.2,.3,.6,1],[0,.036,.058,.066,.088,.118]),np.interp(t,[0,.12,.2,.3,.6,1],[.578,.572,.545,.50,.36,.19]),0])
def arc_l(t):
    return np.array([np.interp(t,[0,.12,.2,.3,.6,1],[0,.030,.046,.053,.078,.106]),np.interp(t,[0,.12,.2,.3,.6,1],[.525,.52,.498,.455,.33,.17]),0])
UZ=lambda t: np.interp(t,[0,.2,.5,1],[-.075,-.072,-.095,-.118])
LZ=lambda t: np.interp(t,[0,.2,.5,1],[-.128,-.128,-.132,-.128])
TOES=[(-.074,.0),(-.026,.035),(.026,.035),(.074,.0)]
FP=np.array([.225,.56,0]); HP=np.array([.20,-.74,0])
def toe(P,i,sc): # knuckle chain for toe i
    dx,df=TOES[i]; dx*=sc
    return [P+[dx*.62,.02,.085*sc],P+[dx*1.0,(.095+df)*sc,.082*sc],P+[dx*1.12,(.148+df)*sc,.036*sc]]
TAIL=[(0,-.82,1.0),(0,-.98,.95),(0,-1.12,.82),(0,-1.22,.66),(0,-1.31,.52),(0,-1.42,.43)]
TAILR=[.075,.06,.05,.041,.031,.015]

def build(h):
    B=Field((0,-1.5,-.02),(.44,1.52,1.52),h)
    # --- torso
    B.ell((0,.33,.93),(.235,.42,.285),.05); B.ell((0,.52,.86),(.17,.22,.23),.06)
    B.ell((0,-.12,.94),(.185,.40,.195),.09); B.ell((0,-.55,.96),(.165,.30,.185),.08)
    B.chain([(0,.62,1.17),(0,.40,1.27),(0,.12,1.17),(0,-.25,1.09),(0,-.60,1.08),(0,-.84,1.0)],[.09,.085,.075,.07,.075,.065],.07)
    # longissimus either side of spine, latissimus, obliques
    B.chain([(.07,.25,1.17),(.075,-.15,1.075),(.08,-.55,1.07)],[.05,.055,.055],.03)
    B.chain([(.17,.28,.92),(.16,.02,1.0),(.09,-.22,1.07)],[.085,.07,.04],.035)
    B.chain([(.13,-.02,.79),(.14,-.28,.88),(.12,-.45,.95)],[.06,.06,.05],.04)
    # pectorals, sternum
    B.ell((.085,.68,.88),(.10,.13,.15),.035); B.chain([(.06,.62,.76),(.17,.52,.72)],[.075,.06],.035)
    B.chain([(0,.62,.74),(0,.10,.715),(0,-.30,.80)],[.05,.05,.03],.08)
    # --- neck: deep, sloping forward & down
    B.chain([(0,.50,1.05),(0,.78,1.12),(0,1.0,1.16)],[.22,.165,.125],.07)
    B.chain([(.10,.55,1.20),(.085,.80,1.23),(.055,1.0,1.255)],[.075,.065,.05],.03)       # splenius/trapezius
    B.chain([(.11,.66,.93),(.125,.82,1.05),(.105,.99,1.12)],[.07,.055,.048],.025)          # sternocephalicus
    B.chain([(0,.72,.88),(0,.90,.99),(0,1.02,1.05)],[.07,.055,.05],.03)                   # throat
    # --- shoulder
    B.chain([(.13,.40,1.25),(.205,.50,1.02)],[.040,.055],.05)                               # scapular spine
    B.ell((.175,.40,1.06),(.075,.14,.17),.04); B.ell((.165,.58,1.07),(.065,.095,.16),.04) # infra/supraspinatus
    B.ell((.225,.60,.90),(.062,.10,.14),.045)                                             # deltoid
    B.ell((.215,.39,.83),(.066,.13,.16),.045)                                             # triceps long
    B.cap((.235,.47,.86),(.225,.36,.70),.058,.044,.03)                                     # triceps lateral
    B.chain([(.21,.62,.86),(.215,.47,.69)],[.08,.06],.03)
    B.cap((.225,.37,.70),(.222,.335,.735),.042,.030,.02)                                   # olecranon
    # --- foreleg
    E=(.22,.44,.68);W=(.225,.49,.30)
    B.cap(E,W,.076,.049,.04); B.cap((.248,.50,.655),(.237,.51,.40),.052,.030,.025)        # extensors
    B.cap((.20,.405,.63),(.215,.445,.36),.052,.026,.025); B.cap((.262,.43,.62),(.253,.455,.40),.038,.020,.018)
    B.ell((.225,.49,.295),(.056,.055,.05),.03); B.ell((.225,.440,.295),(.026,.022,.032),.025) # carpus + pisiform
    B.cap(W,FP+[0,.0,.11],.047,.053,.03)
    for dx in (-.02,.02): B.cap((.225+dx,.525,.27),FP+[dx*1.4,.03,.10],.014,.018,.010)     # metacarpal tendons
    B.chain([(.180,.47,.21),(.170,.508,.168)],[.015,.013],.015)                              # dewclaw
    # --- hindleg
    HIP=(.13,-.58,.96);K=(.215,-.40,.60);HK=(.19,-.885,.375)
    B.cap(HIP,K,.145,.085,.06); B.chain([(.12,-.80,.99),(.165,-.72,.82),(.205,-.60,.66),(.215,-.50,.56)],[.085,.105,.082,.045],.06)
    B.chain([(.10,-.82,.93),(.13,-.78,.78),(.175,-.70,.62)],[.07,.075,.035],.05)  # biceps femoris / semitendinosus
    B.ell((.172,-.49,.79),(.085,.115,.20),.045); B.ell((.13,-.72,.99),(.085,.15,.09),.06)     # vastus / glute
    B.cap((.15,-.46,1.0),(.16,-.42,.90),.045,.06,.03)                                       # tensor fasciae
    B.ell((.222,-.365,.605),(.045,.043,.055),.02)                                          # patella
    B.cap(K,HK,.078,.040,.045); B.cap((.215,-.55,.58),(.195,-.79,.44),.068,.026,.035)       # gastrocnemius
    B.cap((.235,-.46,.55),(.205,-.74,.42),.036,.022,.015)                                   # tibialis
    B.chain([(.18,-.66,.60),(.187,-.84,.46),(.19,-.92,.40)],[.035,.018,.026],.03)            # achilles
    B.cap((.19,-.918,.402),HK,.028,.038,.03)
    B.cap(HK,HP+[0,-.01,.10],.041,.047,.03)
    for dx in (-.018,.018): B.cap((.19+dx,-.86,.33),HP+[dx*1.4,.02,.10],.013,.017,.010)
    # --- paws
    for P,sc in ((FP,1.12),(HP,1.0)):
        B.ell(P+[0,.02,.075*sc],(.075*sc,.085*sc,.048*sc),.022)
        B.ell(P+[0,-.005,.030],(.052*sc,.055*sc,.034),.012)                                # metacarpal pad
        for i in range(4):
            q=toe(P,i,sc); B.chain(q,[.030*sc,.034*sc,.025*sc],.008)
            B.ell(q[1]*[1,1,0]+q[2]*0+[0,.022,.026],(.023*sc,.034*sc,.024),.006)             # digital pad
    # --- tail
    B.chain([(0,-.70,1.03)]+TAIL,[.08]+TAILR,.03)
    # --- ribs & flank relief
    sl,x,f,z=B.box((.05,-.25,.66),(.40,.50,1.12))
    m=ss(-.22,-.05,f)*(1-ss(.22,.42,f))*ss(.70,.80,z)*(1-ss(.98,1.10,z))
    B.d[sl]+=(.0042*m*np.cos(2*np.pi*(f+.38*(z-.9)+.5*(z-.9)**2)/.066)).astype(np.float32)
    head(B); return B

def head(B):
    k=S; U=B.new(); L=B.new()
    def c(F,T,P,R,kk=.05,op='u'): F.chain([T(p) for p in P],[r*S for r in R],kk*S,op)
    def e(F,T,p,r,kk=.05,op='u',yaw=0,ang=0,roll=0):
        M=RH@(RJ if T is J else np.eye(3))@rot(radians(ang))
        a=radians(yaw);M=M@np.array([[cos(a),sin(a),0],[-sin(a),cos(a),0],[0,0,1]])
        a=radians(roll);M=M@np.array([[cos(a),0,sin(a)],[0,1,0],[-sin(a),0,cos(a)]])
        F.ell(T(p),np.array(r)*S,kk*S,op,M)
    # cranium
    e(U,H,(0,-.07,.045),(.185,.25,.165)); c(U,H,[(0,-.31,.11),(0,-.10,.205),(0,.10,.17)],[.05,.035,.04],.07)
    e(U,H,(.125,-.08,.09),(.095,.17,.105),.035)                                   # temporalis
    c(U,H,[(.205,-.10,-.03),(.208,.03,-.035),(.150,.17,-.025),(.10,.27,-.03)],[.035,.038,.034,.030],.03)  # zygomatic
    e(U,H,(.165,-.06,-.10),(.075,.13,.12),.04)                                    # masseter
    # muzzle
    c(U,H,[(0,.10,.03),(0,.33,-.005),(0,.52,-.025)],[.142,.112,.086],.06)
    c(U,H,[(0,.10,.125),(0,.28,.066),(0,.56,.018)],[.055,.046,.044],.05)            # nasal bridge
    e(U,H,(.058,.50,-.058),(.050,.095,.058),.03,yaw=6); e(U,H,(.094,.31,-.075),(.046,.16,.062),.035,yaw=10)
    # brows: angry inward slope, heavy overhang
    c(U,H,[(.040,.225,.105),(.095,.215,.128),(.160,.150,.140),(.190,.07,.115)],[.024,.034,.036,.024],.05)
    c(U,H,[(.022,.20,.135),(.028,.10,.185)],[.018,.022],.02)
    # snarl folds
    for i,f0 in enumerate([.505,.455,.402,.347,.292]):
        g=.0085+.0045*np.sin(np.pi*(i+.7)/5)
        w=np.interp(f0,[.29,.50],[.118,.092]); zc=np.interp(f0,[.29,.50],[.002,-.024]); zt=np.interp(f0,[.29,.50],[.108,.060])
        c(U,H,[(.012,f0+.030,zt),(w*.62,f0+.014,lerp(zc,zt,.80)),(w*.97,f0-.012,lerp(zc,zt,.28)),(w*1.04,f0-.040,zc-.022)],[g*.7,g,g,g*.4],.012)
    c(U,H,[(.075,.265,.020),(.128,.215,-.022),(.178,.12,-.012)],[.012,.015,.010],.014)  # infraorbital fold
    # ears: tall, back-swept, scooped
    ax=np.array([.135,-.17,.36]);
    c(U,H,[(.125,-.15,.12),(.165,-.18,.24),(.205,-.225,.37),(.232,-.275,.50)],[.070,.066,.042,.006],.035)
    c(U,H,[(.150,-.050,.13),(.190,-.105,.25),(.220,-.182,.37),(.234,-.250,.445)],[.040,.048,.028,.003],.016,'s')
    c(U,H,[(.118,-.06,.13),(.128,-.09,.19)],[.022,.012],.02)                       # tragus
    # sockets
    ea=eye_axis(); 
    c(U,H,[EYE+ea*.03,EYE+ea*.10],[.044,.060],.018,'s')
    # upper mouth cut following lip line
    def cut(x,f,z):
        q=(np.stack(np.broadcast_arrays(x,f,z),-1)-O)@RH/S
        return ((q[...,2]-lip_u(q[...,1]))*S*.75)
    U.add(cut,H((0,-.05,-.5)),H((.3,.75,.0)),.012*S,'s')
    # palate + upper gums with a root bulge per tooth
    c(U,H,[(0,.50,-.085),(0,.30,-.105),(0,.05,-.13)],[.040,.052,.062],.012,'s')
    for a,b in zip(np.linspace(0,.95,14)[:-1],np.linspace(0,.95,14)[1:]):
        c(U,H,[arc_u(a)*[.94,.985,1]+[0,0,UZ(a)+.012],arc_u(b)*[.94,.985,1]+[0,0,UZ(b)+.012]],[.013]*2,.010)
    # lower jaw
    c(L,J,[(.150,-.07,-.12),(.128,.10,-.172),(.088,.30,-.180),(.045,.475,-.165)],[.050,.042,.036,.033],.03)
    e(L,J,(0,.485,-.168),(.060,.050,.036),.03); e(L,J,(0,.24,-.198),(.105,.30,.026),.03)
    c(L,J,[(.034,.505,-.180),(.070,.40,-.178)],[.018,.014],.02)
    c(L,J,[(0,.42,-.142),(0,.10,-.135)],[.034,.062],.014,'s')
    for a,b in zip(np.linspace(0,.95,14)[:-1],np.linspace(0,.95,14)[1:]):
        c(L,J,[arc_l(a)*[.96,.985,1]+[0,0,LZ(a)-.010],arc_l(b)*[.96,.985,1]+[0,0,LZ(b)-.010]],[.014]*2,.012)
    # lower lip roll with dark crenulated edge
    pts=[(0,.541,-.146),(.045,.522,-.150),(.074,.44,-.156),(.098,.31,-.150),(.128,.16,-.135)]
    c(L,J,pts,[.016]*5,.014)
    U.merge(L,.012*S)
    c(U,H,[(.158,.115,-.085),(.150,.045,-.150),(.142,.085,-.225)],[.040,.046,.034],.035)      # commissure
    c(U,H,[(0,-.16,-.17),(0,.06,-.235)],[.10,.060],.06)                                      # throat
    c(U,H,[(0,.20,-.165),(0,.02,-.150),(0,-.10,-.15)],[.055,.060,.035],.02,'s')              # gullet
    B.merge(U,.045)
    B.cap(H((.029,.56,.002)),H((.030,.70,.002)),.021*S,.021*S,.004,'s')   # nostril depth
    # eyelids after everything, and clean ball seat
    ce=H(EYE); M=RH; ea=RH@eye_axis(); 
    side=RH@np.array([.84,-.50,.0])/np.linalg.norm([.84,.5]); up=np.cross(side,ea); up*=np.sign(up[2])
    tl=radians(17); s2=side*cos(tl)+up*sin(tl); u2=up*cos(tl)-side*sin(tl)
    def lid(x,f,z):
        X,F,Z=x-ce[0],f-ce[1],z-ce[2]; q=np.sqrt(X*X+F*F+Z*Z)
        a=X*s2[0]+F*s2[1]+Z*s2[2]; b=X*u2[0]+F*u2[1]+Z*u2[2]; c_=X*ea[0]+F*ea[1]+Z*ea[2]
        r=.058*S; R=.046*S; oU,oL=.026*S,.030*S     # almond = two offset circles
        al=np.maximum(np.sqrt(a*a+(b+oU)**2)-R*.98,np.sqrt(a*a+(b-oL)**2)-R)
        al=np.where(c_>0,al,.02)
        return np.maximum(q-r,-al)
    B.add(lid,ce-.058*S,ce+.058*S,.014*S)
    B.ell(ce,[EYE_R*S*1.01]*3,.002,'s')

def nose(h=.0009):
    lo,hi=H((0,.50,-.08)),H((.09,.70,.10)); N=Field((0,lo[1]-.03,lo[2]-.03),(.06,hi[1]+.02,hi[2]+.02),h)
    e=lambda p,r,kk,op='u',yaw=0:N.ell(H(p),np.array(r)*S,kk*S,op,RH@np.array([[cos(yaw),sin(yaw),0],[-sin(yaw),cos(yaw),0],[0,0,1]]))
    e((0,.578,.006),(.056,.056,.050),.02); e((.031,.588,.000),(.036,.040,.038),.018); e((0,.600,-.028),(.022,.024,.030),.02)
    e((.029,.628,.002),(.0150,.034,.0145),.010,'s',.25); N.chain([H((.034,.622,-.004)),H((.054,.606,-.010)),H((.068,.580,-.004))],[.0075*S,.006*S,.004*S],.006*S,'s')
    N.chain([H((0,.640,.018)),H((0,.632,-.030)),H((0,.615,-.060))],[.0035*S]*3,.006*S,'s')
    return N
def tongue(h=.0015):
    N=Field((0,1.0,.85),(.07,1.42,1.2),h)
    P=[(0,.02,-.150),(0,.18,-.128),(0,.32,-.118),(0,.42,-.128),(0,.475,-.138)];W=[.055,.056,.052,.044,.028]
    for a,b in zip(P[:-1],P[1:]):
        for t in np.linspace(0,1,5):
            p=lerp(np.array(a),np.array(b),t); w=lerp(W[P.index(a)],W[P.index(b)],t)
            N.ell(J(p),np.array([w,.045,.017])*S,.02*S,'u',RH@RJ)
    N.chain([J((0,.04,-.128)),J((0,.30,-.098)),J((0,.45,-.121))],[.004*S]*3,.010*S,'s'); return N

if __name__=='__main__':
    import time;t=time.time();h=float(sys.argv[1]);out=sys.argv[2]
    V,F=build(h).mesh();print('body',len(V),len(F),time.time()-t)
    a,b=nose().mesh();c,d=tongue().mesh()
    np.savez(out,V=V,F=F,NV=a,NF=b,TV=c,TF=d)
