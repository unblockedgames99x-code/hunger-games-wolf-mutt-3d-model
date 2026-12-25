"""Colour pattern, region masks and anatomical fur groom."""
import numpy as np
from scipy.spatial import cKDTree
from anatomy import *
def noise(P,s,seed=0,oct=3):
    rng=np.random.default_rng(seed);o=np.zeros(len(P))
    for k in range(oct):
        for _ in range(5):
            d=rng.normal(size=3);d/=np.linalg.norm(d);o+=np.sin(P@d*s*2**k*rng.uniform(.7,1.4)+rng.uniform(0,6.3)+1.3*np.sin(P@np.roll(d,1)*s*2**k))*.5**k/3
    return o
A=lambda *p:[np.array(q,float) for q in p]
CH=[A(H((0,.62,0)),H((0,.3,.05)),H((0,-.1,.15)),(0,.80,1.22),(0,.45,1.30),(0,0,1.18),(0,-.5,1.12),(0,-.8,1.03))+A(*TAIL[1:]),
 A(H((.09,.55,-.03)),H((.14,.25,-.03)),H((.2,0,-.05)),(.13,.80,1.08),(.20,.52,1.0),(.22,.22,.92),(.18,-.2,.92),(.16,-.5,.92)),
 A(J((0,.52,-.19)),J((0,.2,-.22)),(0,.92,.98),(0,.70,.80),(0,.40,.66),(0,0,.70),(0,-.40,.78)),
 A((.20,.55,.95),(.23,.45,.70),(.225,.49,.30),(.225,.56,.11),(.225,.70,.05)),
 A((.17,-.55,.9),(.215,-.45,.60),(.20,-.82,.40),(.20,-.75,.12),(.20,-.62,.05)),
 A(H((.13,-.16,.15)),H((.17,-.18,.27)),H((.235,-.27,.50)))]
def flow(P):
    Q=P*1.;sg=np.where(P[:,0]<0,-1,1);Q[:,0]=abs(Q[:,0]);W=np.zeros(len(P));D=np.zeros_like(P)
    for ch in CH:
        for a,b in zip(ch[:-1],ch[1:]):
            v=b-a;t=np.clip(((Q-a)@v)/(v@v),0,1);d2=((Q-a-t[:,None]*v)**2).sum(1)+1e-5
            w=d2**-2.5;D+=w[:,None]*v/np.linalg.norm(v)
    D/=np.linalg.norm(D,axis=1)[:,None]+1e-12;D[:,0]*=sg;return D
def masks(P,N):
    Q=P*1.;Q[:,0]=abs(Q[:,0]);h=Hinv(Q);j=Jinv(Q);hd=ss(-.45,-.25,h[:,1])
    f=h[:,1];x=h[:,0];wu=np.interp(f,[-.1,.1,.2,.36,.5,.56,.6],[.10,.115,.122,.096,.074,.055,.0])
    wl=np.interp(j[:,1],[-.1,.1,.2,.33,.45,.5,.535],[.10,.105,.112,.086,.062,.05,.0])
    lu=lip_u(f)
    inU=(h[:,2]<lu+.012)&(x<wu+.004); inL=(j[:,2]>-.165)&(x<wl+.004)
    mouth=((f>-.2)&(f<.575)&inU&inL).astype(float)
    # throat pocket
    lipU=(1-ss(.012,.030,h[:,2]-lu))*(f>.10); lipL=ss(-.180,-.158,j[:,2])*(j[:,1]>.05)*(j[:,2]<-.05)
    lip=np.clip(np.maximum(lipU*(j[:,2]>-.19),lipL*(h[:,2]<lu+.05)),0,1)*(f>.06)*(f<.66)*(1-mouth)
    ed=np.linalg.norm(h-EYE,axis=1);lid=1-ss(.050,.064,ed)
    nose=1-ss(.055,.085,np.linalg.norm((h-[0,.60,.0])*[1,1,1],axis=1))
    et=np.clip((h[:,2]-.14)/.34,0,1);ax=np.array([.125,-.15,.12])+et[:,None]*np.array([.107,-.125,.38])
    Nh=N.copy();Nh[:,0]*=np.where(P[:,0]<0,-1,1);Nh=Nh@RH
    ear=ss(.155,.20,h[:,2])*ss(.085,.12,x)*(f<.03);inner=ear*ss(.15,.45,Nh[:,1])*(h[:,1]>ax[:,1]-.03)
    pad=ss(-.35,-.65,N[:,2])*(P[:,2]<.06)
    return dict(h=h,j=j,mouth=mouth,lip=lip,lid=lid,nose=nose,ear=ear,inner=inner,pad=pad,ed=ed)
mix=lambda a,b,t:a+(b-a)*np.clip(t,0,1)[:,None]
def pattern(P,N,m=None):
    m=m or masks(P,N);h=m['h'];x,f,z=abs(P[:,0]),P[:,1],P[:,2];n=noise(P,7,1);n2=noise(P,24,2)
    K=np.array([.020,.019,.021]);BR=np.array([.060,.040,.027]);CHR=np.array([.050,.048,.050]);RU=np.array([.120,.052,.024]);AS=np.array([.30,.285,.26]);BO=np.array([.40,.365,.30])
    top=np.interp(f,[-1.4,-.85,-.5,0,.4,.8,1.1],[.5,1.02,1.12,1.18,1.33,1.24,1.25])
    c=mix(np.tile(CHR,(len(P),1)),BR,ss(-.3,.7,n+.4*n2))
    c=mix(c,K,ss(.42,.06,top-z+.10*n)*.95)                       # saddle
    c=mix(c,RU,ss(.86,.70,z+.05*n)*ss(.60,.68,z)*ss(.21,.12,x)*.8) # belly
    # broken diagonal flank bars - unique marking
    bar=np.sin((f*1.0+z*.45)*30+1.6*n)*ss(-.75,-.45,f)*ss(.35,.12,f)*ss(.70,.82,z)*ss(1.20,1.06,z)
    c=mix(c,AS*.55,ss(.45,.95,bar+.18*n2)*.75)
    c=mix(c,K,ss(.60,.32,z+.05*n)*.80)                           # dark stockings
    H1=ss(-.05,.12,h[:,1])
    mask=H1*ss(.02,.15,h[:,1])*ss(-.32,-.2,h[:,2])*(1-ss(.10,.15,h[:,2]+.02*n2))
    c=mix(c,BO,mask*(.86+.14*n2))
    c=mix(c,K,ss(.115,.070,m['ed']-.02*ss(.175,.10,h[:,1]))*.95)  # eye patch
    tear=np.abs(h[:,0]-.10+.05*ss(.2,.45,h[:,1]))
    c=mix(c,K,ss(.024,.008,tear)*ss(.18,.24,h[:,1])*ss(.46,.36,h[:,1])*ss(-.07,-.03,h[:,2])*.75)
    c=mix(c,K,ss(.050,.015,h[:,0])*ss(.12,.3,h[:,1])*ss(0,.03,h[:,2])*.75)  # bridge stripe
    c=mix(c,K,np.maximum(m['ear']*.8,np.maximum(m['lip'],m['nose'])))
    return c*(1+.22*n2)[:,None]
def groom(V,F,n_body=520000,seed=7):
    rng=np.random.default_rng(seed);T=np.concatenate([F[:,[0,1,2]],F[:,[0,2,3]]])
    a,b,c=V[T[:,0]],V[T[:,1]],V[T[:,2]];cr=np.cross(b-a,c-a);ar=np.linalg.norm(cr,axis=1)/2
    P0=(a+b+c)/3;N0=cr/(2*ar[:,None]+1e-15);m0=masks(P0,N0);hd=ss(-.25,.05,m0['h'][:,1])
    den=1+2.2*hd+1.5*m0['ear']
    top=np.interp(P0[:,1],[-.85,-.5,0,.4,.8,1.02],[1.02,1.12,1.18,1.33,1.24,1.27])
    crest=ss(.075,.02,abs(P0[:,0]))*ss(.12,.05,top-P0[:,2])*ss(-.75,-.5,P0[:,1])*ss(1.02,.90,P0[:,1]);den+=5*crest
    bare=np.clip(m0['mouth']+m0['lip']*1.2+m0['lid']*1.1+m0['nose']*1.1+m0['inner']*.75+m0['pad'],0,1)
    w=ar*den*(1-bare);i=rng.choice(len(T),n_body,p=w/w.sum())
    r1=np.sqrt(rng.random(n_body));r2=rng.random(n_body)
    P=a[i]*(1-r1)[:,None]+b[i]*(r1*(1-r2))[:,None]+c[i]*(r1*r2)[:,None]
    # smooth normals
    VN=np.zeros_like(V);[np.add.at(VN,T[:,k],cr) for k in range(3)];VN/=np.linalg.norm(VN,axis=1)[:,None]+1e-15
    N=VN[T[i,0]]*(1-r1)[:,None]+VN[T[i,1]]*(r1*(1-r2))[:,None]+VN[T[i,2]]*(r1*r2)[:,None];N/=np.linalg.norm(N,axis=1)[:,None]
    m=masks(P,N);h=m['h'];D=flow(P);x,f,z=abs(P[:,0]),P[:,1],P[:,2];crest=crest[i]
    n=noise(P,16,5);D+=.22*np.stack([noise(P,13,k) for k in (11,12,13)],1)+rng.normal(0,.10,P.shape)
    D-=N*(D*N).sum(1)[:,None];D/=np.linalg.norm(D,axis=1)[:,None]+1e-9
    L=np.full(n_body,.030)
    ruff=ss(1.06,.88,f)*ss(.42,.66,f)*ss(.66,.82,z);L+=.034*ruff
    L+=.018*ss(.80,.72,z)*ss(.6,.66,z)*(x<.17)                              # belly fringe
    L=np.where(f<-.86,np.where(z>.45-.1,.045+.045*ss(-.9,-1.15,f),L),L) if 0 else L
    tail=ss(-.88,-1.0,f)*(x<.10)*(z>.38);tail*=1-ss(.09,.12,x);L+=.050*tail
    L=mix(L[:,None],np.array([.017]),ss(.66,.50,z)*(1-tail))[:,0]
    L=mix(L[:,None],np.array([.009]),ss(.16,.09,z))[:,0]
    L+=.012*ss(.36,.60,z)*ss(-.80,-.84,f)*ss(.62,.55,z)*(1-tail)*(x>.1)      # hock feathering
    hh=ss(-.30,.10,h[:,1]);L=mix(L[:,None],np.array([.013]),hh)[:,0]
    L=mix(L[:,None],np.array([.0065]),ss(.16,.32,h[:,1]))[:,0]
    L=np.where((h[:,2]<-.02)&(h[:,1]<.10)&(h[:,1]>-.35),np.maximum(L,.034*ss(.12,-.12,h[:,1])),L)  # cheek ruff
    L=mix(L[:,None],np.array([.011]),m['ear'])[:,0]
    L=np.where(m['ed']<.10,np.minimum(L,.0045),L)
    L+=crest*(.045+.060*ss(-.6,.35,f)*ss(1.0,.7,f))
    L*=rng.uniform(.62,1.18,n_body)*(1+.18*n)
    lift=.30+.10*rng.random(n_body)+.95*crest+.18*ruff;lift=np.where(h[:,1]>.1,.24,lift)
    t=np.array([0,.22,.48,.75,1.])
    pts=np.zeros((n_body,5,3),np.float32);up=np.array([0,0,1.])
    g=(.05+.25*ruff+.35*tail)*(1-crest)
    side=np.cross(N,D);wv=rng.normal(0,.07,n_body)
    q=P-N*.0015;pts[:,0]=q
    for k in range(1,5):
        s=(t[k]+t[k-1])/2;e=lift*(1-1.0*s*(1-.75*crest)); e=np.maximum(e,.06)
        d=D*np.cos(e)[:,None]+N*np.sin(e)[:,None]-up*(g*s)[:,None]+side*(wv*np.sin(5*s))[:,None]
        d/=np.linalg.norm(d,axis=1)[:,None];q=q+d*(L*(t[k]-t[k-1]))[:,None];pts[:,k]=q
    # clumping toward guide hairs
    gi=rng.choice(n_body,n_body//14,replace=False);_,nn=cKDTree(P[gi]).query(P,workers=-1);G=pts[gi[nn]]
    cl=np.clip(.55+.25*rng.normal(size=n_body),0,.9)*np.where(L<.010,.35,1)
    dd=np.linalg.norm(P-P[gi[nn]],axis=1);cl*=dd<L*1.2
    for k in range(1,5): pts[:,k]+=(G[:,k]-pts[:,k])*(cl*t[k]**1.6)[:,None].astype(np.float32)
    col=pattern(P,N,m)
    ash=np.array([.33,.315,.29]);col=mix(col,ash,crest*ss(-.7,-.2,f)*.85)
    tip=ss(-1.18,-1.36,f)*(z<.7);col=mix(col,ash,tip*.7)
    col*=np.exp(rng.normal(0,.28,n_body))[:,None];grey=rng.random(n_body)<.045;col[grey]=col[grey]*.4+ash*.55
    R=np.where(L<.010,.00024,np.where(L<.02,.00033,.00042))*(1+.35*crest)
    return pts,R.astype(np.float32),np.clip(col,.003,.7).astype(np.float32),L
def whiskers():
    rng=np.random.default_rng(3);o=[]
    for s in (1,-1):
        for r in range(4):
            for c_ in range(5):
                p=H((.094+.004*c_*.8,.53-.035*c_,-.072+.020*r-.006*c_));d=RH@np.array([.8,.05-.18*c_,-.25+.18*r])+rng.normal(0,.08,3);d/=np.linalg.norm(d)
                l=rng.uniform(.05,.105);t=np.linspace(0,1,5)[:,None];q=p-d*.012+d*t*l+np.array([0,-.25,-.22])*t*t*l;o.append(q*[s,1,1])
        for k in range(5):
            p=H((.075+.022*k,.215-.02*k,.155));d=RH@np.array([.35,.35,.8])+rng.normal(0,.12,3);d/=np.linalg.norm(d);t=np.linspace(0,1,5)[:,None];o.append((p-d*.01+d*t*.05+np.array([0,-.3,-.1])*t*t*.05)*[s,1,1])
    return np.array(o,np.float32)
