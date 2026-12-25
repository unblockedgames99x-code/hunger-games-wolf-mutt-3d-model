import bpy,sys,os,time,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from anatomy import *;import parts,groom
from mathutils import Vector
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Y=np.array([1,-1,1])
bpy.ops.wm.read_factory_settings(use_empty=True);sc=bpy.context.scene;sc.name='Thornmaw'
sc.unit_settings.system='METRIC'
def coll(n,p=None):
    c=bpy.data.collections.new(n);(p or sc.collection).children.link(c);return c
C0=coll('THORNMAW');CH_=coll('HIGH_Body',C0);CP=coll('HIGH_Parts',C0);CF=coll('HIGH_Fur',C0);CS=coll('STUDIO');CC=coll('CAMERAS',CS)
def mesh(n,V,F,mat,col):
    m=bpy.data.meshes.new(n);F=np.asarray(F)[:,::-1];m.vertices.add(len(V));m.vertices.foreach_set('co',(V*Y).astype(np.float32).ravel())
    m.loops.add(F.size);m.loops.foreach_set('vertex_index',F.astype(np.int32).ravel());m.polygons.add(len(F));m.polygons.foreach_set('loop_start',np.arange(len(F),dtype=np.int32)*4)
    m.update(calc_edges=True);assert not m.validate(),n;m.shade_smooth();m.materials.append(mat)
    o=bpy.data.objects.new(n,m);col.objects.link(o);return o
def attr(o,n,t,v,dom='POINT'):
    a=o.data.attributes.new(n,t,dom);a.data.foreach_set({'FLOAT':'value','FLOAT_COLOR':'color','FLOAT_VECTOR':'vector'}[t],np.asarray(v,np.float32).ravel())
rgba=lambda c:np.c_[c,np.ones(len(c))]
# ---------------- materials
class M:
    def __init__(s,n):
        s.m=bpy.data.materials.new(n);s.m.use_nodes=True;s.t=s.m.node_tree;s.b=s.t.nodes.get('Principled BSDF')
    def n(s,t,**k):
        x=s.t.nodes.new(t)
        for a,v in k.items():
            if a in x.bl_rna.properties: setattr(x,a,v)
            else: x.inputs[a.replace('_',' ')].default_value=v
        return x
    def l(s,a,b): s.t.links.new(a,b)
    def ramp(s,fac,stops):
        r=s.n('ShaderNodeValToRGB');e=r.color_ramp.elements
        while len(e)<len(stops): e.new(.5)
        for i,(p,c) in enumerate(stops): e[i].position=p;e[i].color=(*c,1) if len(c)==3 else c
        s.l(fac,r.inputs[0]);return r.outputs[0]
    def bump(s,*hs):
        prev=None
        for h,st,d in hs:
            b=s.n('ShaderNodeBump',Strength=st,Distance=d);s.l(h,b.inputs['Height'])
            if prev: s.l(prev,b.inputs['Normal'])
            prev=b.outputs[0]
        s.l(prev,s.b.inputs['Normal'])
def at(k,n): return k.n('ShaderNodeAttribute',attribute_name=n)
def mats():
    R={}
    k=M('MAT_Skin');c=at(k,'skin_col');w=at(k,'wet');k.l(c.outputs['Color'],k.b.inputs['Base Color'])
    r=k.n('ShaderNodeMapRange',To_Min=.62,To_Max=.24);k.l(w.outputs['Fac'],r.inputs[0]);k.l(r.outputs[0],k.b.inputs['Roughness'])
    k.b.inputs['Subsurface Weight'].default_value=.12;k.b.inputs['Subsurface Radius'].default_value=(.008,.003,.002);k.b.inputs['Subsurface Scale'].default_value=1
    a=k.n('ShaderNodeTexVoronoi',Scale=260);b=k.n('ShaderNodeTexNoise',Scale=60,Detail=6);o=k.n('ShaderNodeTexCoord')
    for q in(a,b):k.l(o.outputs['Object'],q.inputs['Vector'])
    k.bump((a.outputs['Distance'],.25,.0006),(b.outputs[0],.3,.0015));R['skin']=k.m
    k=M('MAT_NoseLeather');k.b.inputs['Base Color'].default_value=(.014,.012,.013,1);k.b.inputs['Roughness'].default_value=.30;k.b.inputs['Coat Weight'].default_value=.35;k.b.inputs['Coat Roughness'].default_value=.18
    a=k.n('ShaderNodeTexVoronoi',Scale=420,feature='DISTANCE_TO_EDGE');o=k.n('ShaderNodeTexCoord');k.l(o.outputs['Object'],a.inputs['Vector']);h=k.ramp(a.outputs[0],[(0,(0,0,0)),(.25,(1,1,1))]);k.bump((h,.55,.0006));R['nose']=k.m
    k=M('MAT_Tongue');n=k.n('ShaderNodeTexNoise',Scale=45,Detail=4);o=k.n('ShaderNodeTexCoord');k.l(o.outputs['Object'],n.inputs['Vector']);k.l(k.ramp(n.outputs[0],[(.3,(.16,.035,.040)),(.7,(.30,.085,.085))]),k.b.inputs['Base Color'])
    k.b.inputs['Roughness'].default_value=.28;k.b.inputs['Subsurface Weight'].default_value=.25;k.b.inputs['Subsurface Radius'].default_value=(.008,.002,.002);k.b.inputs['Subsurface Scale'].default_value=1
    v=k.n('ShaderNodeTexVoronoi',Scale=700);k.l(o.outputs['Object'],v.inputs['Vector']);k.bump((v.outputs[0],.4,.0006));R['tongue']=k.m
    k=M('MAT_Teeth');a=at(k,'along');n=k.n('ShaderNodeTexNoise',Scale=130,Detail=5);o=k.n('ShaderNodeTexCoord');k.l(o.outputs['Object'],n.inputs['Vector'])
    s=k.n('ShaderNodeMath',operation='MULTIPLY_ADD');s.inputs[1].default_value=.35;k.l(n.outputs[0],s.inputs[0]);k.l(a.outputs['Fac'],s.inputs[2])
    k.l(k.ramp(s.outputs[0],[(.17,(.13,.065,.028)),(.36,(.46,.32,.17)),(.75,(.68,.58,.42))]),k.b.inputs['Base Color']);k.b.inputs['Roughness'].default_value=.24;k.b.inputs['Coat Weight'].default_value=.4;k.b.inputs['Subsurface Weight'].default_value=.1;k.b.inputs['Subsurface Radius'].default_value=(.004,.003,.002);k.b.inputs['Subsurface Scale'].default_value=1;R['teeth']=k.m
    for nm,cols,ro in (('MAT_Claws',((.010,.009,.009),(.055,.043,.034)),.32),('MAT_ThornKeratin',((.045,.032,.024),(.25,.205,.15)),.45)):
        k=M(nm);o=k.n('ShaderNodeTexCoord');mp=k.n('ShaderNodeMapping');mp.inputs['Scale'].default_value=(1,.25,.25) if 'Claw' in nm else (1,.5,.12);n=k.n('ShaderNodeTexNoise',Scale=150,Detail=6);k.l(o.outputs['Object'],mp.inputs[0]);k.l(mp.outputs[0],n.inputs['Vector'])
        k.l(k.ramp(n.outputs[0],[(.3,cols[0]),(.75,cols[1])]),k.b.inputs['Base Color']);k.b.inputs['Roughness'].default_value=ro;k.bump((n.outputs[0],.45,.001));R[nm]=k.m
    k=M('MAT_Eye');a=at(k,'eyeco');s=k.n('ShaderNodeSeparateXYZ');k.l(a.outputs['Vector'],s.inputs[0])
    def ma(op,x,y): 
        q=k.n('ShaderNodeMath',operation=op)
        for i,v in enumerate((x,y)):
            if isinstance(v,(int,float)): q.inputs[i].default_value=v
            else: k.l(v,q.inputs[i])
        return q.outputs[0]
    X,Yy=s.outputs[0],s.outputs[1];rad=ma('SQRT',ma('ADD',ma('MULTIPLY',X,X),ma('MULTIPLY',Yy,Yy)),0)
    ang=ma('ARCTAN2',Yy,X);cv=k.n('ShaderNodeCombineXYZ');k.l(ma('MULTIPLY',ang,5.),cv.inputs[0]);k.l(ma('MULTIPLY',rad,1.6),cv.inputs[1]);n=k.n('ShaderNodeTexNoise',Scale=3.,Detail=5);k.l(cv.outputs[0],n.inputs['Vector'])
    rr=ma('ADD',rad,ma('MULTIPLY',ma('SUBTRACT',n.outputs[0],.5),.10))
    col=k.ramp(rr,[(.0,(.10,.50,.45)),(.27,(.42,.80,.66)),(.40,(.12,.52,.50)),(.56,(.02,.13,.15)),(.63,(.008,.008,.010)),(.80,(.10,.065,.055))])
    pr=ma('SQRT',ma('ADD',ma('MULTIPLY',ma('MULTIPLY',X,X),3.2),ma('MULTIPLY',Yy,Yy)),0);pu=k.ramp(pr,[(.215,(0,0,0)),(.245,(1,1,1))])
    mx=k.n('ShaderNodeMix',data_type='RGBA',blend_type='MULTIPLY');mx.inputs[0].default_value=1;k.l(col,mx.inputs[6]);k.l(pu,mx.inputs[7]);k.l(mx.outputs[2],k.b.inputs['Base Color']);k.l(mx.outputs[2],k.b.inputs['Emission Color']);k.b.inputs['Emission Strength'].default_value=.35
    k.b.inputs['Roughness'].default_value=.25;k.b.inputs['Coat Weight'].default_value=1;k.b.inputs['Coat Roughness'].default_value=.02;R['eye']=k.m
    k=M('MAT_Fur');k.t.nodes.remove(k.b);h=k.n('ShaderNodeBsdfHairPrincipled');h.parametrization='COLOR';a=at(k,'fur_col');k.l(a.outputs['Color'],h.inputs['Color']);h.inputs['Roughness'].default_value=.38;h.inputs['Radial Roughness'].default_value=.55;h.inputs['Coat'].default_value=.1;h.inputs['Random Roughness'].default_value=.2
    k.l(h.outputs[0],k.t.nodes['Material Output'].inputs[0]);R['fur']=k.m
    k=M('MAT_Saliva');k.b.inputs['Transmission Weight'].default_value=1;k.b.inputs['Roughness'].default_value=.05;k.b.inputs['IOR'].default_value=1.33;R['saliva']=k.m
    return R
R=mats();h=float(os.environ.get('H','.0032'));NH=int(os.environ.get('NH','560000'));t0=time.time()
V,F=build(h).mesh();o=mesh('TM_Body_High',V,F,R['skin'],CH_)
N=np.zeros_like(V);cr=np.cross(V[F[:,2]]-V[F[:,0]],V[F[:,3]]-V[F[:,1]]);[np.add.at(N,F[:,k],cr) for k in range(4)];N/=np.linalg.norm(N,axis=1)[:,None]+1e-15
m=groom.masks(V,N);col=groom.pattern(V,N,m)*.8;n2=groom.noise(V,60,9)
gum=np.array([.17,.045,.045]);dk=np.array([.030,.016,.018]);col=groom.mix(col,groom.mix(np.tile(gum,(len(V),1)),dk,ss(.1,.9,n2)*.85),m['mouth'])
deep=ss(.16,.0,m['h'][:,1])*m['mouth'];col=groom.mix(col,np.array([.03,.006,.006]),deep)
col=groom.mix(col,np.array([.09,.050,.046]),m['inner']*.8);col=groom.mix(col,np.array([.018,.015,.016]),np.maximum(m['pad'],m['lid']))
attr(o,'skin_col','FLOAT_COLOR',rgba(np.clip(col,.002,1)));attr(o,'wet','FLOAT',np.clip(m['mouth']+.6*m['lip']+.5*m['lid'],0,1))
a,b=nose().mesh();mesh('TM_Nose',a,b,R['nose'],CP);a,b=tongue().mesh();mesh('TM_Tongue',a,b,R['tongue'],CP)
for n,(a,b) in zip(('TM_Teeth_Upper','TM_Teeth_Lower'),parts.teeth()):
    q=mesh(n,a,b,R['teeth'],CP);attr(q,'along','FLOAT',np.tile(np.repeat(np.linspace(0,1,14),16),len(a)//224))
mesh('TM_Claws',*parts.claws(),R['MAT_Claws'],CP);mesh('TM_Thorns',*parts.thorns(),R['MAT_ThornKeratin'],CP)
a,b,g=parts.eyes()
for n,s in (('TM_Eye_L',1),('TM_Eye_R',-1)):
    q=mesh(n,a*[s,1,1],b if s>0 else b[:,::-1],R['eye'],CP);attr(q,'eyeco','FLOAT_VECTOR',g)
def curves(n,P,rad,cols,mat):
    c=bpy.data.hair_curves.new(n);k=P.shape[1];c.add_curves([k]*len(P));c.attributes['position'].data.foreach_set('vector',(P*Y.astype(np.float32)).ravel())
    ta=np.array([1,.95,.78,.5,.08],np.float32);a=c.attributes.new('radius','FLOAT','POINT');a.data.foreach_set('value',(rad[:,None]*ta).ravel())
    a=c.attributes.new('fur_col','FLOAT_COLOR','CURVE');a.data.foreach_set('color',rgba(cols).astype(np.float32).ravel());c.materials.append(mat)
    ob=bpy.data.objects.new(n,c);CF.objects.link(ob);return ob
P,rad,fc,L=groom.groom(V,F,NH);long=L>.045
curves('TM_Fur_Coat',P[~long],rad[~long],fc[~long],R['fur']);curves('TM_Fur_ManeTail',P[long],rad[long],fc[long],R['fur'])
W=groom.whiskers();curves('TM_Whiskers',W,np.full(len(W),.0005,np.float32),np.full((len(W),3),.03),R['fur'])
np.savez(ROOT+'/scripts/_groom_cache.npz',P=P[long],c=fc[long],L=L[long])
# saliva strands
def strand(p,l,r): 
    n=14;t=np.linspace(0,1,n);return parts.loft(np.c_[np.full(n,p[0]),p[1]+.004*np.sin(t*4),p[2]-l*t],r*(.35+.65*(1-t)**3+1.1*np.exp(-((t-.95)/.05)**2)),8,up=(0,1,0))
s=parts.cat([strand(J((.070,.47,-.15)),.075,.0016),strand(J((-.066,.44,-.15)),.05,.0014),strand(H((.074,.47,-.072)),.05,.0011)]);mesh('TM_Saliva',*s,R['saliva'],CP)
# ---------------- studio
k=M('MAT_Backdrop');k.b.inputs['Base Color'].default_value=(.27,.28,.295,1);k.b.inputs['Roughness'].default_value=.9
import math
n=96;prof=[(0,0),(3.,0),(5,0)]+[(5+1.5*math.sin(a),1.5-1.5*math.cos(a)) for a in np.linspace(.15,math.pi/2,10)]+[(6.5,6)]
vv=[(r*math.cos(2*math.pi*i/n),r*math.sin(2*math.pi*i/n),z) for r,z in prof[1:] for i in range(n)];ff=[(j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i) for j in range(len(prof)-2) for i in range(n)]+[tuple(range(n))]
bm=bpy.data.meshes.new('Cyclorama');bm.from_pydata(vv,[],ff);bm.shade_smooth();bm.materials.append(k.m);bo=bpy.data.objects.new('STU_Cyclorama',bm);CS.objects.link(bo)
w=bpy.data.worlds.new('Studio');sc.world=w;w.use_nodes=True;w.node_tree.nodes['Background'].inputs[0].default_value=(.5,.55,.62,1);w.node_tree.nodes['Background'].inputs[1].default_value=.5
rig=bpy.data.objects.new('STU_LightRig',None);CS.objects.link(rig)
# camera-relative rig: camera sits at -Y of the rig
for n,p,e,s,c in (('Key',(-2.6,-3.2,3.6),330,1.5,(1,.95,.88)),('Fill',(3.4,-3.0,1.4),75,2.5,(.80,.89,1)),('Rim_L',(-3.2,2.6,2.9),300,1.1,(.80,.90,1)),('Rim_R',(3.1,2.7,2.7),300,1.1,(1,.93,.85)),('Top',(0,0,4.6),130,2.6,(1,1,1))):
    l=bpy.data.lights.new('STU_'+n,'AREA');l.energy=e;l.size=s;l.color=c;ob=bpy.data.objects.new('STU_'+n,l);ob.location=p;ob.rotation_euler=(Vector((0,0,.8))-Vector(p)).to_track_quat('-Z','Y').to_euler();ob.parent=rig;CS.objects.link(ob)
CAM=dict(Side=((5.6,.02,.85),(0,.02,.76),62,0),Front=((0,-6.2,1.0),(0,0,.76),78,0),Rear=((0,6.2,1.25),(0,0,.76),78,0),ThreeQuarter=((3.1,-4.1,1.35),(0,-.05,.74),56,0),Face=((.80,-2.45,1.22),(.0,-1.20,1.13),72,5.6),Beauty=((-2.35,-3.55,.62),(-.02,-.28,.80),50,8),FaceFront=((0,-3.1,1.12),(0,-1.2,1.15),95,8))
for n,(p,t,ln,fs) in CAM.items():
    c=bpy.data.cameras.new('CAM_'+n);c.lens=ln;ob=bpy.data.objects.new('CAM_'+n,c);ob.location=p;ob.rotation_euler=(Vector(t)-Vector(p)).to_track_quat('-Z','Y').to_euler();CC.objects.link(ob)
    if fs: c.dof.use_dof=True;c.dof.aperture_fstop=fs;c.dof.focus_distance=(Vector((.05,-1.32,1.15))-Vector(p)).length
sc.camera=bpy.data.objects['CAM_Beauty']
sc.render.engine='CYCLES';cy=sc.cycles;cy.samples=128;cy.use_denoising=True;cy.use_adaptive_sampling=True;cy.adaptive_threshold=.02;cy.max_bounces=8;cy.transparent_max_bounces=8;sc.cycles_curves.shape='RIBBONS'
sc.view_settings.view_transform='AgX';sc.view_settings.look='AgX - Medium High Contrast';sc.view_settings.exposure=.35
sc.render.resolution_x=1600;sc.render.resolution_y=1000
out=os.environ.get('OUT',ROOT+'/Thornmaw.blend');bpy.ops.wm.save_as_mainfile(filepath=out,compress=True)
print('BUILT',len(F),'quads',len(P),'hairs',round(time.time()-t0,1),'s',os.path.getsize(out)//2**20,'MB')
