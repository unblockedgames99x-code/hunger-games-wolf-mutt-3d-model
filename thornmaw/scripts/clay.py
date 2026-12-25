import bpy,sys,numpy as np
sys.path.insert(0,'.');from anatomy import *;import parts
from mathutils import Vector
def add(n,V,F,col=(.35,.33,.31),rough=.55):
    V=np.asarray(V)*[1,-1,1];F=np.asarray(F)[:,::-1]
    m=bpy.data.meshes.new(n);m.from_pydata(V,[],F.tolist());m.shade_smooth();o=bpy.data.objects.new(n,m);bpy.context.collection.objects.link(o)
    k=bpy.data.materials.new(n);k.use_nodes=True;b=k.node_tree.nodes['Principled BSDF'];b.inputs[0].default_value=(*col,1);b.inputs['Roughness'].default_value=rough;m.materials.append(k);return o
if __name__=='__main__':
    bpy.ops.wm.read_factory_settings(use_empty=True)
    d=np.load(sys.argv[1]);out=sys.argv[2];views=sys.argv[3].split(',')
    add('b',d['V'],d['F']);add('n',d['NV'],d['NF'],(.1,.1,.1),.3);add('t',d['TV'],d['TF'],(.5,.15,.15),.3)
    u,l=parts.teeth();add('u',*u,(.8,.75,.6),.3);add('l',*l,(.8,.75,.6),.3);add('c',*parts.claws(),(.08,.07,.06),.3);add('th',*parts.thorns(),(.2,.17,.13),.4)
    V,F,g=parts.eyes();add('eL',V,F,(.1,.6,.6),.1);add('eR',V*[-1,1,1],F[:,::-1],(.1,.6,.6),.1)
    s=bpy.context.scene;w=bpy.data.worlds.new('w');s.world=w;w.use_nodes=True;w.node_tree.nodes['Background'].inputs[0].default_value=(.35,.38,.42,1)
    for p,e,r in (((-3,-3,4),180,1.5),((4,1,3),160,1),((1,-5,1.5),40,2)):
        L=bpy.data.lights.new('a','AREA');L.energy=e;L.size=r;o=bpy.data.objects.new('a',L);o.location=p;o.rotation_euler=(Vector((0,0,.8))-Vector(p)).to_track_quat('-Z','Y').to_euler();s.collection.objects.link(o)
    s.render.engine='CYCLES';s.cycles.samples=24;s.cycles.use_denoising=True;s.view_settings.view_transform='Standard'
    C=dict(side=((6,0,.8),(0,0,.75),62),front=((0,-7,1),(0,0,.75),90),rear=((0,7,1.2),(0,0,.75),90),tq=((3.2,-4.2,1.5),(0,-.1,.75),62),face=((.75,-2.35,1.25),(0,-1.18,1.13),70),fside=((1.8,-1.25,1.15),(0,-1.2,1.12),80),ffront=((0,-3,1.2),(0,-1.2,1.13),110),paw=((1.1,-1.5,.5),(.22,-.6,.12),70))
    for v in views:
        p,t,ln=C[v];c=bpy.data.cameras.new(v);c.lens=ln;o=bpy.data.objects.new(v,c);o.location=p;o.rotation_euler=(Vector(t)-Vector(p)).to_track_quat('-Z','Y').to_euler();s.collection.objects.link(o);s.camera=o
        s.render.resolution_x=900;s.render.resolution_y=700;s.render.filepath=f'{out}/{v}.png';bpy.ops.render.render(write_still=True)
    from PIL import Image
    im=[Image.open(f'{out}/{v}.png').convert('RGB') for v in views];W=Image.new('RGB',(1800,700*((len(im)+1)//2)))
    for i,a in enumerate(im):W.paste(a,(900*(i%2),700*(i//2)))
    W.save(f'{out}/sheet.png')
