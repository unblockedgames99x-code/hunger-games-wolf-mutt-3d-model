import bpy,sys,math,time
f,out,scale,spp=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4])
bpy.ops.wm.open_mainfile(filepath=f);s=bpy.context.scene;s.cycles.samples=spp;s.render.resolution_percentage=scale;s.render.use_persistent_data=True
for n in sys.argv[5].split(','):
    c=bpy.data.objects['CAM_'+n];s.camera=c;t=time.time()
    bpy.data.objects['STU_LightRig'].rotation_euler[2]=math.atan2(c.location.x,-c.location.y)
    s.render.filepath=f'{out}/thornmaw_{n.lower()}.png';bpy.ops.render.render(write_still=True);print('DONE',n,round(time.time()-t),flush=True)
