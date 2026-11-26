import sys,os,torch,inspect,time
from pathlib import Path
D=Path('/mnt/data/TWM_ORION_NC4_CYCLE/working/TWM_AUDIT_P0/deps/TWM-7.12-R1-NC6/nc4_dependency/nc3_extracted')
NC3=D/'TWM_AGENTIC_NC3_SAFETY_CALIBRATION_2026-10-30'; sys.path.insert(0,str(NC3))
import eval_nc3 as N
os.chdir(N.P);torch.set_num_threads(1)
t=time.time();models,cal=N.load_models(811)
print('LOADED',round(time.time()-t,2), 'cal',cal)
world=N.scheduled_world(N.dense_template(13571115,'diagnostic',5), N.dense_template(13571115,'diagnostic',5).state,0,'scrambled_ood')
data,loc=models['factorized'].data(world)
for j,x in enumerate(data): print('data',j,x.shape,x.dtype)
print('loc',len(loc),loc[:3])
print('single scoring',models['NC2'].local.score_cached(data).shape)
print('local class',models['NC2'].local.__class__.__name__)
print(inspect.getsource(models['NC2'].local.score_cached))
print('numeric features shape',N.numerical_features(data[1]).shape)
print('penalty',data[3].shape)
print('reference',N.reference_joint(world))
print('world repr',str(world)[:750])
