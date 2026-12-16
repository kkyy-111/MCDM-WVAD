"""Replay the FINAL XD learning mechanisms on ShanghaiTech training features only."""
from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from ..common import check, digest, read, say, sha, write as _write
from ..core_v53 import save_npz, load_arrays, state_snapshot, verify_state
from .legacy_runtime import load_math

PROTOTYPE_CONFIG = {'calibration_steps':300,'normal_crop_batch':64,'calibration_seed':2023,
    'q':.7,'momentum':.9,'routing_temperature':1.,'min_route_mass':1.,'source_mass_cap':20.,
    'reference_steps':30,'support_weighted_scale1':True,'scale1_steps':300,'scale2_steps':300,
    'fit_seed':2025,'lr':.01,'batch_videos':8,'lambda_push':10.,'lambda_order':10.,'rho':.95,
    'beta':.05,'aux_per_scale':2,'training_candidate_fraction':.1,
    's38_steps':20,'s44_steps':20,'s44_max_objective_evaluations':120,
    'available_group_unit':'video ID; ten crops share ID; no parent-source isolation claim',
    'historical_discarded_controls_or_test_gates_replayed':False,
    'unsupported_update':'keep last feasible centers and explicitly report zero accepted steps',
    'no_checkpoint_seed_weight_or_threshold_search':True}


def plain(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    return value


def write(path,value):
    _write(path,plain(value))


@lru_cache(maxsize=256)
def calibration_features(path):
    with load_arrays(path, keys=('h1', 'h2')) as values:
        return {key: values[key].copy() for key in ('h1', 'h2')}


def stage_done(out,name,key):
    p=out/('completed_'+name+'_v59.json')
    if not p.exists():return False
    r=read(p);check(r['protocol_sha256']==key,'原型阶段协议改变')
    for filename,expected in r['files'].items():check(sha(out/filename)==expected,'已完成原型阶段改变: '+filename)
    return True


def mark(out,name,key,filenames):
    write(out/('completed_'+name+'_v59.json'),{'protocol_sha256':key,'files':{n:sha(out/n) for n in filenames}})


def calibrate(rows,teacher,out,protocol,maths,device,crops=10):
    import torch
    from .prototype_memory_source import BNAnchoredPrototypeMemory
    key=digest(protocol);path=out/'initial_prototypes_v59.json'
    if stage_done(out,'prototype_calibration',key):
        with load_arrays(path,allow_pickle=False) as z:return [z['z1'].copy(),z['z2'].copy()]
    # Exactly the old normal-only 64-CROP calibration. Dataset-specific crop count=10.
    normals=[r for r in rows if r['normal']]
    items=[(i,c) for i in range(len(normals)) for c in range(crops)]
    generator=torch.Generator().manual_seed(PROTOTYPE_CONFIG['calibration_seed'])
    loader=torch.utils.data.DataLoader(items,batch_size=64,shuffle=True,drop_last=True,num_workers=0,generator=generator)
    iterator=iter(loader)
    memories=[BNAnchoredPrototypeMemory(dim).to(device) for dim in (32,16)]
    context={'step':0,'names':[],'stats':{},'reference':None,'bank':None,'shadow':{},'target_diagnostics':{}}
    maths.init.install_pair(memories[0],context)
    frozen=state_snapshot(teacher);means=[b.running_mean for b in teacher.normal_head.bns]
    variances=[b.running_var for b in teacher.normal_head.bns]
    for step in range(1,301):
        try:ids,crops=next(iterator)
        except StopIteration:iterator=iter(loader);ids,crops=next(iterator)
        names=[normals[int(i)]['id']+'__crop'+str(int(c)) for i,c in zip(ids,crops)]
        context['step'],context['names']=step,names
        for scale,mem in enumerate(memories):
            x=np.stack([calibration_features(normals[int(i)].get('calibration_path') or normals[int(i)]['path'])['h'+str(scale+1)][int(c)] for i,c in zip(ids,crops)])
            features=torch.from_numpy(x).to(device).transpose(1,2)
            with torch.no_grad():mem.update_aux(features,means[scale],variances[scale])
        if step==1 or step%25==0:
            say('calibrate_ShanghaiTech_v14_mechanism',step=step,total=300,known_normal_only=True,frame_GT_decoded=False)
    centers=[context['shadow']['support_weighted'],memories[1].aux_centers]
    z=[((p.detach().double()-mu.detach().double())/var.detach().double().clamp_min(1e-6).sqrt()).cpu().numpy()
       for p,mu,var in zip(centers,means,variances)]
    check(all(np.isfinite(v).all() for v in z),'校准原型非有限')
    verify_state(teacher,frozen,'原型校准时B1与BN')
    save_npz(path,z1=z[0],z2=z[1])
    write(out/'prototype_calibration_report_v59.json',{'status':'complete','config':PROTOTYPE_CONFIG,
        'normal_training_videos':len(normals),'reference_video_groups':context['bank_sources'],
        'same_video_excluded_from_its_own_support':True,'parent_source_isolation_claimed':crops == 5,
        'teacher_BN_frozen':True,'test_GT_or_features_used':False})
    mark(out,'prototype_calibration',key,[path.name,'prototype_calibration_report_v59.json'])
    calibration_features.cache_clear()
    return z


class Rows:
    def __init__(self,records,means,variances,initial):
        self.rows=[];self.values={};self.initial_z=initial[0].copy()
        mu=[np.asarray(v,dtype=float) for v in means]
        sigma=[np.sqrt(np.maximum(v,1e-6)) for v in variances]
        for i,r in enumerate(records):
            with load_arrays(r['path']) as arrays:
                g = {key: arrays[key].copy() for key in ('h1','h2','d1','d2','a','B1')}
                original_indices = arrays.get('original_indices')
            B=g['B1'];count=max(1,int(np.ceil(len(B)*.1)))
            ix=(np.arange(len(B)) if original_indices is not None else
                np.sort(np.argsort(-B,kind='stable')[:count]))
            a=g['a'][:,ix].astype(float)
            h=[(g['h'+str(s+1)][:,ix].astype(float)-mu[s])/sigma[s] for s in (0,1)]
            d=[g['d'+str(s+1)][:,ix].astype(float) for s in (0,1)]
            for s in (0,1):np.testing.assert_allclose(d[s],np.linalg.norm(h[s],axis=-1),rtol=2e-5,atol=2e-5)
            np.testing.assert_allclose((a*sum(d)).mean(0),B[ix],rtol=2e-5,atol=2e-5)
            self.rows.append({'id':r['id'],'label':int(not r['normal']),'source':r.get('source',r['id']),'split':'train'})
            self.values[i]={'a':a,'b1':B[ix].astype(float),'h':h,'d0':d,'source':r.get('source',r['id']),
                            'candidate_local':np.arange(len(ix),dtype=np.int64),'original_indices':ix if original_indices is None else original_indices.copy()}
    def ids(self,split,label=None):
        check(split=='train','原型学习只能读取训练集合')
        return [i for i,r in enumerate(self.rows) if label is None or r['label']==label]
    def get_row(self,i):return self.values[int(i)]


def fit_prototypes(args,records,means,variances,protocol,initial,maths=None):
    out=args.out;key=digest(protocol)
    if maths is None:
        maths = load_math()
    final=out/'candidate_centers_v59.json'
    if stage_done(out,'all_prototypes',key):
        with load_arrays(final,allow_pickle=False) as z:return [z['scale1_z'].copy(),z['scale2_z'].copy()]
    data=Rows(records,means,variances,initial)
    pool=maths.v.Pool(data,'train',maths.v.NormalBank(data,'train'))
    write(out/'prototype_startup_v59.json',{'status':'passed' if pool.by_video else 'passed_empty_teacher_pool_zero_ranking',
        'teacher_pairs':len(pool.near),'eligible_ranking_videos':len(pool.by_video),
        'teacher_pool_summary':pool.support,'fixed_relative_teacher_gap':.1,'frame_GT_used':False,
        'ranking_protection_active':bool(pool.by_video),'empty_set_loss_and_gradient':0.})
    say('fixed_teacher_pool_v59_1',pairs=len(pool.near),ranking_protection_active=bool(pool.by_video),
        empty_set_contribution=0.,original_0_1_score_band_unchanged=True)
    schedule=maths.d.schedules(data,pool)
    save_npz(out/'prototype_schedule_v59.json',**schedule)
    z1file=out/'scale1_fit_v59.json'
    if not stage_done(out,'scale1',key):
        z1,log,_=maths.d.optimize(data,pool,schedule)
        save_npz(z1file,z=z1);write(out/'scale1_training_log_v59.json',log)
        mark(out,'scale1',key,[z1file.name,'scale1_training_log_v59.json'])
    with load_arrays(z1file,allow_pickle=False) as z:z1=z['z'].copy()
    data.z1=z1.copy();data.z1_sha=maths.r.array_sha(z1)
    for row in data.values.values():row['s1_score']=maths.c.evaluate(row,z1)['score']
    pool2=maths.v.Pool(data,'train',maths.u.NormalBank(data,'train'))
    z2file=out/'scale2_fit_v59.json'
    if not stage_done(out,'scale2',key):
        z2,log=maths.u.optimize(data,pool2,initial[1],schedule)
        save_npz(z2file,z=z2);write(out/'scale2_training_log_v59.json',log)
        mark(out,'scale2',key,[z2file.name,'scale2_training_log_v59.json'])
    with load_arrays(z2file,allow_pickle=False) as z:z2=z['z'].copy()
    z38file=out/'scale2_guarded_v59.json'
    if not stage_done(out,'five_guard_repair',key):
        z38,report=maths.t.optimize(data,pool2,z2)
        save_npz(z38file,z=z38);write(out/'scale2_guarded_report_v59.json',report)
        baseline=maths.t.objective(data,pool2,z2,gradients=False)[0]
        actual=maths.t.objective(data,pool2,z38,gradients=False)[0]
        check(np.all(actual<=baseline+maths.t.bounds(baseline)),'尺度2五项保护核对失败')
        mark(out,'five_guard_repair',key,[z38file.name,'scale2_guarded_report_v59.json'])
    with load_arrays(z38file,allow_pickle=False) as z:z38=z['z'].copy()
    pools,startup,_,_=maths.m.build_normal_pools(data,z38,maths.a,maths.t)
    hard=pools['hard_normal'];radius=startup['trust_radius']
    if len(hard['video']) and radius>0:
        z44,report=maths.solver.fit(data,pool2,hard,z38,radius,maths.a,maths.t,
                       maths.m.coverage_objective,maths.soc_config,lambda d:say(d.pop('stage','v44_soc'),**d))
    else:
        z44=z38.copy();report={'accepted_steps':0,'stop_reason':'no_hard_support_or_zero_radius','center_displacement':0.}
    before=maths.t.objective(data,pool2,z38,gradients=False)[0]
    after=maths.t.objective(data,pool2,z44,gradients=False)[0]
    check(np.all(after<=before+maths.t.bounds(before)),'最终v44五项保护失败')
    save_npz(final,scale1_z=z1,scale2_z=z44,initial_scale1=initial[0],initial_scale2=initial[1])
    write(out/'prototype_training_report_v59.json',{'status':'complete','config':PROTOTYPE_CONFIG,
        'training_videos':len(records),'teacher_pool_pairs':len(pool.near),
        'ranking_protection':{'active':bool(pool.by_video),'protected_pairs':len(pool.near),
            'empty_fixed_set_loss':0. if not pool.by_video else None,
            'empty_fixed_set_gradient':0. if not pool.by_video else None,
            'teacher_gap_rule_changed':False,'nonempty_implementation_changed':False,
            'all_XD_training_mechanisms_active':bool(pool.by_video)},
        'v38':read(out/'scale2_guarded_report_v59.json'),'v44_startup':startup,'v44_fit':report,
        'v44_five_guard_values_before':before.tolist(),'v44_five_guard_values_after':after.tolist(),
        'v44_five_guards_verified':True,'test_or_development_features_or_frame_GT_used':False,
        'historical_version_comparison_gates_omitted':True,'center_sha256':sha(final)})
    mark(out,'all_prototypes',key,[final.name,'prototype_training_report_v59.json'])
    return [z1,z44]
