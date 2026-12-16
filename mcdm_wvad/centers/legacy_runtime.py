"""Execute selected original math definitions, never old XD paths/preflights.

Source bytes are bundled and hashed. Only the explicitly named crop-dependent
definitions replace integer 5 with 10. Five-loss constraints stay FIVE losses.
"""
import ast
import bisect
from collections import defaultdict
import itertools
import math
from pathlib import Path
from types import ModuleType, SimpleNamespace
import numpy as np
torch = None
from ..common import check, say, read, sha

ROOT = Path(__file__).resolve().parent / '_method_sources'


def require(ok, message): check(ok, message)


def announce(value):
    value = dict(value); stage = value.pop('stage', 'prototype_training')
    say(stage, **value)


def finite(x, name): require(np.isfinite(x).all(), name+'包含非有限值')


def literal_config(filename):
    for node in ast.parse((ROOT/filename).read_text(encoding='utf-8')).body:
        if isinstance(node, ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CONFIG' for t in node.targets) and isinstance(node.value,ast.Dict):
            result={}
            for k,v in zip(node.value.keys,node.value.values):
                try:result[ast.literal_eval(k)]=ast.literal_eval(v)
                except (ValueError,TypeError):pass
            return result
    return {}


class CropAdapter(ast.NodeTransformer):
    def visit_Constant(self,node):
        if type(node.value) is int and node.value==5:
            return ast.copy_location(ast.Constant(value=10),node)
        return node


class DiagnosticMedianCPU(ast.NodeTransformer):
    """Only the v13 nearest-distance logging reduction moves to CPU.

    Keep torch's lower-median convention; never change prototype statistics,
    support radii, loss values, routing, EMA updates, or global determinism.
    """
    def __init__(self):
        self.replacements = 0

    def visit_Call(self, node):
        node = self.generic_visit(node)
        if (isinstance(node.func, ast.Attribute) and node.func.attr == 'median'
                and isinstance(node.func.value, ast.Name) and node.func.value.id == 'nearest'
                and len(node.args) == 1 and isinstance(node.args[0], ast.Constant)
                and type(node.args[0].value) is int and node.args[0].value == 0
                and not node.keywords):
            self.replacements += 1
            replacement = ast.parse('nearest.detach().cpu().median(0)', mode='eval').body
            return ast.copy_location(replacement, node)
        return node


def load_definitions(filename, names, extra=None, crop_names=(), *, crops=10):
    m=ModuleType('portable_'+filename[:-3])
    m.__dict__.update(np=np,torch=torch,math=math,itertools=itertools,bisect=bisect,
          defaultdict=defaultdict,Path=Path,require=require,EPS=1e-8,BETA=.05)
    m.__dict__.update(extra or {})
    selected=[]
    for node in ast.parse((ROOT/filename).read_text(encoding='utf-8')).body:
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names:
            if crops == 10 and node.name in crop_names:node=CropAdapter().visit(node)
            if filename == 'v13.py' and node.name == 'install_pair':
                adapter = DiagnosticMedianCPU()
                node = adapter.visit(node)
                require(adapter.replacements == 1, 'v13诊断中位数补丁必须精确匹配一处')
            selected.append(node)
    require({n.name for n in selected}==set(names),'历史数学定义缺失: '+filename)
    code=ast.fix_missing_locations(ast.Module(body=selected,type_ignores=[]))
    exec(compile(code,str(ROOT/filename),'exec'),m.__dict__)
    return m


def route(candidates, centers, variance, temperature, eps):
    distances=torch.sqrt((((candidates[:,None]-centers[None]).square()/variance).sum(-1)).clamp_min(0))
    weights=torch.softmax(-distances/temperature,dim=-1)
    masses=weights.sum(0)
    targets=weights.T@candidates/masses[:,None].clamp_min(eps)
    return weights,masses,targets


def load_math(with_initializer=False, *, crops=10, source_group=None):
    global torch
    if with_initializer:
        import torch as _torch
        torch = _torch
    for filename,expected in read(ROOT.parent/'method_source_hashes.json').items():
        require(sha(ROOT/filename)==expected,'历史源码改变: '+filename)
    from functools import partial
    original = partial(load_definitions, crops=crops)
    b=SimpleNamespace(finite=finite,announce=announce)
    c=original('v26.py',['stats','grad_from_coeff','evaluate','ordinary_loss','mine_pairs'],
          {'CONFIG':literal_config('v26.py')},['grad_from_coeff'])
    cfg=dict(c.CONFIG,normal_score_block=512,feature_block=512)
    v=original('v28.py',['RangeMaximum','NormalBank','Pool','hard_order_loss'],
          {'CONFIG':cfg,'OPTIMIZATION':c.CONFIG,'load_core':lambda:c},['NormalBank'])
    d=original('v29.py',['replay_schedule','traversal_schedule','hits','schedules','full_objective','optimize'],
          {'CONFIG':cfg,'c':c,'v':v,'b':b,'ARMS':('unused_control','scale1_rank_candidate')})
    r=original('v32.py',['score_repair'])
    q=original('v34.py',['scale2_evaluate','grad_from_coeff','NormalBank'],
          {'CONFIG':literal_config('v34.py'),'r':r,'v':v},['grad_from_coeff','NormalBank'])
    array_sha=lambda x:__import__('hashlib').sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    u=original('v36.py',['evaluate','gradient','ordinary_loss','NormalBank','order_loss','optimize'],
          {'CONFIG':literal_config('v36.py'),'q':q,'r':r,'v':v,'say':announce},[])
    r.array_sha=array_sha
    t=original('v38.py',['forward_all','unique_contributions','objective','minnorm_direction','bounds','acceptable','trust_radius','optimize'],
          {'CONFIG':literal_config('v38.py'),'LOSS_NAMES':('normal','retention','ranking','negative_unique_AUX1','negative_unique_AUX2'),
           'u':u,'r':r,'v':v,'say':announce})
    a=original('v40.py',['WeightedReference','projected_direction'])
    m=original('v43.py',['mean_nearest_radius','activation_certificate','build_normal_pools','coverage_objective'],
          {'CONFIG':literal_config('v43.py'),'ARMS':('uniform_normal','hard_normal')},['coverage_objective'])
    solver=original('v44_soc.py',['bounds','least_norm','correction','valid_guards','fit'])
    # Exact v13 initializer functions; UCF video ID is the available grouping unit.
    source_id=lambda name: (source_group or str)(str(name).split('__crop')[0])
    distance_between=lambda centers,var:float(torch.sqrt(((centers[0]-centers[1]).square()/var).sum()))
    ref=original('v12.py',['source_reference'],{'SOURCE_MASS_CAP':20.})
    init=original('v13.py',['add_source_statistics','make_bank','source_indices','support_weights','install_pair'],
          {'source_id':source_id,'route':route,'source_reference':ref.source_reference,
           'distance_between':distance_between,'STEPS':(30,50,100,150,200,250,300)})
    from .empty_pool_v54_1 import install
    return install(SimpleNamespace(c=c,v=v,d=d,r=r,q=q,u=u,t=t,a=a,m=m,solver=solver,init=init,
                           soc_config=literal_config('v44_config.py')))
