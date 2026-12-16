"""Atomic plain .npy array bundles; no NumPy ZIP writes in Torch processes."""
import os
from pathlib import Path
from .common import require,read,write,sha

_verified={}

def save_npz(path,**values):
    import numpy as np
    p=Path(path);require(p.suffix=='.json','array bundle needs a .json manifest')
    directory=p.with_suffix('.arrays');directory.mkdir(parents=True,exist_ok=True)
    files={}
    for key,value in values.items():
        require(key.replace('_','').isalnum(),'数组名称异常')
        a=np.asarray(value);require(not a.dtype.hasobject,'禁止object数组')
        target=directory/(key+'.npy');temp=target.with_name(target.name+'.tmp')
        with temp.open('wb') as f:np.save(f,a,allow_pickle=False)
        os.replace(temp,target)
        files[key]={'path':str(target.relative_to(p.parent)),'sha256':sha(target),'shape':list(a.shape),'dtype':a.dtype.str}
    write(p,{'format':'plain_npy_bundle_v1','files':files})

class Bundle(dict):
    def __enter__(self):return self
    def __exit__(self,*args):return False
    @property
    def files(self):return list(self)

def load_arrays(path,allow_pickle=False,keys=None):
    import numpy as np
    require(not allow_pickle,'禁止pickle数组')
    p=Path(path);meta=read(p);require(meta['format']=='plain_npy_bundle_v1','数组清单格式错误')
    result=Bundle()
    for key,item in meta['files'].items():
        if keys is not None and key not in keys:continue
        relative = item['path'].replace('\\', '/')
        f = (p.parent / relative).resolve()
        require(p.parent.resolve() in f.parents, 'Array path is outside the manifest directory')
        st=f.stat();identity=(str(f),st.st_size,st.st_mtime_ns,item['sha256'])
        if identity not in _verified:
            require(sha(f)==item['sha256'],'缓存数组变化: '+str(f));_verified[identity]=True
        a=np.load(f,mmap_mode='r',allow_pickle=False)
        require(list(a.shape)==item['shape'] and a.dtype.str==item['dtype'],'数组形状或类型变化')
        result[key]=a
    return result

def state_snapshot(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

def verify_state(model,before,name):
    import torch
    after=model.state_dict()
    require(set(before)==set(after) and all(torch.equal(v,after[k].detach().cpu()) for k,v in before.items()),name+'发生变化')
