"""Check historical checkpoint compatibility and archived vs. original operators on real DS02 windows."""
import argparse
import datetime as dt
import gc
import hashlib
import json
import marshal
import pickle
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
ORIGIN = Path('/mnt/e/对比实验/对比实验')
DEMO = Path('/mnt/e/truck')
sys.path[:0] = [str(HERE.parents[2]/'baselines/ncmapss'), str(DEMO)]
from exp import run_cmapss as archived
from my_models import build_ncmapss_baseline_model

MODELS = {
    'bilstm': ('ncmapss_ds02_bilstm', 10, 50, 10),
    'timesnet': ('ncmapss_ds02_timesnet', 10, 50, 10),
    'itransformer': ('ncmapss_ds02_itransformer', 2, 100, 5),
    'patchtst': ('ncmapss_patchtst_baseline', 10, 50, 10),
}

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def flatten(code, prefix=''):
    out={prefix:(code.co_code, code.co_names, code.co_varnames,
                 tuple(x for x in code.co_consts if not isinstance(x,types.CodeType)))}
    for child in code.co_consts:
        if isinstance(child,types.CodeType):
            out.update(flatten(child,prefix+'/'+child.co_name))
    return out

def original_code(file):
    key=Path(file)
    pyc=ORIGIN/key.parent/'__pycache__'/(key.name+'.cpython-310.pyc')
    raw=pyc.read_bytes()
    if raw[:4] != __import__('importlib.util',fromlist=['MAGIC_NUMBER']).MAGIC_NUMBER:
        raise RuntimeError('请使用指定的 vehicle-baselines 环境和 Python 3.10')
    code=marshal.loads(raw[16:])
    current=flatten(compile((HERE.parents[2]/'baselines/ncmapss'/(file+'.py')).read_bytes(),file+'.py','exec'))
    original=flatten(code)
    diff=sorted(k for k in original.keys()|current.keys() if original.get(k)!=current.get(k))
    return code,{'source':str(pyc),'sha256':digest(pyc),'objects':len(original),'different':diff,
                 'source_time':dt.datetime.fromtimestamp(int.from_bytes(raw[8:12],'little')).isoformat()}

def module(code,name):
    mod=types.ModuleType(name)
    exec(code,mod.__dict__)
    return mod

def parameters(arch):
    return SimpleNamespace(d_model=128,d_ff=256,n_heads=4,e_layers=2,top_k=2 if arch=='timesnet' else 5,
                           num_kernels=6,dropout=.2 if arch=='bilstm' else .1,embed='timeF',freq='h')

def try_model(arch,namespace,revision,length,patch,sd,args):
    if revision=='dc3bf64':
        if arch=='bilstm': return None,{'status':'该提交没有BiLSTM'}
        # Both January scripts use L50, P10 for iTransformer; the February shell uses L100, P5.
        if arch=='itransformer':length,patch=50,10
        args=SimpleNamespace(**vars(args),seq_len=length//patch,input_dim=35*patch)
        model=namespace.build_rul_baseline(arch,args,input_dim=args.input_dim,seq_len=args.seq_len,pad_value=-99.)
    else:
        if revision=='f3fa723' and arch=='itransformer': length,patch=50,10
        model=namespace.build_rul_baseline(arch,args,input_dim=35,seq_len=length//patch,patch_len=patch)
    expected=model.state_dict()
    missing=sorted(expected.keys()-sd.keys()); extra=sorted(sd.keys()-expected.keys())
    shapes={k:[list(expected[k].shape),list(sd[k].shape)] for k in expected.keys()&sd.keys() if expected[k].shape!=sd[k].shape}
    if missing or extra or shapes:
        return None,{'status':'权重与原结构不兼容','missing':missing,'unused':extra,'shape_differences':shapes}
    model.load_state_dict(sd,strict=True);return model.eval(),{'status':'严格加载成功'}

def main(prepared):
    found={}
    for f in ['exp/run_cmapss','data_provider/preprocess_cmapss','models/iTransformer','models/TimesNet','models/PatchTST']:
        code,details=original_code(f);found[f]=details
        if f=='exp/run_cmapss': feb=module(code,'old_feb')
    jans={}
    for rev in ['f3fa723','dc3bf64']:
        src=subprocess.check_output(['git','-C',str(ORIGIN),'show',rev+':exp/run_cmapss.py'])
        jans[rev]=module(compile(src,rev,'exec'),'old_'+rev)
        for backbone in ('iTransformer','TimesNet','PatchTST'):
            path='models/'+backbone+'.py'
            original=subprocess.check_output(['git','-C',str(ORIGIN),'show',rev+':'+path])
            setattr(jans[rev],backbone,module(compile(original,path,'exec'),'baseline_'+rev+backbone))
    unit=11; x={unit:np.load(prepared/f'x{unit}.npy',mmap_mode='r')}
    y={unit:np.load(prepared/f'y{unit}.npy',mmap_mode='r')}
    outcome={'historical_bytecode':found,'models':{},'input':str(prepared),'window':'连续64个测试窗口，发动机11；比较相同输入上的前向等价性'}
    for arch,(name,down,length,patch) in MODELS.items():
        own=HERE/'weights'/(name+'.pt')
        checksum=digest(own);demo=DEMO/'models/NCMAPSS'/own.name
        assert checksum==digest(demo)
        rec={'name':name,'checksum_agrees_truck':checksum,'train_file_mtime':dt.datetime.fromtimestamp(own.stat().st_mtime).isoformat(),'revisions':{}}
        outcome['models'][arch]=rec
        ds=archived.NCMAPSSPatchDataset(x,y,[unit],length,patch,10,down,shuffle_windows=False)
        xb,mb,*_=next(iter(DataLoader(ds,batch_size=64)))
        sd=torch.load(own,weights_only=True,mmap=True,map_location='cpu')
        args=parameters(arch)
        torch.manual_seed(42)
        fresh=archived.build_rul_baseline(arch,args,35,length//patch,patch).state_dict()
        rec['seed42_head_max_abs_change']={k:float((sd[k]-v).abs().max()) for k,v in fresh.items() if k.startswith(('rul_head.','backbone.rul_head.','backbone.projection.')) and k.endswith('weight')}
        del fresh
        ref,_=try_model(arch,archived,'archived',length,patch,sd,args)
        with torch.inference_mode(): reference=ref(xb,mb)['rul']
        for rev,ns in {'Feb3_pyc':feb,**jans}.items():
            try:
                model,entry=try_model(arch,ns,rev,length,patch,sd,args)
            except (ValueError,AttributeError,RuntimeError) as exc:
                entry={'status':'该源码版本未能按原参数构造','error':str(exc)}
                model=None
            if model is not None:
                with torch.inference_mode(): output=model(xb,mb)['rul']
                entry['max_abs_diff_from_archive']=float((output-reference).abs().max())
            rec['revisions'][rev]=entry
        model=build_ncmapss_baseline_model(name, 'cpu')
        with torch.inference_mode(): output=model(xb,mb)['rul']
        rec['truck_max_abs_diff_from_archive']=float((output-reference).abs().max())
        del model,ref,sd
        gc.collect()
    cache=DEMO/'dataset/powertrain/NCMAPSS/preprocessed_cache.pkl'
    with cache.open('rb') as f: original=pickle.load(f)
    outcome['march_cache']={'source':str(cache),'units':{}}
    for u in [18,20,11,14,15]:
        fresh_x=np.load(prepared/f'x{u}.npy',mmap_mode='r')
        fresh_y=np.load(prepared/f'y{u}.npy',mmap_mode='r')
        outcome['march_cache']['units'][u]={'rows':len(fresh_x),'all_features_equal':bool(np.array_equal(fresh_x,original['X_final_seq'][u])),'all_labels_equal':bool(np.array_equal(fresh_y,original['y_seq'][u]))}
    directory=HERE/'原版前向复核';directory.mkdir(exist_ok=True)
    (directory/'版本核验.json').write_text(json.dumps(outcome,ensure_ascii=False,indent=2)+'\n')
    for n,record in outcome['models'].items():
        print(n,record['truck_max_abs_diff_from_archive'],{k:(v['status'],v.get('max_abs_diff_from_archive')) for k,v in record['revisions'].items()},flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('prepared',type=Path,help='表10六机预处理缓存')
    main(ap.parse_args().prepared)
