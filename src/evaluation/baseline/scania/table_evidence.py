"""Build the manuscript comparison from full replays and contemporaneous training records."""
import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import mean, stdev
from common import HEADER, HERE, compare, rows_to

LIB = HERE / "reference/table8"

KEYS=('c_index','ibs','td_auc','rmse','mae')
PAPER={
    'TimesNet':((.9447,.0045),(.1129,.0111),(.9858,.0021),(19.65,2.65),(11.47,1.78)),
    'PatchTST':((.6983,.0363),(.6409,.0961),(.6345,.0464),(92.53,21.28),(72.10,20.57)),
    'iTransformer':((.8533,.0088),(.2129,.0201),(.9289,.0067),(33.21,.93),(23.91,.55)),
    'LSTM':((.7515,.0111),(.2369,.0185),(.8418,.0098),(49.48,.06),(36.78,.95)),
    'GRU':((.7483,.0143),(.2414,.0205),(.8413,.0105),(48.42,1.26),(36.21,.08))}
FULL_CSV={
    ('GRU',42):'scania_gru_bins50', ('GRU',2):'scania_gru_bins50_1',
    **{('LSTM',s):f'scania_lstm_bins50_{s}' for s in [1,2,42]}}
NOTES={
    'TimesNet':'历史对照默认采用每次最佳保存轮次。另核查了根日志和有时间戳的各次训练记录。仅在事后尝试的 42/1/2 第 92/31/21 次验证可同时得到表中五个均值，IBS 与 RMSE 样本标准差分别为 0.010946 和 2.66090，仍不符，未将该组合用于正式历史对照。',
    'PatchTST':'原始记录中，42 用最佳轮，1、2 用最后一轮，三者的均值和样本标准差能复算论文所有显示值。其余种子最后轮没有对应另存权重。复测聚合取三个各自保存的最佳权重。',
    'iTransformer':'历史对照取各次最佳保存轮次。原日志生存指标为四位、TTE 误差为两位，先舍入再求离差可能改变末位。',
    'LSTM':'标签2训练日志累计 434 个事件、时间均值243.27，与标签1及其训练分箱一致。真实划分2为451个事件、时间均值240.42。可复测三个不同权重，但其中两个使用相同验证划分。历史聚合按训练标签；独立三划分实测均值/标准差留空，另存按训练标签聚合。',
    'GRU':'标签1和2的训练日志记录了同一输出目录，保留文件对应2的训练分箱、汇总CSV与451个事件。1仅留原日志，没有独立checkpoint，实测三种子聚合留空。'}
def matched(x,y,k):
    digits=4 if k in KEYS[:3] else 2
    return f'{x:.{digits}f}'==f'{y:.{digits}f}'

def file_ref(path):
    return path.relative_to(HERE).as_posix()

def log_data(name,seed):
    fam=name.lower()
    p=LIB/f'{fam}_surv_scania_bins50_{seed}.log'
    if not p.exists():
        p=LIB/('logs/multiseed/timesnet_seed42.log' if name=='TimesNet' else 'gru_surv_scania_bins50.log')
    txt=p.read_text(errors='replace')
    blocks=re.split(r'\[Val-Int(?:/[^]]+)?\] C-index:',txt)[1:]
    data=[]
    for i,block in enumerate(blocks,1):
        values=re.findall(r'(?:^\s*|(?:IBS|TD-AUC|TTE RMSE|TTE MAE):\s*)(\d+\.\d+)',block)[:5]
        assert len(values)==5,(p,i)
        data.append((i,dict(zip(KEYS,map(float,values))),'--> [Save] Best' in block))
    idx,best,_=next(x for x in reversed(data) if x[2])
    result=dict(source=str(p),archived_log=file_ref(p),best_epoch=idx,final_epoch=data[-1][0],
                history_best=best.copy(),history_best_printed=best.copy(),history_final=data[-1][1])
    if (name,seed) in FULL_CSV:
        f=LIB/'checkpoints'/FULL_CSV[name,seed]/'scania_svm_gru_lstm_survival_results.csv'
        with f.open() as handle:row=next(csv.DictReader(handle))
        precise={k:float(row[k]) for k in KEYS}
        assert all(matched(precise[k],best[k],k) for k in KEYS)
        result.update(archived_best_csv=file_ref(f),history_best=precise)
    return result

def timesnet_epoch_comparison():
    """Test the closest observed five-mean combination, without using it in measured aggregates."""
    checks=[]
    for seed,epoch in [(42,92),(1,31),(2,21)]:
        source=LIB/('logs/multiseed/timesnet_seed42.log' if seed==42 else f'timesnet_surv_scania_bins50_{seed}.log')
        blocks=re.split(r'\[Val-Int(?:/[^]]+)?\] C-index:',source.read_text(errors='replace'))[1:]
        block=blocks[epoch-1]
        values=re.findall(r'(?:^\s*|(?:IBS|TD-AUC|TTE RMSE|TTE MAE):\s*)(\d+\.\d+)',block)[:5]
        assert len(values)==5
        checks.append(dict(seed=seed,evaluation_number=epoch,total_evaluations=len(blocks),source=file_ref(source),metrics=dict(zip(KEYS,map(float,values)))))
    aggregates={}
    for k,(target_m,target_s) in zip(KEYS,PAPER['TimesNet']):
        v=[x['metrics'][k] for x in checks]
        m,s=mean(v),stdev(v)
        aggregates[k]=dict(mean=m,std=s,mean_matches=matched(m,target_m,k),std_matches=matched(s,target_s,k))
    return dict(status='事后核对的候选日志组合，未获原始汇总来源支持，未用于实测或最佳轮历史对照',seeds=checks,metrics=aggregates)

def build():
    paper_result={'metric_order':KEYS,'seeds_requested':[42,1,2],'mean_std':'未先舍入的现存三次结果计算算术均值和样本标准差，ddof=1，与论文显示精度分别作比较。历史日志无高精度CSV时仅有印刷精度。',
      'evaluation':'原训练文件内部验证4710辆。时间误差按观测到失效的车辆计算TTE。三个种子预期事件数分别为484、434、451。',
      'aggregation_scripts':['Time-Series-Library/aggregate_baselines_multiseed.py','对比实验/scripts/evaluation/aggregate_baselines_multiseed.py'],
      'aggregation_scripts_caveat':'两个脚本都取最后一次评估并使用总体标准差(ddof=0)。五月版读TTE，六月版读RUL。均无法直接生成所给表8。',
      'models':{}}
    rows=[]
    for name,targets in PAPER.items():
        seeds={}; metrics={}; note=NOTES[name]
        for seed in (42,1,2):
            h=log_data(name,seed); seeds[str(seed)]=h
            h['history_table_selection']='final' if name=='PatchTST' and seed!=42 else 'best'
            h['history_table']=h['history_'+h['history_table_selection']]
            f=HERE/'runs_table8'/f'{name}_{seed}.json'
            if not f.exists():
                if (name,seed)!=('GRU',1): raise FileNotFoundError(f)
                h.update(checkpoint=None,actual_split_seed=1,measured=None,evaluator=None,status='仅历史日志，权重已覆盖')
                continue
            replay=json.loads(f.read_text())
            h.update({k:replay[k] for k in ('checkpoint','sha256','actual_split_seed','n','failures','strict')})
            h['measured_variants']=replay['metrics']
            counts={ev:sum(matched(record[k],h['history_best'][k],k) for k in KEYS) for ev,record in replay['metrics'].items()}
            # Both scoring functions use the same survival curves. For otherwise tied candidates use the later implementation.
            evaluator=max(('tail','conditional'),key=lambda ev: counts[ev])
            h.update(evaluator=evaluator,evaluator_match_counts=counts,evaluator_evidence='按单次原最佳记录逐项检验，分数相同时优先含尾部实现，同步保存两套实测',
                     measured={k:replay['metrics'][evaluator][k] for k in KEYS},status=f'严格加载；与该训练最佳记录在显示精度相同 {counts[evaluator]}/5 项')
            for k,v in h['measured'].items():
                scope=f'表8候选保存权重，划分{h["actual_split_seed"]}，{evaluator}'
                rows.append(compare(name,seed,scope,h['n'] if k in KEYS[:3] else h['failures'],k,v,h['history_best'][k],4 if k in KEYS[:3] else 2))
        for k,(pm,ps) in zip(KEYS,targets):
            available=[x for x in seeds.values() if x['measured'] is not None]
            valid=len({x['actual_split_seed'] for x in available})==3
            values=[x['measured'][k] for x in available]
            if valid:m,s=mean(values),stdev(values)
            else:m,s=None,None
            hvalues=[x['history_table'][k] for x in seeds.values()]
            hm,hs=mean(hvalues),stdev(hvalues)
            record=dict(paper_mean=pm,paper_std=ps,mean=m,std=s,history_mean=hm,history_std=hs,
                        measured_matches=(matched(m,pm,k) and matched(s,ps,k)) if valid else None,
                        history_matches=matched(hm,pm,k) and matched(hs,ps,k),
                        status=('实测一致' if matched(m,pm,k) and matched(s,ps,k) else '实测有差异') if valid else '缺少三个独立划分',
                        notes=note)
            if len(values)==3:
                record.update(training_label_mean=mean(values),training_label_std=stdev(values))
            metrics[k]=record
        paper_result['models'][name]=dict(metrics=metrics,seeds=seeds,notes=note)
    paper_result['models']['TimesNet']['other_logged_epoch_comparison']=timesnet_epoch_comparison()
    (HERE/'表8时序.json').write_text(json.dumps(paper_result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    rows_to(HERE/'parts/表8复测.csv',HEADER,rows)
if __name__=='__main__':build()
