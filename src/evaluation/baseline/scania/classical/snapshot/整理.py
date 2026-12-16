"""Merge the six inference reports and compare archived runs with the supplied Table 8."""
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
import csv
import json
import re
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
HIST = Path('/mnt/e/Time-Series-Library/Time-Series-Library/checkpoints')
MODELS = {
    'RSF': ('rsf_model_tuned_v1', 42, '模型内 random_state=42；rsf.sh 将 seed42 输出到 _2.log'),
    'SSVM': ('ssvm_model_best', 2, '模型内 random_state=2；_2.log 排名指标一致'),
    'GBSA': ('gbsa_scania.gbsa', 2, '模型内 random_state=2；启动脚本与日志一致'),
    'CPH': ('coxph_scania.coxph', 1, 'seed1 的 18840 辆训练车逐特征均值/方差与权重中 scaler 一致；启动脚本指向 seed1'),
    'DeepHit': ('deephit_model_best', 42, 'pycox 单事件 MLP；启动脚本标明 seed42，五项评估与日志一致'),
    'SurvTRACE': ('survtrace_model_best', 42, '205维快照 Transformer；启动脚本标明 seed42，五项评估与日志一致'),
}
RUNS = {
    'RSF': [(None, 'rsf_tuned_v1.log'), (None, 'rsf_tuned_v1_1.log'), (42, 'rsf_tuned_v1_2.log')],
    'SSVM': [(42,'ssvm_best_42.log'),(1,'ssvm_best_1.log'),(2,'ssvm_best_2.log')],
    'GBSA': [(None,'gbsa_scania.log'),(2,'gbsa_scania_2.log')],
    'CPH': [(None,'coxph_scania.log')],
}
KEYS = ['C-index','IBS','TD-AUC','RMSE','MAE']
PAPER = {
 'RSF':['0.6626±0.0062',None,'0.6655±0.0230','280.60±11.56','270.2±11.93'],
 'SSVM':['0.7196±0.0067',None,'0.7571±0.0071','259.15±9.93','249.83±10.15'],
 'GBSA':['0.6999±0.0040',None,'0.8011±0.1340','260.32±9.80','247.59±11.35'],
 'CPH':['0.7187±0.0088',None,'0.7579±0.0081','235.26±0.64','221.46±1.02'],
}
NOTE = {
 'RSF':'_1.log 截止于 Evaluation，没有完整指标。另一个无编号日志的种子未知。未保留全套权重，现存日志无法重建表中整组统计。',
 'SSVM':'原三份日志的平均 TD-AUC 及样本标准差与表一致。表中 C-index 与仅取 42、1 两份日志吻合。三份日志的 RMSE、MAE 均值吻合，而样本标准差与表分别相差约 0.01。仅有 seed2 权重。',
 'GBSA':'现存两份日志，其中无编号版本的种子未知。未找到支持 TD-AUC 0.8011±0.1340 的全套原始记录。',
 'CPH':'现存无编号历史日志与 seed1 实测，先按历史显示位数舍入再合并，两次结果的四个指标与表吻合。无编号种子未经核实，缺少对应权重，不能确认是同一个发表实验组合。'
}

def read_metrics(name):
    with (HERE/f'{name}.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def write_csv(name, headers, rows):
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerows(rows)

def parse_run(seed, file):
    raw=(HERE/'reference'/file).read_text(errors='replace')
    random,*_ = raw.split('TTE-aligned (last snapshot)',1)
    labels=re.findall(r'^\s*> (C-index|IBS|TD-AUC|RMSE|MAE):\s*([0-9.]+)',random,re.M)
    return {'seed':seed, 'source':'reference/'+file, 'values':dict(labels)}

def quant(value, exemplar):
    return value.quantize(Decimal(exemplar), rounding=ROUND_HALF_UP)

def aggregate(values, paper):
    """Values retain the decimal precision actually present in the original logs."""
    labels=[k for k,v in values]
    nums=[Decimal(str(v)) for k,v in values]
    if not nums:
        return {'n':0,'sources':[],'mean':None,'sd':None,'ddof':1,'matches_paper':None}
    avg=mean(nums)
    sd=stdev(nums) if len(nums)>1 else None
    pm,ps=paper.split('±')
    return {'n':len(nums),'sources':labels, 'mean':float(avg), 'sd':float(sd) if sd is not None else None,'ddof':1,
            'display_mean':str(quant(avg,pm)), 'display_sd':str(quant(sd,ps)) if sd is not None else None,
            'matches_paper':(quant(avg,pm)==Decimal(pm) and quant(sd,ps)==Decimal(ps)) if sd is not None else None}

def export():
    hashes={p.removeprefix('weights/'):v for v,p in (line.split() for line in (HERE/'SHA256SUMS').read_text().splitlines())}
    allmetrics=[]
    files=[]
    models={}
    for name,(filename,seed,identity) in MODELS.items():
        rows=read_metrics(name)
        allmetrics.extend(rows)
        klass=name in RUNS
        selection='固定参数全量训练后保存' if klass else '原训练启用验证损失早停，加载评估时导出的网络参数'
        files.append(dict(zip('数据集,任务,模型,种子或折,状态,选模依据,来源,归档文件,SHA256,说明'.split(','),
                          ['Scania','生存预测',rows[0]['模型'],seed,'已加载全量复测',selection,str(HIST/filename),
                           'classical/snapshot/weights/'+filename,hashes[filename],identity])))
        if not klass:continue
        runs=[parse_run(s,f) for s,f in RUNS[name]]
        actual={r['指标'].removeprefix('RUL '):float(r['实测值']) for r in rows if r['评估口径'].endswith('随机快照')}
        cells={}
        for metric,paper in zip(KEYS,PAPER[name]):
            history=[(r['source'],r['values'][metric]) for r in runs if metric in r['values']]
            p=None if paper is None else dict(zip(('mean','sd'),map(float,paper.split('±'))))
            cells[metric]={'paper':p,'paper_display':paper,'actual':{str(seed):actual[metric]} if metric in actual else {},
                           'archived':aggregate(history,paper) if paper else None,'verified_multiseed':False}
            if not paper:continue
            if name=='CPH':
                rounded=quant(Decimal(str(actual[metric])),history[0][1])
                cells[metric]['mixed_evidence_pair']=aggregate(history+[(f'实测 seed{seed}（舍入到原日志精度）',rounded)],paper)
            if name=='SSVM' and metric=='C-index':
                cells[metric]['seed_42_1_logs_only']=aggregate(history[:2],paper)
        models[name]={'checkpoint':'weights/'+filename,'verified_seed':seed,'seed_evidence':identity,'seeds':runs,
                      'metrics':cells,'comparison':NOTE[name],'complete_paper_multiseed_checkpoints':False}
    write_csv('files.csv',list(files[0]),files)
    write_csv('metrics.csv',list(allmetrics[0]),allmetrics)
    result={'table':8,'dataset':'Scania','split':'23550辆历史训练车的80/20内部车辆留出，18840训练、4710评估',
            'protocol':'随机快照，每车一次。C-index和TD-AUC使用4710辆车；RUL RMSE与MAE仅对发生事件的验证车辆。经典基线的IBS在历史输出为N/A。',
            'aggregation':'archived 对实际找到的日志值计算算术均值和样本标准差 (ddof=1)，十进制四舍五入 ROUND_HALF_UP 匹配论文位数；无编号日志的种子未知。每个模型仅有一个已验证权重，不报告实测多种子标准差。原始发表表的精确生成脚本未确认。',
            'models':models}
    (HERE/'表8经典.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':export()
