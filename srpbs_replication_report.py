"""T50 H1, paired construction metrics, and the prespecified R decisions."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import adhd200_replication_report as inherited
from abide_class_pure_sites_report import markdown
import srpbs_replication as task


def natural(t,pred,work,disease):
    spec = task.COHORTS[disease]
    primary = spec['targets'][0]
    mixed_age = t.loc[t.construction_eligible,'AGE_AT_SCAN']
    target_age = t.loc[t.site.eq(primary),'AGE_AT_SCAN']
    ages = [max(mixed_age.min(),target_age.min()),min(mixed_age.max(),target_age.max())]
    ages = [int(a) for a in ages]
    meta = t.set_index('FILE_ID')
    f = pred.loc[pred.part.eq('H')].copy()
    f['target'] = f.job_id.map({key:w['job']['pool'] for key,w in work.items() if w['part']=='H'})
    assert f.target.notna().all() and not f.duplicated(['target','method','repeat','FILE_ID']).any()
    for (target,_,_),g in f.groupby(['target','method','repeat']):
        assert set(g.FILE_ID)==set(t.loc[t.construction_eligible|t.site.eq(target),'FILE_ID'])
    main = f.loc[f.target.eq(primary)]
    start = main.loc[main.repeat.lt(20)]
    demographics = meta.loc[start.FILE_ID].reset_index(drop=True)
    groups = [('main',main),('secondary',f.loc[f.target.ne(primary)]),
              ('age_overlap',start.iloc[demographics.AGE_AT_SCAN.between(*ages).to_numpy()]),
              ('male',start.iloc[demographics.SEX.eq(1).to_numpy()]),
              ('FD_le_0.2',start.iloc[demographics.func_mean_fd.le(.2).to_numpy()])]
    records = []
    for name,scope in groups:
        for (target,evaluation,r),g in scope.groupby(['target','method','repeat']):
            mixed = g.site.isin(spec['mixed'])
            positive = mixed&g.label.eq(1)
            for contrast,negative in [('target_HC',g.site.eq(target)&g.label.eq(0)),('mixed_HC',mixed&g.label.eq(0))]:
                chosen = g.loc[positive|negative]
                sens = chosen.loc[chosen.label.eq(1),'prediction'].mean()
                specificity = 1-chosen.loc[chosen.label.eq(0),'prediction'].mean()
                records.append(dict(analysis=name,target=target,evaluation=evaluation,repeat=r,contrast=contrast,
                    n_cases=int(positive.sum()),n_HC=int(negative.sum()),AUC=roc_auc_score(chosen.label,chosen.score),
                    Acc=chosen.prediction.eq(chosen.label).mean(),Sens=sens,Spec=specificity,BA=(sens+specificity)/2))
    raw = pd.DataFrame(records)
    keys = ['analysis','target','evaluation','contrast','n_cases','n_HC']
    auc = inherited.summarize(raw,keys,'AUC').rename(columns={'mean':'mean_AUC'}).merge(
        raw.groupby(keys,as_index=False)[['Acc','Sens','Spec','BA']].mean(),on=keys,validate='one_to_one')
    gaps = []
    for (analysis,target),g in raw.groupby(['analysis','target']):
        held = g.loc[g.evaluation.eq('LOSO')].set_index('contrast').AUC
        subject = g.loc[g.evaluation.eq('subject')].pivot(index='repeat',columns='contrast',values='AUC')
        assert len(subject)==(50 if analysis=='main' else 20)
        difference = subject-held
        gaps.extend(dict(analysis=analysis,target=target,repeat=r,target_drop=v.target_HC,
                         mixed_drop=v.mixed_HC,DiD=v.target_HC-v.mixed_HC) for r,v in difference.iterrows())
    did = pd.DataFrame(gaps)
    summary = inherited.summarize(did.melt(id_vars=['analysis','target','repeat'],var_name='quantity'),
                                  ['analysis','target','quantity'],'value')
    return raw,auc,did,summary,ages


def reference_did(did,disease):
    ref = task.REPO/'outputs'
    adhd = pd.read_csv(ref/'T17A/stage2/DiD_table.csv').query('analysis=="main" and quantity=="DiD"').iloc[0]
    abide = pd.read_csv(ref/'T15B/addendum1/auc_summary.csv').query('cohort=="all" and comparison=="DiD"').iloc[0]
    here = did.query('analysis=="main" and quantity=="DiD"').iloc[0]
    return pd.DataFrame([
        [disease,here.target,'HC',here['mean'],here.range_low,here.range_high],
        ['ADHD-200','WashU','HC',adhd['mean'],adhd.range_low,adhd.range_high],
        ['ABIDE-II','KUL_3','ASD',abide.drop_or_DiD_mean,abide.drop_or_DiD_p025,abide.drop_or_DiD_p975],
        ['ABIDE-I','无对应天然纯站点','',np.nan,np.nan,np.nan]],
        columns=['dataset','target','target_label','DiD','p025','p975'])


def report(disease,t):
    out = task.OUT/disease
    inherited.OUT = out
    cfg = json.loads((out/'config.json').read_text())
    spec = task.COHORTS[disease]
    work = {w['task_id']:w for w in map(json.loads,(out/'splits.jsonl').read_text().splitlines())}
    pred = pd.read_csv(out/'predictions.csv',dtype={'FILE_ID':str},float_precision='round_trip')
    pred['SEX'] = t.set_index('FILE_ID').loc[pred.FILE_ID,'SEX'].to_numpy()
    done = pd.read_csv(out/'completed.csv',float_precision='round_trip')
    check = inherited.verify(cfg,work,pred,done,t,jobs=cfg['jobs'],repeats=spec['repeats'])
    raw,auc,did,did_table,ages = natural(t,pred,work,disease)
    runs,main,pair,estimates,lt,feasible = inherited.construction(pred,done,work,repeats=spec['repeats'],
                                                                 n_test_sites=len(spec['mixed'])-2)
    judge = inherited.criteria(did_table,pair,estimates,lt,target=spec['targets'][0])
    comparison = inherited.comparison(runs,pair,estimates,lt).rename(columns={'ADHD200_k1':f'{disease}_k1'})
    prior = pd.read_csv(task.REPO/'outputs/T17A/stage2/ABIDE_comparison.csv')
    comparison = comparison.merge(prior[['part','cell','metric','ADHD200_k1']],on=['part','cell','metric'],validate='one_to_one')
    assert len(comparison)==len(prior)
    did_ref = reference_did(did_table,disease)
    for name,f in [('natural_repeat_auc',raw),('DiD_repeats',did),('summary_natural_auc',auc),
                   ('summary_DiD',did_table),('summary_criteria',judge),('summary_comparison',comparison),
                   ('summary_DiD_comparison',did_ref)]:
        f.to_csv(out/f'{name}.csv',index=False)
    (out/'ABIDE_comparison.csv').unlink()
    for name in ('main_table','paired_differences','L_table','performance_summary','performance_correlations',
                 'S0_available_repeats','C_matched_main_table'):
        (out/f'{name}.csv').rename(out/f'summary_{name}.csv')
    task.dump(out/'verification.json',check)
    counts = t.groupby('site',sort=True).label.value_counts().unstack(fill_value=0).rename(columns={0:'HC',1:disease}).reset_index()
    counts.to_csv(out/'summary_site_counts.csv',index=False)
    text = f'# T50 SRPBS {disease}\n\n'+markdown(judge)+'\n\n'
    text += '## 数据与天然对照站点\n\n'+markdown(counts)+'\n\n'
    text += '只纳入 HC 和目标诊断。纯对照指本任务分析集只包含该站点的 HC。ATT 只有 12 名 HC，低于次要分析门槛。HKH 排除。LOSO 各留一站点，内层种子固定 0。\n\n'
    text += f'年龄敏感性按目标站点与混合站点合并后的年龄范围交集 [{ages[0]}, {ages[1]}] 岁筛选。'
    text += '性别取男性，头动取 mean FD ≤ 0.2。敏感性使用前 20 个种子的既有折外预测，人数见下表。范围是重复的 2.5%–97.5% 分位数。\n\n'
    text += markdown(auc)+'\n\n'+markdown(did_table)+'\n\n'
    text += '## 构造设计\n\n'+markdown(main.loc[main.metric.isin(inherited.AUC[:3])])+'\n\n'
    text += markdown(estimates)+'\n\n'+markdown(feasible)+'\n\n'+markdown(pair)+'\n\n'+markdown(lt)+'\n\n'
    text += 'E_subj 以五个外折 AUC 等权均值判读。C0 − S0 使用同一反向集，仅保留可配对重复。病例为正类。\n\n'
    text += '## 与既有结果并列\n\n'+markdown(did_ref.fillna(''))+'\n\n'
    text += 'KUL_3 是天然病例集合，与本任务目标站点方向不同。构造对照均为描述性比较。ABIDE-I 与 ABIDE-II 取 k=2，ADHD-200 与 SRPBS 取 k=1。论文 B 此前报告的 SRPBS 留一站点 AUC 总体水平为 MDD .61、SZ .79。\n\n'
    text += markdown(comparison)+'\n\n'
    text += f'已核对 {check["jobs"]} 个作业的逐人结果、名单及内层隔离。逐人文件只保留在本地。\n'
    (out/'REPORT.md').write_text(text)
    task.dump(out/'config.json',cfg|dict(stage='complete',age_overlap=ages))
    print(f'REPORT_COMPLETE {disease}',flush=True)


if __name__=='__main__':
    rows,x = task.source_data()
    for disease in task.COHORTS:
        report(disease,task.cohort(rows,x,disease)[0])
