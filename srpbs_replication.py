"""T50 SRPBS cohorts and fixed designs using the T17-A estimators."""
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
import json
import sys

REPO = Path(__file__).resolve().parent
sys.path.insert(0,str(REPO))

import numpy as np
import pandas as pd

import adhd200_replication as d
import natural_pure_collections as natural
from design_rule_baselines import leakage

CACHE = Path('/home/cdd/datasets_cache/SRPBS_derived/T21')
SUBJECTS = Path('/home/cdd/RSVP/ASD-fMRI2/outputs/T21/subjects.csv')
OUT = REPO/'outputs/T50'
WORKERS = 4
LOCAL_COLS = ['FILE_ID','SITE_ID','site','label']
COHORTS = {
    'MDD':dict(diag=2,mixed=['COI','HUH','UTO','HRC','KUT'],cases=['COI','HUH','UTO'],
               targets=['SWA','KTT','ATV','CIN'],repeats=60),
    'SZ':dict(diag=4,mixed=['KTT','KUT','UTO','SWA'],cases=['KTT','KUT','UTO'],
              targets=['COI','HUH','HRC','ATV','CIN'],repeats=63),
}


def source_data():
    assert sys.flags.isolated
    rows = pd.read_csv(SUBJECTS,keep_default_na=False)
    x = np.load(CACHE/'features_nogsr.npy',allow_pickle=False,mmap_mode='r')
    assert len(rows)==len(x) and rows.participant_id.is_unique
    return rows,x


def cohort(rows,x,disease):
    spec = COHORTS[disease]
    keep = rows.exclude_reason.eq('')&rows.diag.isin([0,spec['diag']])&rows.site.isin(spec['mixed']+spec['targets'])
    t = rows.loc[keep].reset_index(drop=True)
    return t.assign(FILE_ID=t.participant_id,SITE_ID=t.site,label=t.diag.ne(0).astype(int),
                    DX_GROUP=np.where(t.diag.eq(0),2,1),SEX=t.sex,AGE_AT_SCAN=t.age,func_mean_fd=t.mean_fd,
                    construction_eligible=t.site.isin(spec['mixed'])),x[keep.to_numpy()]


def natural_plans(t,disease):
    spec = COHORTS[disease]
    work = []
    for i,target in enumerate(spec['targets']):
        pool = t.loc[t.site.isin(spec['mixed']+[target])]
        for j in natural.pool_plans(pool,target,50 if i==0 else 20):
            j.update(reverse=[],k=0,n=0,arm='F',no_zero_roi=False)
            work.append(dict(part='H',method=j['evaluation'],task_id=j['job_id'],job=j))
    return work


def construction_plans(t,disease):
    spec = COHORTS[disease]
    # T12-A accepts (HC, case); T50 enumerates in (case, HC) order.
    pairs = [(hc,case) for case,hc in product(sorted(spec['cases']),sorted(spec['mixed'])) if case!=hc]
    return d.construction_plans(t,site_pairs=pairs,repeats=spec['repeats'])


def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def prepare(t,disease):
    primary,cross,control,feasible = construction_plans(t,disease)
    work = natural_plans(t,disease)+d.construction_tasks(primary,cross,control)
    index = pd.Index(t.FILE_ID)
    for j in cross:
        for _,va in d.m.inner_folds(t,index.get_indexer(j['train']),j['seed'],min(5,j['b'])):
            held = t.loc[va]
            assert len(d.m.pairs(held.label.to_numpy(),held.site.to_numpy())[0])>0,j['job_id']
    path = OUT/disease
    path.mkdir()
    (path/'splits.jsonl').write_text(''.join(json.dumps(w)+'\n' for w in work))
    t[LOCAL_COLS+['construction_eligible']].to_csv(path/'subjects.csv',index=False)
    pd.DataFrame(feasible).to_csv(path/'S0_feasibility.csv',index=False)
    l_rows = [dict(method='B0' if j['arm']=='P' else 'C0',repeat=j['repeat'],k=1,
                   b=j.get('b',0),direction=j.get('direction','none'),L=leakage(t,index.get_indexer(j['train'])))
              for j in [*(j for j in primary if j['arm']=='P'),*(j|dict(arm='C0') for j in cross)]]
    pd.DataFrame(l_rows).to_csv(path/'L_repeats.csv',index=False)
    spec = COHORTS[disease]
    sources = ['srpbs_replication.py','srpbs_replication_report.py',*d.SOURCES,
               'natural_pure_collections.py','docs/tasks/T50_srpbs_replication.md','tests/test_srpbs_replication.py']
    inputs = [SUBJECTS,CACHE/'features_nogsr.npy',CACHE/'kept_roi.npy',path/'splits.jsonl',
              REPO/'outputs/T17A/stage2/ABIDE_comparison.csv',REPO/'outputs/T17A/stage2/DiD_table.csv',
              REPO/'outputs/T15B/addendum1/auc_summary.csv']
    dump(path/'config.json',dict(task='T50',stage='prepared',disease=disease,design=spec,jobs=len(work),
        workers=WORKERS,process_limit=6,blas_threads=1,LR_C=d.a.GRID,L3_C=d.m.GRID,
        seeds=dict(main=list(range(50)),natural_secondary=list(range(20)),LOSO=0,
            construction=list(range(spec['repeats'])),bridge='[repeat,1,3]',same_class='[repeat,1,4]'),
        sensitivity='Reuse OOF/LOSO predictions. Pooled mixed-site and target age range intersection; sex=1; mean_fd<=0.2',
        source_sha256={p:d.digest(REPO/p) for p in sources},input_sha256={str(p):d.digest(p) for p in inputs}))
    assert len({w['task_id'] for w in work})==len(work)
    return work


def train(item):
    disease,w = item
    return disease,d.fit_task(w,DATA[disease])


def parallel(work):
    with get_context('fork').Pool(WORKERS) as pool:
        for disease,result in pool.imap_unordered(train,work):
            d.old.OUT = OUT/disease
            d.old.save(result,prediction_columns=LOCAL_COLS)
            row = result['done']
            print(f"TRAIN_DONE {disease}/{row['job_id']} seconds={row['seconds']:.3f}",flush=True)


def timing():
    work = [(disease,w) for disease,(t,_) in DATA.items() for w in prepare(t,disease)]
    groups = {}
    for item in work:
        disease,w = item
        groups.setdefault((disease,*d.time_group(w)),[]).append(item)
    pilot = [item for rows in groups.values() for item in (rows[0],rows[len(rows)//3])]
    print(f'START T50 timing jobs={len(pilot)}',flush=True)
    tick = perf_counter()
    parallel(pilot)
    elapsed = perf_counter()-tick
    points = {}
    for disease in DATA:
        done = pd.read_csv(OUT/disease/'completed.csv').set_index('job_id')
        seconds = {part:0. for part in ('natural','construction')}
        for group,rows in groups.items():
            if group[0]!=disease:
                continue
            completed = [w['task_id'] for _,w in rows if w['task_id'] in done.index]
            part = 'natural' if group[1]=='H' else 'construction'
            seconds[part] += float(done.loc[completed,'seconds'].mean())*(len(rows)-len(completed))/WORKERS
        points[disease] = dict(remaining_seconds=seconds,pilot_jobs=len(done),
                               jobs=sum(label==disease for label,_ in work))
    point = elapsed+sum(sum(v['remaining_seconds'].values()) for v in points.values())+120
    result = dict(pilot_seconds=elapsed,pilot_jobs=len(pilot),point_hours=point/3600,cohorts=points,pilot_reused=True)
    dump(OUT/'timing.json',result)
    print('TIMING_COMPLETE '+json.dumps(result),flush=True)


def run():
    assert json.loads((OUT/'timing.json').read_text())['point_hours']<=3
    remaining = []
    for disease in DATA:
        path = OUT/disease
        cfg = json.loads((path/'config.json').read_text())
        for section in ('source_sha256','input_sha256'):
            for name,expected in cfg[section].items():
                assert d.digest(REPO/name)==expected,name
        work = list(map(json.loads,(path/'splits.jsonl').read_text().splitlines()))
        done = set(pd.read_csv(path/'completed.csv').job_id)
        assert len(work)==cfg['jobs'] and done<={w['task_id'] for w in work}
        remaining.extend((disease,w) for w in work if w['task_id'] not in done)
    print(f'START T50 main remaining_jobs={len(remaining)}',flush=True)
    tick = perf_counter()
    parallel(remaining)
    elapsed = perf_counter()-tick
    for disease in DATA:
        path = OUT/disease/'config.json'
        dump(path,json.loads(path.read_text())|dict(stage='training_complete',formal_seconds=elapsed))
    print(f'ALL_TRAINING_COMPLETE seconds={elapsed:.1f}',flush=True)


if __name__=='__main__':
    rows,x = source_data()
    DATA = {disease:cohort(rows,x,disease) for disease in COHORTS}
    {'timing':timing,'run':run}[sys.argv[1]]()
