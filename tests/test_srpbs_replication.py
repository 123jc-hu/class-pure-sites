def test_srpbs_feature_alignment_and_study_splits(monkeypatch):
    from collections import Counter

    import numpy as np
    import srpbs_replication as t

    rows,x = t.source_data()
    kept = np.load(t.CACHE/'kept_roi.npy',allow_pickle=False)
    assert kept.shape==(190,) and kept.sum()==178 and x.shape==(1410,15753) and x.dtype==np.float32
    valid = rows.index[rows.exclude_reason.eq('') & rows.diag.isin([0,2,4])].to_numpy()
    for i in np.random.default_rng(50).choice(valid,5,replace=False):
        ts = np.load(t.CACHE/'ts_nogsr'/f'{rows.at[i,"participant_id"]}.npy',allow_pickle=False)
        corr = np.corrcoef(ts[:,kept],rowvar=False)
        expected = np.arctanh(np.clip(corr[np.triu_indices(178,1)],-.999999,.999999))
        np.testing.assert_allclose(x[i],expected,atol=1e-6,rtol=1e-6)

    for disease,spec in t.COHORTS.items():
        table,_ = t.cohort(rows,x,disease)
        meta = table.set_index('FILE_ID')
        assert set(table.diag)=={0,spec['diag']} and 'HKH' not in set(table.site)
        assert table.site.isin([*spec['mixed'],*spec['targets']]).all()
        for w in t.natural_plans(table,disease):
            j = w['job']
            assert set(j['train']).isdisjoint(j['test']) and j['standardizer_fit']==j['train']
            assert set(meta.loc[j['train']+j['test'],'site'])==set(spec['mixed'])|{j['pool']}
            if j['evaluation']=='LOSO':
                assert set(meta.loc[j['test'],'site'])=={j['held_site']}
                assert j['held_site'] not in set(meta.loc[j['train'],'site'])
                for tr,va in t.natural.inner_folds(table,j):
                    a,b = set(table.loc[tr,'FILE_ID']),set(table.loc[va,'FILE_ID'])
                    assert a.isdisjoint(b) and a|b==set(j['train']) and (a|b).isdisjoint(j['test'])

        primary,cross,controls,_ = t.construction_plans(table,disease)
        pure = [j for j in primary if j['arm']=='P']
        pairs = [(case,hc) for case in sorted(spec['cases']) for hc in sorted(set(spec['mixed'])-{case})]
        observed = [(j['asd_sites'][0],j['td_sites'][0]) for j in pure]
        assert observed==pairs*(spec['repeats']//len(pairs))
        assert set(Counter(observed).values())=={5 if disease=='MDD' else 7}
        for j in primary+cross+controls:
            train,test,reverse = (meta.loc[j[k]] for k in ('train','test','reverse'))
            assert set(train.site).isdisjoint(test.site) and set(reverse.site).isdisjoint(test.site)
            assert (set(train.site)|set(test.site)|set(reverse.site))==set(spec['mixed'])
            assert set(train.index).isdisjoint(test.index) and set(train.index).isdisjoint(reverse.index)
        for j in pure:
            train,reverse = meta.loc[j['train']],meta.loc[j['reverse']]
            labels = {j['asd_sites'][0]:1,j['td_sites'][0]:0}
            assert train.label.eq(train.site.map(labels)).all() and train.label.value_counts().to_dict()=={1:20,0:20}
            assert reverse.label.eq(1-reverse.site.map(labels)).all()
        by_key = {j['job_id']:j for j in cross}
        for j in cross+controls:
            added = meta.loc[j['bridge']]
            labels = {j['asd_sites'][0]:1,j['td_sites'][0]:0}
            expected = added.site.map(labels)
            assert added.label.eq(expected if j['method']=='S0' else 1-expected).all()
            assert len(added)==j['b']*(1+(j['direction']=='twoway'))
            assert set(added.index).isdisjoint(j['pure_train']+j['test']+j['reverse'])
            ref = by_key[j['C0_job_id']] if j['method']=='S0' else j
            assert set(j['reverse'])==set(j['original_reverse'])-set(ref['bridge'])

        target = spec['targets'][0]
        chosen = next(w for w in t.natural_plans(table,disease) if w['job']['pool']==w['job']['held_site']==target)
        training = table.index[table.FILE_ID.isin(chosen['job']['train'])].to_numpy()
        toy = np.random.default_rng(50).normal(size=(len(table),3))
        toy[table.site.eq(target)] += 1e6
        original = t.d.a.select_model

        def audit(x,y,indices,seed):
            np.testing.assert_array_equal(indices,training)
            fitted = original(x,y,indices,seed)
            np.testing.assert_allclose(fitted.best_estimator_.named_steps['scale'].mean_,x[training].mean(0),atol=1e-14)
            return fitted

        with monkeypatch.context() as patch:
            patch.setattr(t.d.a,'select_model',audit)
            output = t.d.fit_task(chosen,(table,toy))
        for fold in output['splits']:
            assert set(fold['train']+fold['validation'])==set(chosen['job']['train'])
            assert fold['standardizer_fit']==fold['train']
