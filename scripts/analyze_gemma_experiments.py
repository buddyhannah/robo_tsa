#!/usr/bin/env python3
"""Reproduce Gemma evaluation tables from saved JSONL; no model calls."""
import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path

METHODS = {'llm':'LLM','llm_kb':'LLM + KB','chunk_retrieval':'RAG 4000','nesy':'NeSy'}
METRICS = ('judge','question','item','success','formal_question','formal_item','recall')

def require(ok, message):
    if not ok:
        raise ValueError(message)

def metrics(rows, key):
    scores = [r['verdicts'][key] for r in rows if r['verdicts'][key]]
    if not scores:
        return None, None
    return (100*sum(s['question_correct'] for s in scores)/len(scores),
            100*sum(s['items_matched'] for s in scores)/sum(s['items_total'] for s in scores))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original', type=Path, default=Path('artifacts/eval/gemma27b_full_experiment'))
    p.add_argument('--improved', type=Path, default=Path('artifacts/eval/gemma27b_improved_full_experiment'))
    p.add_argument('--out', type=Path, default=Path('artifacts/eval/gemma_analysis'))
    a = p.parse_args()
    runs, failures = [], []
    reference = None
    for phase, root in [('original',a.original),('improved',a.improved)]:
        for run in range(1,4):
            for batch in ([''] if phase=='original' else ['standard','rag8000']):
                folder = root / f'run{run}' / batch
                rows = [json.loads(line) for line in (folder/'results.jsonl').read_text().splitlines() if line.strip()]
                summary = json.loads((folder/'summary.json').read_text())
                methods = {'chunk_retrieval':'RAG 8000'} if batch=='rag8000' else METHODS
                require(len(rows)==60*len(methods) and {r['baseline'] for r in rows}==set(methods), f'Unexpected batch: {folder}')
                for key, method in methods.items():
                    rs = [r for r in rows if r['baseline']==key]
                    gold = {r['id']:(r['question'],r['reference_answer'],r['verdicts']['gold']) for r in rs}
                    require(len(rs)==len(gold)==60 and sum(len(v[2]) for v in gold.values())==183, f'Bad counts: {folder} {key}')
                    if reference is None: reference = gold
                    require(gold==reference, f'Dataset mismatch: {folder} {key}')
                    require(all(r['score'] in (0,.5,1) for r in rs), 'Unexpected judge score')
                    require(all(r['verdicts']['converted_score']['items_total']==len(r['verdicts']['gold']) for r in rs), 'Bad denominator')
                    q,i = metrics(rs,'converted_score'); fq,fi = metrics(rs,'formal_score')
                    errors = sum(bool(r['error']) for r in rs)
                    recall = [r['meta']['retrieval_recall'] for r in rs if r.get('meta') and r['meta'].get('retrieval_recall') is not None]
                    d = dict(phase=phase,run=run,method=method,attempts=60,errors=errors,judge=100*st.mean(r['score'] for r in rs),question=q,item=i,success=100*(60-errors)/60,formal_question=fq,formal_item=fi,recall=100*st.mean(recall) if recall else None,correct_questions=sum(r['verdicts']['converted_score']['question_correct'] for r in rs),correct_items=sum(r['verdicts']['converted_score']['items_matched'] for r in rs),full_marks=sum(r['score']==1 for r in rs),judge_zero_correct=sum(r['score']==0 and r['verdicts']['converted_score']['question_correct'] for r in rs))
                    s=summary[key]
                    for actual, expected in [(d['judge']/100,s['average_score']),(q/100,s['converted']['question_accuracy']),(i/100,s['converted']['item_accuracy']),(errors,s['errors']),(d['full_marks'],s['full_marks'])]:
                        require(math.isclose(actual,expected,abs_tol=1e-9), f'Summary mismatch: {folder} {key}')
                    runs.append(d)
                    failures.extend(dict(phase=phase,run=run,method=method,id=r['id'],error=r['error']) for r in rs if r['error'])
    require(sum(r['attempts'] for r in runs)==1620,'Unexpected total')
    aggregates=[]
    for phase,method in dict.fromkeys((r['phase'],r['method']) for r in runs):
        group=[r for r in runs if (r['phase'],r['method'])==(phase,method)]
        d=dict(phase=phase,method=method)
        for k in METRICS:
            vals=[r[k] for r in group if r[k] is not None]
            d[k+'_mean']=st.mean(vals) if vals else None
            d[k+'_sd']=st.stdev(vals) if len(vals)>1 else None
        for k in ('attempts','errors','correct_questions','correct_items','full_marks','judge_zero_correct'):
            d[k]=sum(r[k] for r in group)
        aggregates.append(d)
    a.out.mkdir(parents=True,exist_ok=True)
    for name,data in [('per_run',runs),('aggregate',aggregates),('failures',failures)]:
        with (a.out/f'{name}.csv').open('w',newline='') as f:
            if data:
                w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    def fmt(d,k):
        return 'N/A' if d[k+'_mean'] is None else f"{d[k+'_mean']:.2f} ± {d[k+'_sd']:.2f}"
    lines=['# Gemma results','', 'Mean ± sample SD (%), three repetitions. Formal metrics exclude records without formal scores.','', '| Phase | Method | Judge | Question | Item | Execution | Formal question | Formal item | Recall | Errors |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for d in aggregates:
        lines.append('| '+' | '.join([d['phase'],d['method']]+[fmt(d,k) for k in METRICS]+[str(d['errors'])])+' |')
    lookup={(d['phase'],d['method']):d for d in aggregates}
    for title,left,right in [('NeSy before vs after',('original','NeSy'),('improved','NeSy')),('RAG 4000 vs 8000',('improved','RAG 4000'),('improved','RAG 8000'))]:
        lines += ['',f'## {title}','| Metric | Before | After | Change (pp) |','|---|---:|---:|---:|']
        for k in METRICS:
            x,y=lookup[left][k+'_mean'],lookup[right][k+'_mean']
            if x is not None and y is not None: lines.append(f'| {k} | {x:.2f} | {y:.2f} | {y-x:+.2f} |')
    lines += ['', 'These are descriptive statistics, not significance tests or independent generalization evidence. Judge disagreements require human review.']
    report='\n'.join(lines)+'\n'; (a.out/'report.md').write_text(report); print(report); print('Verified 1620 records; output:',a.out)

if __name__=='__main__':
    main()
