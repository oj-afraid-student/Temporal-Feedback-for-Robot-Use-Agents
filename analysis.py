"""Run with Python 3.9+ from any directory. Use --extract only beside trajectories/."""
import csv, json, sys, statistics
from pathlib import Path
root=Path(__file__).resolve().parent
file=root/'pairs.csv'
if '--extract' in sys.argv:
    paths=sorted((root.parent/'trajectories'/'IEEF').rglob('turns.jsonl'))
    assert len(paths)==8
    with file.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['task','pair','planned','applied','delta'])
        for p in paths:
            ds=[json.loads(line) for line in p.open(encoding='utf8')]
            for t,(x,y) in enumerate(zip(ds,ds[1:]),1):
                e=x['execution']
                assert e['env_step_end']==y['observation']['env_step']
                d=max(y['observation']['state'][h+'_gripper']-x['observation']['state'][h+'_gripper'] for h in ('left','right'))
                w.writerow([p.relative_to(root.parent/'trajectories'/'IEEF').parts[0],t,e['planned_waypoints'],e['executed_waypoints'],d])
tasks={}
for r in csv.DictReader(file.open()):
    tasks.setdefault(r['task'],[]).append(r)
counts=[0]*100
gaps=[]
tot=[0]*7
for name,rows in tasks.items():
    n=len(rows)
    E=[int(r['pair']) for r in rows if float(r['delta'])>=.15]
    C={int(r['pair']) for r in rows if int(r['planned'])>20 and int(r['applied'])==20}
    m=len(E)
    gaps.extend(y-x for x,y in zip(E,E[1:]))
    for k in range(100):
        S={1+((100*j+k)*n)//(100*m) for j in range(m)}
        counts[k]+=len(S.intersection(E))
        if k==50:
            v=[n,m,len(C),len(C.intersection(E)),len(S.intersection(E)),sum(any(abs(t-s)<=1 for s in S) for t in E),sum(float(r['delta'])>=.2 for r in rows)]
            print(name,v)
            tot=[x+y for x,y in zip(tot,v)]
print('pairs,events,caps,both,exact,near,threshold0.20',tot)
print('phase mean',sum(counts)/len(counts))
print('phase sweep min median max',min(counts),statistics.median(counts),max(counts))
print('gaps count min median max',len(gaps),min(gaps),statistics.median(gaps),max(gaps))
for g in ['IEEF','official_baseline']:
    rows=[r for r in csv.DictReader((root/'audit.csv').open()) if r['group']==g]
    print(g,{k:sum(float(r[k]) for r in rows) for k in ['score','calls','turns','applied','short','cap','log_lines']})

