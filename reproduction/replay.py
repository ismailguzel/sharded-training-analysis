"""Offline analysis of the de-identified snapshot, standard Python 3.9+."""
import csv
import hashlib
import json
from collections import defaultdict
from math import expm1, isclose, log, sqrt
from pathlib import Path
from statistics import geometric_mean as gm, mean, stdev

root = Path(__file__).resolve().parents[1] / 'data'
if not __debug__:
    raise RuntimeError("Run with assertions enabled")
for line in (root/'SHA256SUMS').read_text().splitlines():
    expected, name = line.split()
    if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:
        raise ValueError('Digest mismatch: '+name)


def read(name):
    folder = root/'mn5' if name == 'diagnostics.json' else root
    return json.loads((folder/name).read_text())


def rows(name):
    platforms = ['truba'] if name.startswith('truba-') else ['mn5', 'truba']
    result = []
    for platform in platforms:
        with (root/platform/name).open(newline='') as f:
            result.extend(csv.DictReader(f))
    if name == 'conditions.csv':
        # The four Gemma scale blocks were appended after TRUBA in the frozen archive.
        result.sort(key=lambda row: row['series'] == 'g8')
    return result


def pc(r):
    return 100*(r-1)


def report(label, values, interval=False):
    changes = list(map(pc,values))
    omit = [pc(gm(values[:i]+values[i+1:])) for i in range(len(values))]
    print(label,'change, range, negative count, omit-one range, block effects:',
          *(f'{x:+.2f}' for x in (pc(gm(values)),min(changes),max(changes))),
          f'{sum(x<0 for x in changes)}/{len(values)}',
          *(f'{x:+.2f}' for x in (min(omit),max(omit))), [round(c,4) for c in changes])
    if interval:
        z = list(map(log,values))
        # Student 0.975 quantiles for 2 and 3 degrees of freedom
        radius = {3:4.30265272975,4:3.18244630528}[len(z)]*stdev(z)/sqrt(len(z))
        print('95% model interval',*(round(100*expm1(mean(z)+sign*radius),2) for sign in (-1,1)))


def ratios(blocks,a,b):
    return [v[a]/v[b] for v in blocks]


def threshold(label, values):
    print(label,'savings >= 1% and >= 2%:',
          *(sum(pc(r)<=-cut for r in values) for cut in (1,2)), 'of',len(values))


proto = read('protocol.json')
steps = defaultdict(list)
for r in rows('rank0_steps.csv'):
    steps[r['allocation'],r['condition']].append(r)
groups, peaks, positions = defaultdict(dict), defaultdict(list), {}
for r in rows('conditions.csv'):
    name, n, length = r['series'],int(r['gpus']),int(r['tokens'])
    block, k = r['allocation'],r['condition']
    t, peak = float(r['seconds']),float(r['peak_gib'])
    if r['included']=='0':
        assert block=='v16-16-4096-3'
        continue
    if name in ('truba','b16'):
        logrows = steps.pop((block,k))
        assert [int(i['step']) for i in logrows]==list(range(80))
        assert isclose(mean(float(i['seconds']) for i in logrows[10:40]+logrows[50:]),t)
        assert max(float(i['peak_gib']) for i in logrows)==peak
    key = name,n,length
    assert (block,k) not in positions and t>0 and peak>0
    positions[block,k] = int(r['order'])
    groups[key].setdefault(block,{})[k] = t
    peaks[key,k].append(peak)
assert not steps
summaries = {}
for key,allocations in groups.items():
    name,n,length = key
    b = list(allocations.values())
    print('\n',key,len(b),'allocations')
    for block,r in allocations.items():
        assert sorted(positions[block,k] for k in r)==list(range(1,len(r)+1))
        if name in ('m16','v16'):
            spec = proto['design'][str(length)][int(block.split('-')[-1])-1]
            assert list(r)==spec['order']
            l,x = [spec['hsdp4'][p] for p in 'LX']
            assert list(map(set,zip(*l)))==list(map(set,zip(*x)))
            for mat,w in ((l,1),(x,2)):
                assert sorted(sum(mat,[]))==list(range(n))
                assert all(len(row)==4 and len({j//4 for j in row})==w for row in mat)
        print(block,' '.join(r))
    print('Case, seconds, run range, global and per-GPU tokens/s, peak GiB')
    out = summaries[key] = {}
    for k in dict.fromkeys(k for r in b for k in r):
        ts = [v[k] for v in b if k in v]
        assert len(ts)==(3 if name=='truba' else len(b))
        t = out[k] = (mean if name=='truba' else gm)(ts)
        print(k,f'{t:.3f} [{min(ts):.2f},{max(ts):.2f}] {8*n*length/t:.0f} {8*length/t:.0f} {max(peaks[key,k]):.2f}')
    if name in ('m16','v16'):
        e,d = (ratios(b,'X-'+p,'L-'+p) for p in 'ED')
        report('E',e)
        report('D',d)
        mult = [x/y for x,y in zip(d,e)]
        report('Interaction',mult,True)
        add = [(r['X-D']-r['L-D'])-(r['X-E']-r['L-E']) for r in b]
        print('Seconds',mean(add),min(add),max(add),add)
        print('Block, interaction %, launch position contrast, early/late choice')
        for (a,r),v in zip(allocations.items(),mult):
            pos = positions[a,'X-D']-positions[a,'L-D']-positions[a,'X-E']+positions[a,'L-E']
            print(a,pc(v),pos,min(('FSDP2','L-E'),key=r.get),min(('FSDP2','L-D'),key=r.get))
        rankings = [sorted(('L-E','L-D','HSDP8-E','HSDP8-D','FSDP2'),key=r.get) for r in b]
        print('Rankings', rankings)
        print('HSDP8-D second',sum(row[1]=='HSDP8-D' for row in rankings),'of',len(b))
        print('Choice reversal',sum(r['L-D']<r['FSDP2']<r['L-E'] for r in b),'of',len(b))
        for x,y in [('L-D','HSDP8-D'),('X-D','X-E')]:
            report(x+'/'+y,ratios(b,x,y))
    if name in ('m16','v16','m8'):
        for x,y in [('L-D','FSDP2'),('L-E','FSDP2'),('L-D','L-E')]:
            report(x+'/'+y,ratios(b,x,y))
        threshold('L-D/F',ratios(b,'L-D','FSDP2'))
        if name=='v16' and length==4096:
            keep=[r for label,r in allocations.items() if not label.endswith('-4')]
            assert len(keep)==2
            for c in ('L-E','L-D'):
                print('Omit Gemma block 4', c, pc(gm(ratios(keep,c,'FSDP2'))))
    if name=='wiki':
        real,synth = (ratios(b,w+'-L-D',w+'-FSDP2') for w in ('real','synthetic'))
        for w,v in [('real',real),('synthetic',synth)]:
            report(w,v,True)
            threshold(w,v)
            savings = [r[w+'-FSDP2']-r[w+'-L-D'] for r in b]
            print('Seconds saved per update',savings,'mean',mean(savings),'GPU-hours per 1000 updates',mean(savings)*n*1000/3600)
            print('Ratio by strategy order (F first, L-D first)',pc(gm(v[::2])),pc(gm(v[1::2])))
        report('Ratio of ratios',[x/y for x,y in zip(real,synth)],True)
    if name in ('b16','b32'):
        for x,y in ('HF','AK'):
            report(x+'/'+y,ratios(b,x,y))
            print('By order',*[pc(gm([r[x]/r[y] for a,r in allocations.items()
                                      if (positions[a,x]<positions[a,y])==first])) for first in (True,False)])
            print('Ratio of arithmetic means',pc(mean(r[x] for r in b)/mean(r[y] for r in b)))
    if name=='truba' and n>8:
        for x,y in [('s5_hsdp8','s3_fsdp2'),('s1_zero3','s2_zero3_nooverlap'),('s5_hsdp8','s4_hsdp4')]:
            print(x,y,pc(out[x]/out[y]))
for first,last,n in [('m8','m16',8),('b16','b32',16),('truba','truba',16)]:
    for k,t in summaries[first,n,4096].items():
        print('Weak scaling',first,last,k,100*t/summaries[last,n*2,4096][k])
diag = read('diagnostics.json')
for pol in 'ED':
    l,x = [diag['qwen']['cases'][layout+'-'+pol] for layout in 'LX']
    for k in l:
        if k.startswith('logical'):
            assert l[k]==x[k]
            print(pol,k,l[k])
    for case in (l,x):
        a = case['profiled_rank_mean_seconds_per_step']
        assert isclose(a['window_s'],a['compute_s']+a['comm_exposed_s']+a['idle_s'])
        assert isclose(a['comm_total_s'],a['comm_exposed_s']+a['comm_overlapped_s'])
        print('Profile components', a)
    print(pol,'exposed s',*[r['profiled_rank_mean_seconds_per_step']['comm_exposed_s'] for r in (l,x)])
for k,v in diag['zero'].items():
    print(k,'exposed s',v['exposed_s']/len(v['steps']))
for k in ('parameter_max_error','gradient_max_error','relative_update_error'):
    print('FP32',k,max(v[k] for v in diag['qwen_fp32']))
print('Gemma FP32',read('versions.json')['preflight']['gemma']['fp32'])

# Historical TRUBA campaign. Join distinct launches only by configuration and scale.
matched = {r['allocation'] for r in rows('truba-match.csv') if int(r['same_nodes'])}
timing, subset, kernels, calls = [defaultdict(list) for _ in range(4)]
def cell(r):
    return int(r['gpus']),r['condition']
for r in rows('conditions.csv'):
    if r['series']=='truba':
        timing[cell(r)].append(float(r['seconds']))
        if r['allocation'] in matched:
            subset[cell(r)].append(float(r['seconds']))
for r in rows('truba-ranks.csv'):
    v = {k:float(x) for k,x in r.items() if k.endswith('_s') or k=='overlap_efficiency'}
    assert isclose(v['window_s'],v['compute_s']+v['comm_exposed_s']+v['idle_s'])
    assert isclose(v['comm_total_s'],v['comm_overlapped_s']+v['comm_exposed_s'])
    assert isclose(v['overlap_efficiency'],v['comm_overlapped_s']/v['comm_total_s'])
    kernels[cell(r)].append((int(r['rank']),v))
for r in rows('truba-counts.csv'):
    assert int(r['bytes'])==int(r['elements'])*{4:8,7:4,8:8,9:2}[int(r['dtype'])]
    calls[cell(r)].append((r['collective'],int(r['nranks']),int(r['dtype']),int(r['calls']),int(r['bytes'])))
assert len(timing)==17 and len(matched)==33 and len(subset)==15
volume = {}
print('TRUBA N condition, mean min max SD, normalized volume, C exposed overlap% NCCL residual, exposed range, efficiency vs smallest N')
for r in rows('truba-volume.csv'):
    key=cell(r)
    n,k=key
    assert [j for j,v in kernels[key]]==list(range(n))
    assert len(timing[key])==3
    def avg(field):
        return mean(v[field] for _,v in kernels[key])/10
    ex = [v['comm_exposed_s']/10 for _,v in kernels[key]]
    parts = defaultdict(int)
    for op,size,dtype,count,num in calls[key]:
        parts[op]+=num
    assert sum(parts.values())==int(r['corrected_logged_bytes'])
    # Apply the threshold to each operation, then use the logged group sizes.
    def factor(op,m):
        return {'AllGather':m-1,'ReduceScatter':m-1,'AllReduce':2*(m-1)/m,'Broadcast':(m-1)/m}[op]
    bus=sum(num*factor(op,m) for op,m,_,_,num in calls[key] if parts[op]>=1e9)
    assert isclose(bus/1e12,float(r['bus_TB']),rel_tol=1e-12)
    v=bus/(80*n*1e9)
    assert isclose(v,float(r['bus_GB_per_rank_iter']),rel_tol=1e-12)
    volume[key]=sum(parts.values()),bus,v
    ts=timing[key]
    eff=mean(timing[16 if k=='s5_hsdp8' else 8,k])/mean(ts)
    print(n,k,*(f'{x:.5f}' for x in [mean(ts),min(ts),max(ts),stdev(ts),v,avg('compute_s'),
          mean(ex),100*mean(v['overlap_efficiency'] for _,v in kernels[key]),avg('comm_total_s'),avg('idle_s'),min(ex),max(ex),100*eff]))
assert set(timing)==set(volume)==set(kernels)==set(calls)
for n in (8,16,32):
    on,off=(n,'s1_zero3'),(n,'s2_zero3_nooverlap')
    assert sorted(calls[on])==sorted(calls[off])
    assert min(timing[on])>max(timing[off])
    assert max(timing[n,'s4_hsdp4'])<min(timing[n,'s6_zero2'])
    assert min((k for k in timing if k[0]==n),key=lambda k: mean(timing[k]))[1]=='s4_hsdp4'
    assert min((k for k in volume if k[0]==n),key=lambda k: volume[k][-1])[1]=='s6_zero2'
    ref=mean(timing[n,'s4_hsdp4'])
    print('on/off, Z2/H4, H8/H4 (%)',n,pc(mean(timing[on])/mean(timing[off])),
          pc(mean(timing[n,'s6_zero2'])/ref),pc(mean(timing[n,'s5_hsdp8'])/ref) if n>8 else None)
def fit(keys,times,i):
    x=[volume[key][i] for key in keys]
    y=[mean(times[key]) for key in keys]
    dx=[a-mean(x) for a in x]
    dy=[a-mean(y) for a in y]
    return sum(a*b for a,b in zip(dx,dy))**2/(sum(a*a for a in dx)*sum(b*b for b in dy))
for keys,times in [(timing,timing),(subset,timing),(subset,subset)]:
    print('R2 raw, bus, normalized',*(fit(keys,times,i) for i in range(3)))
print('Matched F scaling',100*mean(subset[8,'s3_fsdp2'])/mean(subset[32,'s3_fsdp2']))

# Concatenated to the reviewed replay.py by build_supplement.py.
print('Planned meshes only. r(slot) denotes a symbolic global rank.')
seen=set()
for length, plans in proto['design'].items():
    assert len(plans)==4
    for plan in plans:
        partner={x:y for a,b in plan['node_pairing'] for x,y in ((a,b),(b,a))}
        assert sorted(partner)==list(range(4))
        L,X=(plan['hsdp4'][w] for w in 'LX')
        assert L==[list(range(4*i,4*i+4)) for i in range(4)]
        assert X==[row[:2]+L[partner[i]][2:] for i,row in enumerate(L)]
        for layout in (L,X):
            for row in layout:
                assert [slot%4 for slot in row]==list(range(4))
            for j,col in enumerate(zip(*layout)):
                assert set(col)==set(range(j,16,4))
        pairing=tuple(partner[i] for i in range(4))
        if pairing not in seen:
            print('Pairing',plan['node_pairing'])
            for i,row in enumerate(X):
                for j,slot in enumerate(row):
                    print('X row',i,'slot',slot,f'r({slot})','shard index',j,
                          'replica slots',[q[j] for q in X])
        seen.add(pairing)
assert len(seen)==3
print('Reduced FP32 X pilot, distinct block, schedule and accumulation count')
print(sorted({(r['block'],r['case'],r['gas']) for r in read('diagnostics.json')['qwen_fp32']
              if r['case'].startswith('X-')}))
for model in ('m16','v16'):
    for length in (2048,4096):
        series=groups[model,16,length]
        ratios_screen=[]
        order_split=defaultdict(list)
        for label,row in sorted(series.items()):
            f,e,d=(row[k] for k in ('FSDP2','L-E','L-D'))
            ratio=min(f,e)/min(f,e,d)
            ratios_screen.append(ratio)
            early,late=[positions[label,k]-positions[label,'FSDP2'] for k in ('L-E','L-D')]
            order_split[early>0].append(e/f)
            print(label,'screen excess (%)',round(pc(ratio),2),'E-F,D-F positions',early,late)
        print('Table 7',model,length,'estimate/min/max (%)',
              *[round(pc(g(ratios_screen)),2) for g in (gm,min,max)],
              'positive',sum(q>1 for q in ratios_screen),'of',len(series))
        for first,values in sorted(order_split.items()):
            print('F precedes L-E',first,'n',len(values),'L-E/F (%)',round(pc(gm(values)),2))

# Four local-only Gemma allocations at eight GPUs. The reference at 16 GPUs
# comprises three complete allocations, with no matching across scales.
g8 = groups['g8',8,4096]
assert sorted(g8)==[f'g8-8-4096-{i}' for i in range(1,5)]
assert all(set(v)=={'FSDP2','L-E','L-D'} for v in g8.values())
assert len(groups['v16',16,4096])==3
for num,den in [('L-D','FSDP2'),('L-E','FSDP2'),('L-D','L-E')]:
    report('Gemma 8 GPUs '+num+'/'+den,ratios(g8.values(),num,den))
for c,t8 in summaries['g8',8,4096].items():
    t16=summaries['v16',16,4096][c]
    print('Table 8 Gemma',c,'8 and 16 GPU times, global rates, per-GPU rates, efficiency (%)',
          f'{t8:.3f} {t16:.3f} {262144/t8:.0f} {524288/t16:.0f}',
          f'{32768/t8:.0f} {32768/t16:.0f} {100*t8/t16:.2f}')
