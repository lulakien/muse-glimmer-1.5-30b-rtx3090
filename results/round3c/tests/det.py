"""Same prompt R times (fresh cache each time): how far do the first token's top-20 logprobs move? 0 = deterministic."""
import sys,os,json,statistics as st
sys.path.insert(0,os.path.expanduser('~/ai/muse-glimmer-3090/bench')); import common as C
ids=C.tokenize(C.repo_corpus(seed=7,min_bytes=300_000)); R=int(os.environ.get('R','6'))
for n in map(int,os.environ.get('NS','700,1000,1100,1300,1500,2048,4096,8192').split(',')):
    L=[]
    for p in range(3):
        b=ids[p*9000:p*9000+n]; F=[]
        for r in range(R):
            o=C.completions_once(b,max_tokens=1,extra={'logprobs':20,'cache_salt':C.nonce('d')}); F.append(o['choices'][0]['logprobs']['top_logprobs'][0])
        k=set.intersection(*[set(f) for f in F]); L.append([max(f[t] for f in F)-min(f[t] for f in F) for t in k]+[0 if len({tuple(sorted(f.items())) for f in F})==1 else 1e-9])
    d=[x for l in L for x in l]; print(f'{n:5d}: spread mean {st.mean(d):.4f} max {max(d):.3f}',flush=True)
