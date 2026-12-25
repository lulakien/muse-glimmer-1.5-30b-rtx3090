"""pair.py ask LABEL: next-token top-20 for fixed prompts (twice for a third of them); pair.py cmp A B: KL(A||B)"""
import sys,os,json,math,statistics as st
O=os.path.expanduser('~/ai/bench-deepswe/queue/run/out/pair_%s.json')
def kl(a,b):
    lo=min(b.values()); s=sum(math.exp(v)*(v-b.get(t,lo)) for t,v in a.items()); ra,rb=[max(1e-9,1-sum(math.exp(v) for v in x.values())) for x in(a,b)]; return s+ra*math.log(ra/rb)
if sys.argv[1]=='ask':
    sys.path.insert(0,os.path.expanduser('~/ai/muse-glimmer-3090/bench')); import common as C
    ids=[t for s in range(11,15) for t in C.tokenize(C.repo_corpus(seed=s,min_bytes=300_000))]; at=0; D={}
    def ask(p): return C.post_json("/v1/completions",{"model":C.MODEL,"prompt":p,"max_tokens":1,"temperature":0,"logprobs":20,"cache_salt":C.nonce('p')})["choices"][0]["logprobs"]["top_logprobs"][0]
    for n,m in((1500,60),(6000,20)):
        for i in range(m): p=ids[at:at+n]; assert len(p)==n; at+=n; D[f'{n}/{i}']=[ask(p)]+([ask(p)] if i%3==0 else [])
    json.dump(D,open(O%sys.argv[2],'w'))
else:
    a,b=[json.load(open(O%x)) for x in sys.argv[2:4]]
    for n in('1500','6000'):
        k=[x for x in a if x.startswith(n+'/')]; K=[kl(a[x][0],b[x][0]) for x in k]; AA=[[kl(*d[x]) for x in k if len(d[x])>1] for d in(a,b)]
        print(n,'tokens:',f'KL({sys.argv[2]}||{sys.argv[3]}) mean {st.mean(K):.4f} median {st.median(K):.5f} max {max(K):.3f} same top-1 {st.mean(max(a[x][0],key=a[x][0].get)==max(b[x][0],key=b[x][0].get) for x in k):.3f}; repeat on one server: {sys.argv[2]} {st.mean(AA[0]):.4f}, {sys.argv[3]} {st.mean(AA[1]):.4f}')
