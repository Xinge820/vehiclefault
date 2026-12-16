"""Non-destructive cache of B16 shared outputs for six independent seeds."""
from base17 import *
import io,hashlib
from concurrent.futures import ThreadPoolExecutor


def read(root,k,manifest):
    buf=(root/f'{k}.pt').read_bytes()
    assert hashlib.sha256(buf).hexdigest()==manifest['files'][k]
    return torch.load(io.BytesIO(buf),map_location='cpu',weights_only=True)


def build(i,ns):
    folder=STORE/f'run{i}'
    folder.mkdir(exist_ok=True)
    ck=checkpoint(i)
    path=B16/f'models/Anchor/run{i}/adapter.pt'
    if (folder/'done').exists():
        assert (folder/'done').read_text()==digest(path)
        return
    aroot=B16/f'cache/run{i}'
    qroot=B14/f'cache/run{i}'
    ma,mq=[json.loads(p.read_text()) for p in [aroot/'done.json',qroot/'cache.json']]
    assert ma['source']==mq['source']==ck['source']
    def pair(k):
        a=read(aroot,k,ma)
        q=read(qroot,k,mq)
        for j in ['ids','age']:assert torch.equal(a[j],q[j])
        d=block(k)
        for j,name in [('id','ids'),('age','age')]:np.testing.assert_array_equal(q[name].numpy(),d[j])
        return k,a,q,d
    with ThreadPoolExecutor(max_workers=2) as executor:
        for k,a,q,d in executor.map(pair,TRAIN+KEYS):
            obj=transform(ck['trunk'],a,q)
            if k in TRAIN:
                np.savez(folder/f'{k}.npz',x=obj['x'].numpy(),r=obj['r'].numpy(),n=ns[k],**d)
            else:
                z,r=original('Anchor',i,k,d)
                np.testing.assert_array_equal(r,q['r'].numpy())
                torch.save({j:obj[j] for j in ('ids','age','r','w','h')},folder/f'{k}.pt')
    (folder/'done').write_text(digest(path))
    print('Ready',i,flush=True)


if __name__=='__main__':
    ns={k:block(k,True)['valid'].sum(1) for k in TRAIN}
    for i in SEEDS:build(i,ns)
