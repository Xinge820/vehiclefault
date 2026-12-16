"""Use B20 controls and B21 scoring, keeping the no-LoRA path separate."""
from base24 import *
import score21
import time


def run(wait):
    meta,terms=[],[]
    for i in SEEDS:
        for a in ['Anchor','Plain','BaseAux']:
            folder=ROOT/f'runs/{a}/run{i}'
            p=folder/'verified.json'
            if wait:
                for _ in range(360):
                    if p.exists():break
                    time.sleep(1)
            row=json.loads(p.read_text())
            assert row['seed']==i and row['arm']==a
            if a=='BaseAux':terms.append(pd.read_csv(folder/'terms.csv'))
            else:
                assert row['replayed']
                meta.append(row)
    pd.DataFrame(meta).to_csv(OUT/'replayed.csv',index=False)
    pd.concat(terms,ignore_index=True).to_csv(OUT/'terms.csv',index=False)
    with patch.multiple(score21,ROOT=ROOT,OUT=OUT,ARM='BaseAux'):
        score21.run()


if __name__=='__main__':run('--wait' in sys.argv)
