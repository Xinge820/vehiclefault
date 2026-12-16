"""Paired evaluation with the same B16 groups and B20 training records."""
from base21 import *
import audit19
import time
native=prev.path
ARM="Gain"


def path(arm,i):
    return ROOT/f'runs/{ARM}/run{i}' if arm==ARM else native(arm,i)


def run(wait=False):
    def load(arm,i,k,d):
        if arm==ARM and wait:
            for _ in range(300):
                if (path(arm,i)/'verified.json').exists():break
                time.sleep(1)
        return prev.load(arm,i,k,d)
    ref=['Times9','Anchor','Plain']
    with patch.multiple(prev,OUT=OUT,ARMS=['Plain',ARM],path=path):
        with patch.multiple(sc,load=load,OUT=OUT,ARMS=[ARM],MAIN=ARM,REF=ref,MODELS=ref+[ARM]):
            sc.summarize()
        prev.collect()
        with patch.object(audit19,'REF',ref):
            audit19.assess([ARM],load,OUT)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--wait',action='store_true')
    p.add_argument("--half",action="store_true")
    args=p.parse_args()
    if args.half:
        ARM="Half"
        OUT=OUT/"half"
        OUT.mkdir(exist_ok=True)
    run(args.wait)
