"""Exploratory optimizer-step control, always separate from the primary table."""
from score20 import *
import score20
import audit19


def assess(candidate,dest):
    with patch.object(audit19,'REF',['Times9','Anchor','Plain']):
        audit19.assess([candidate],load,dest)


if __name__=='__main__':
    from argparse import ArgumentParser
    p=ArgumentParser()
    p.add_argument('--wait',action='store_true')
    args=p.parse_args()
    if not args.wait or not (OUT/'audit.csv').exists():assess('Align',OUT)
    dest=OUT/'step'
    dest.mkdir(exist_ok=True)
    with patch.multiple(score20,OUT=dest,ARMS=['Plain','Step']):
        def ready(arm,i,k,d):
            if args.wait and arm=='Step':
                for _ in range(400):
                    if (path(arm,i)/'verified.json').exists():break
                    time.sleep(1)
            return load(arm,i,k,d)
        with patch.multiple(sc,load=ready,OUT=dest,ARMS=['Step'],MAIN='Step',
                            REF=['Times9','Anchor','Plain'],MODELS=['Times9','Anchor','Plain','Step']):
            sc.summarize()
        collect()
        assess('Step',dest)
