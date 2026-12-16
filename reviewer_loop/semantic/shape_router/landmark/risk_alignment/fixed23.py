"""Reuse paired B22 masks; restrict interventions to the available paths."""
from base23 import *
import fixed22
import direction22
import signal23


def run():
    result=[]
    for a in ARMS:
        modes=['Original','Shuffle']
        if a=='RankFiLM':modes+=['Off','ModSwap']
        with patch.multiple(fixed22,ROOT=ROOT,OUT=OUT,MODES=modes):
            result.append(fixed22.main(a,False))
    for name,tables in zip(['fixed','fixed_paired'],zip(*result)):
        pd.concat(tables,ignore_index=True).to_csv(OUT/(name+'.csv'),index=False)
    with patch.multiple(direction22,ROOT=ROOT,OUT=OUT,ARMS=['RankFiLM'],
                        MODES=['Original','Shuffle','Off','ModSwap']):
        direction22.run()
    signal23.main()


if __name__=='__main__':run()
