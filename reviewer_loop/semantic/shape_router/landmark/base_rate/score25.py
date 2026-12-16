"""Same model comparisons and simultaneous seven-contrast correction as B22."""
from base25 import *
sys.path.insert(0,str(ROOT.parent/'modulation'))
import score22


def run(wait=False):
    with patch.multiple(score22,ROOT=ROOT,OUT=OUT,ARMS=ARMS,MODELS=score22.REF+ARMS):
        score22.run(wait=wait)


if __name__=='__main__':run('--wait' in sys.argv)
