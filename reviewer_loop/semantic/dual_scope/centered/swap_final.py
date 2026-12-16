"""Same paired exchanges using the final, common-offset checkpoint."""
import swap
from offset import aligned,src,HERE
from unittest.mock import patch
from pathlib import Path
import pandas as pd
from tempfile import TemporaryDirectory

def main():
    # Keep the original diagnostics intact. Reuse original B2 references and identical donor IDs.
    with TemporaryDirectory() as tmp:
        out=Path(tmp)
        def locate(arm,seed):
            if arm=='Center':
                return aligned(arm,seed)
            return src(arm,seed)
        with patch.object(swap,'HERE',out),patch.object(swap,'src',locate):
            swap.run(arms=('Center',))
        for name in ('swap','swap_means'):
            df=pd.read_csv(out/(name+'.csv'))
            df['arm']='Center_O'
            df.to_csv(HERE/(name+'_final.csv'),index=False)
if __name__=='__main__':main()
