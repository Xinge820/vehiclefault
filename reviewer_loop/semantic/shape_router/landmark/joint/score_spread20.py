from extra20 import *


if __name__=='__main__':
    dest=OUT/'spread'
    dest.mkdir(exist_ok=True)
    with patch.multiple(score20,OUT=dest,ARMS=['Plain','Spread']):
        def ready(arm,i,k,d):
            if arm=='Spread':
                for _ in range(400):
                    if (path(arm,i)/'verified.json').exists():break
                    time.sleep(1)
            return load(arm,i,k,d)
        with patch.multiple(sc,load=ready,OUT=dest,ARMS=['Spread'],MAIN='Spread',
                            REF=['Times9','Anchor','Plain'],MODELS=['Times9','Anchor','Plain','Spread']):
            sc.summarize()
        pd.concat([pd.read_csv(path('Spread',i)/'balance.csv') for i in SEEDS]).to_csv(
                      dest/'balance.csv',index=False)
        collect()
        assess('Spread',dest)
