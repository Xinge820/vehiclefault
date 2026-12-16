from fit19 import *
REF=['Times9','Anchor','Shield']


def score(arms,main,out,loader):
    with patch.multiple(sc,OUT=out,MAIN=main,ARMS=arms,MODELS=REF+arms,REF=REF,load=loader):
        sc.summarize()


if __name__=='__main__':score(ARMS,MAIN,OUT,load)
