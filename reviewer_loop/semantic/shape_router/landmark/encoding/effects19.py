"""Reuse B15 paired dispatch checks on the unmodified B16 assignments."""
from score19 import *
from unittest.mock import patch
import assess15


if __name__=='__main__':
    with patch.multiple(assess15,OUT=OUT,load_forced=load):
        assess15.summarize(['Anchor','Shield',*ARMS],MAIN,['Anchor','Shield',*ARMS[1:]])
