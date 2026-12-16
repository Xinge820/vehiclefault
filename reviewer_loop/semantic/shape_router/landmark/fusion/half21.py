from base21 import *


def half(module,args):
    x=args[0]
    return (torch.cat((x[...,:256]*.5,x[...,256:]),-1),)


if __name__=='__main__':
    data=prepare()
    h=data[0].net.fusion_proj.register_forward_pre_hook(half)
    try:
        with patch.multiple(tr,ROOT=ROOT,ARMS=['Half']):
            tr.run(*data)
    finally:h.remove()
