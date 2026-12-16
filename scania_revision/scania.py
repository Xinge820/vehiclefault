"""Opt-in Scania-specific repair. The shared project implementation and archived runs stay untouched."""
from types import SimpleNamespace as NS
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT/'src') not in sys.path:
    sys.path.insert(0,str(ROOT/'src'))
from src.model_pooling import ScaniaFaultModel
from src.modules.bge_m3Encoder_update import HybridBGEEncoder
if __package__:
    from .teacher import ScaniaTeacher,unpack
else:
    from teacher import ScaniaTeacher,unpack

class ScaniaEncoder(HybridBGEEncoder):
    def _init_concepts(self):
        self.concept_texts=[
            'Stable truck readouts with consistent operating distributions.',
            'Similar early and recent measurements, little drift.',
            'Small variations in counter patterns between readouts.',
            'Progressive drift in Component X operating distributions.',
            'Early and recent truck sensor profiles differ persistently.',
            'Gradual shift of counter patterns over the observed history.',
            'Unstable truck measurements with abrupt local changes.',
            'Frequent shifts in histogram mass between adjacent readouts.',
            'Irregular counter fluctuations across nearby observations.']
        self.pilot_texts=[
            'Stable operation with modest variation in truck measurements.',
            'Progressive drift between early and recent operating profiles.',
            'Instability with large changes between adjacent truck readings.']
        self.system_prompt_static='Scania Component X: stable, drifting or fluctuating truck readouts.'
        super()._init_concepts()

    def __init__(self,configs,d_numerical_in=256):
        super().__init__(configs,d_numerical_in)
        self.teacher=ScaniaTeacher()

    def _calc_stats_enriched(self,x_patches,**kwargs):
        ids,scores=self.teacher(*unpack(x_patches))
        return [dict(teacher_id=int(label),wear_score=drift,instab_score=fluct)
                for label,drift,fluct in torch.column_stack([ids,scores]).tolist()]

def canonicalize(x,valid,length=32):
    """Accept a row mask independently of the padding representation. Rows must be chronological."""
    if x.ndim!=3 or x.shape[:2]!=valid.shape or valid.dtype!=torch.bool or length%4:
        raise ValueError('Expected [B,T,C], a boolean [B,T] mask and a multiple of 4')
    n=valid.sum(1)
    if torch.any(n<4):
        raise ValueError('The Scania protocol requires four observed rows')
    out=x.new_full((len(x),length,x.shape[-1]),-99.)
    dst=valid.long().cumsum(1)+length-n[:,None]-1
    b,t=torch.where(valid & (dst>=0))
    out[b,dst[b,t]]=x[b,t]
    patches=out.reshape(len(x),length//4,4,-1).transpose(2,3).contiguous()
    return patches,(out[:,:,0]>=0).reshape(len(x),-1,4).any(-1).long()

class ScaniaSurvival(ScaniaFaultModel):
    """Same modules, hard top-1 route and three alignment terms as ScaniaFaultModel."""
    def forward(self,X,padding_mask,raw_x=None,**kwargs):
        valid=padding_mask.bool()
        seq,alpha=self.rformer(X,src_key_padding_mask=~valid)
        # Detach only the proxy weights. The alpha consistency loss needs gradients.
        alpha_sample=(alpha*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        importance=alpha.squeeze(-1).masked_fill(~valid,float('-inf'))
        proxy=(seq*importance.detach().softmax(1).unsqueeze(-1)).sum(1)
        # Optional E12 residual. The teacher target never enters retrieval.
        context=kwargs.get('shape_context')
        shape_target=kwargs.get('shape_target')
        if hasattr(self,'shape_query'):
            if context is None or context.shape!=(len(X),self.shape_query.in_features):
                raise ValueError('A matching shape_context is required for each window')
            if self.training and shape_target is None:
                raise ValueError('Shape supervision requires shape_target in training')
            if shape_target is not None and (shape_target.shape!=(len(X),) or shape_target.dtype!=torch.long):
                raise ValueError('Expected one int64 shape_target per window')
            with torch.autocast(device_type=proxy.device.type,enabled=False):
                proxy=proxy.float()+self.shape_query(context.float())
        elif context is not None or shape_target is not None:
            raise ValueError('Install the shape query before passing shape inputs')
        enc=self.sem_encoder(proxy,raw_x=X,alpha=alpha_sample.detach())
        probs=enc['final_prob']
        sem=enc['z_sem'][:,None,:].expand(-1,X.size(1),-1)
        fused=seq+self.fusion_proj(torch.cat([seq,sem],-1))
        fused=fused.masked_fill(~valid.unsqueeze(-1),0.)
        # Original topk_ratio is 1. All patches use the same vehicle-level route.
        p=probs[:,None,:].expand(-1,X.size(1),-1).reshape(-1,self.num_experts)
        features=self.moe.forward_routed(fused.flatten(0,1),p).reshape(len(X),X.size(1),-1)
        weights=importance.softmax(1)
        pooled=(features*weights.unsqueeze(-1)).sum(1)
        teacher=shape_target if hasattr(self,'shape_query') else enc['teacher_target']
        out=dict(hazard_logits=self.head_hazard(pooled),top1=enc['top1'],teacher_target=teacher,
                 expert_probs=probs,alpha=alpha_sample,pool_weights=weights)
        if self.training:
            centers=self.sem_encoder.physical_router.mu.detach().flatten()
            alpha_loss=F.mse_loss(alpha_sample.float(),centers[teacher,None])
            feat_loss=1-F.cosine_similarity(enc['z_reprog'],enc['pilot_emb'][teacher]).mean()
            target=F.one_hot(teacher,self.num_experts).float()*.9+.1/self.num_experts
            prob_loss=-(target*F.log_softmax(enc['router_logits'],-1)).sum(-1).mean()
            out.update(loss_alpha=alpha_loss,loss_route=.2*feat_loss+.2*prob_loss+.1*alpha_loss)
        return out

def make_model(name,d,train=None):
    if name!='V2':
        raise ValueError(name)
    cfg=NS(model=str(ROOT/'checkpoints/shared/bge-m3'),pooling='cls',max_len=256,reprog_heads=4,
           reprog_dropout=.1,router_scale=20.,num_experts=3,print_every=0)
    net=ScaniaSurvival(NS(task='survival',num_surv_bins=10,patch_len=4,input_channels=d,encoder_cls=ScaniaEncoder,
             d_model=256,nhead=4,num_layers=2,bge_cfg=cfg,moe_hidden=512,moe_out=256,moe_layers=2,
             moe_dropout=.2,lora_r=16,lora_alpha=128,num_experts=3))
    if train is not None:
        net.sem_encoder.teacher.fit(train)
        print('train-only center / scale',net.sem_encoder.teacher.center,net.sem_encoder.teacher.scale)
    return net

