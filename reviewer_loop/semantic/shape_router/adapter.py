"""E12 query projection and frozen BGE text bank for ScaniaSurvival."""
import torch
from torch import nn
from torch.nn import functional as F

BANK={
 'shape':[
 'The operating profile stays nearly unchanged with small deviations.',
 'Truck readouts remain close to a consistent operating baseline.',
 'Little movement occurs between successive sensor distributions.',
 'Successive changes share a direction and the new pattern persists.',
 'A gradual transition carries the distribution away from its starting point.',
 'The counter rate keeps moving in the same direction across observations.',
 'The operating pattern changes back and forth with repeated reversals.',
 'After a shift the distribution repeatedly returns towards its earlier state.',
 'The counter rate alternates between increases and decreases.',
 'Stable operation with little movement in sensor profiles.',
 'Persistent directional drift with a large net shift relative to the path travelled.',
 'Reversing fluctuations with a small net shift relative to the path travelled.'],
 'other':[
 'A librarian catalogs a book of medieval poetry.',
 'Readers borrow a book of poems from the library.',
 'An anthology lists the names of poets.',
 'A chef prepares onions and garlic for a soup.',
 'A cook stirs the sauce and chops vegetables.',
 'The recipe lists tomatoes and herbs for cooking.',
 'A musician performs a solo at the concert.',
 'A violinist plays along with a string orchestra.',
 'The audience listens to a musical performance.',
 'A collection of poetry in a public library.',
 'Preparing vegetables for a recipe in the kitchen.',
 'A classical music performance in a concert hall.']}


@torch.no_grad()
def install(net, mode='parts', text='shape'):
    """Call after loading the baseline and before building the optimizer or EMA."""
    if mode not in ('score', 'parts') or text not in ('shape', 'other', 'original'):
        raise ValueError('Unknown E12 context or text bank')
    if hasattr(net, 'shape_query'):
        raise RuntimeError('Shape query already installed')
    enc = net.sem_encoder
    device = enc.pilot_emb.device
    width = enc.reprogrammer.query_projection.in_features
    if text != 'original':
        def cls(sentences):
            tokens = enc.tokenizer(sentences, padding=True, truncation=True,
                                   return_tensors='pt').to(device)
            return enc.backbone(**tokens).last_hidden_state[:, 0, :]

        # The static prompt and D/F token stay fixed in every arm.
        was_training = enc.backbone.training
        enc.backbone.eval()
        try:
            concepts = cls(BANK[text][:9])
            pilots = cls(BANK[text][9:])
        finally:
            enc.backbone.train(was_training)
        enc.concept_emb.copy_(concepts)
        enc.pilot_center.copy_(pilots.mean(0))
        enc.pilot_emb.copy_(F.normalize(pilots - enc.pilot_center, dim=-1))
        enc.concept_texts = BANK[text][:9]
        enc.pilot_texts = BANK[text][9:]
    net.shape_query = nn.Linear(10 if mode == 'parts' else 3, width, bias=False, device=device)
    nn.init.normal_(net.shape_query.weight, std=.55 if mode == 'parts' else 1.)
    return net


def forward(net, patches, mask, offset, context, target=None):
    """Preserve the main survival offset and autocast convention."""
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=patches.is_cuda):
        out = net(patches, padding_mask=mask, raw_x=patches,
                  shape_context=context, shape_target=target)
    return out, out['hazard_logits'].float() + offset
