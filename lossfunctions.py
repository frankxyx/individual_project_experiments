import torch
import torch.nn as nn
import torch.nn.functional as F

criterion_ce = nn.CrossEntropyLoss()

class LogitNormLoss(nn.Module):
    def __init__(self, tau=0.04):
        super(LogitNormLoss, self).__init__()
        self.tau = tau

    def forward(self, x, target):
        norms = torch.norm(x, p=2, dim=-1, keepdim=True) + 1e-7
        logit_norm = (x / norms) / self.tau
        return F.cross_entropy(logit_norm, target)
    
class L2SVMLoss(nn.Module):
    def __init__(self, C=1.0):
        super(L2SVMLoss, self).__init__()
        self.C = C

    def forward(self, logits, target):
        batch_size = logits.size(0)
        target_logits = logits[torch.arange(batch_size), target].unsqueeze(1)

        margin_violations = torch.clamp(1 - (target_logits - logits), min=0)

        mask = torch.ones_like(logits).scatter_(1, target.unsqueeze(1), 0)
        loss = self.C * torch.sum((margin_violations ** 2) * mask) / batch_size
        return loss
    
class HybridL2SVMLoss(nn.Module):
    def __init__(self, tau=0.04, C=1.0):
        super(HybridL2SVMLoss, self).__init__()
        self.tau = tau
        self.C = C

    def forward(self, x, target):
        # apply Wei's logit normalization
        norms = torch.norm(x, p=2, dim=-1, keepdim=True) + 1e-7
        tilde_z = (x / norms) / self.tau

        # apply Tang's square hinge loss function to tilde_z
        batch_size = x.size(0)
        target_logits = tilde_z[torch.arange(batch_size), target].unsqueeze(1)

        margin_violations = torch.clamp(1 - (target_logits - tilde_z), min=0)

        mask = torch.ones_like(tilde_z).scatter_(1, target.unsqueeze(1), 0)
        loss = self.C * torch.sum((margin_violations ** 2) * mask) / batch_size
        return loss