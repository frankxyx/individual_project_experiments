import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import numpy as np
from sklearn.metrics import roc_auc_score

from resnet import get_resnet18

def get_ood_scores(model, dataloader, device, method = 'max_logit'):
    model.eval()
    scores = []
    with torch.no_grad():
        for inputs, _ in dataloader:
            inputs = inputs.to(device)
            logits = model(inputs)

            if method == 'max_logit':
                val, _ = torch.max(logits, dim=1)
                scores.append(val.cpu().numpy())
            elif method == 'msp':
                probs = torch.softmax(logits, dim=1)
                val, _ = torch.max(probs, dim=1)
                scores.append(val.cpu().numpy())

    return np.concatenate(scores)

def evaluate_ood(loss_type='hybrid'):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),   
    ])

    id_set = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    id_loader = DataLoader(id_set, batch_size=128, shuffle=False)

    ood_set = torchvision.datasets.SVHN(root='./data', split='test', download=True, transform=transform)
    ood_loader = DataLoader(ood_set, batch_size=128, shuffle=False)

    model = get_resnet18(num_classes=10).to(device)
    model.load_state_dict(torch.load(f'results/resnet18_{loss_type}.pth'))

    id_scores = get_ood_scores(model, id_loader, device)
    ood_scores = get_ood_scores(model, ood_loader, device)

    labels = np.concatenate([np.ones(len(id_scores)), np.zeros(len(ood_scores))])
    preds = np.concatenate([id_scores, ood_scores])
    preds = np.nan_to_num(preds, nan=0.0, posinf=1e6, neginf=-1e6)
    auroc = roc_auc_score(labels, preds)

    print(f"Loss: {loss_type} | SVHN AUROC: {auroc:.4f}")

if __name__ == "__main__":
    for l_type in ['ce', 'logitnorm', 'l2svm', 'hybrid']:
        evaluate_ood(loss_type=l_type)