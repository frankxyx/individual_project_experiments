import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
import os

from resnet import get_resnet18

'''
CORRUPTIONS = [
    'gaussian_noise', 'shot_noise', 'impulse_noise', 'defocus_blur',
    'glass_blur', 'motion_blur', 'zoom_blur', 'snow', 'frost', 'fog',
    'brightness', 'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression'
]
'''
CORRUPTIONS = [
    'gaussian_noise',    # Representing high-frequency noise
    'defocus_blur',      # Representing optical/focus issues
    'snow',              # Representing weather conditions
    'contrast',          # Representing lighting variations
    'jpeg_compression'   # Representing digital artifacts
]

def evaluate_corruptions(model, device, corruption_name, data_path='./data/CIFAR-10-C'):
    images = np.load(os.path.join(data_path, f'{corruption_name}.npy'))
    labels = np.load(os.path.join(data_path, 'labels.npy'))

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    accuracies = []

    for severity in range(5):
        start, end = severity * 10000, (severity + 1) * 10000
        sev_images = images[start:end]
        sev_labels = labels[start:end]

        correct = 0
        model.eval()
        with torch.no_grad():
            for i in range(0, len(sev_images), 100):
                batch_imgs = torch.stack([transform(img) for img in sev_images[i:i+100]]).to(device)
                batch_lbls = torch.from_numpy(sev_labels[i:i+100]).to(device)

                logits = model(batch_imgs)
                preds = torch.argmax(logits, dim=1)
                correct += (preds == batch_lbls).sum().item()

        accuracies.append(correct / 100000)

    return np.mean(accuracies)

def run_robustness_analysis(loss_type='hybrid'):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_resnet18(num_classes=10).to(device)
    model.load_state_dict(torch.load(f'results/resnet18_{loss_type}.pth'))  

    print(f"--- Robustness Analysis for {loss_type.upper()} ---")
    all_corruptions_acc = []

    for corr in CORRUPTIONS:
        mean_acc = evaluate_corruptions(model, device, corr)
        all_corruptions_acc.append(mean_acc)
        print(f"{corr}: {mean_acc:.4f}")

    mCE = 1 - np.mean(all_corruptions_acc)
    print(f"\nMean Corruption Error (mCE): {mCE:.4f}\n")

if __name__ == "__main__":
    for l_type in ['ce', 'logitnorm', 'l2svm', 'hybrid']:
        run_robustness_analysis(loss_type=l_type)