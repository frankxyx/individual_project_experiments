import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import json
import os

from resnet import get_resnet18
from lossfunctions import LogitNormLoss, L2SVMLoss, HybridL2SVMLoss

def train_model(loss_type, epochs=100, batch_size=128):
    #device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)

    model = get_resnet18(num_classes=10).to(device)

    if loss_type == 'ce':
        criterion = torch.nn.CrossEntropyLoss()

    elif loss_type == 'logitnorm':
        criterion = LogitNormLoss(tau=0.04)

    elif loss_type == 'l2svm':
        criterion = L2SVMLoss(C=1.0)

    elif loss_type == 'hybrid':
        criterion = HybridL2SVMLoss(tau=0.04, C=1.0)

    lr = 0.01 if loss_type in ['l2svm', 'hybrid'] else 0.1

    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # history list to store epoch data
    history = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (inputs, labels) in enumerate(trainloader):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, labels)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(logits.data, 1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        epoch_loss = running_loss / len(trainloader)
        epoch_acc = 100. * correct / total

        history.append({
            "epoch": epoch + 1,
            "loss": round(epoch_loss, 4),
            "accuracy": round(epoch_acc, 2)
        })

        scheduler.step()
        print(f"Epoch {epoch+1}/{epochs} - Loss: {running_loss/len(trainloader):.4f}")

    print(f"\nrunning final ID test for {loss_type}...")
    model.eval()
    test_correct = 0
    test_total = 0
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False)  

    with torch.no_grad():
        for inputs, labels in testloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            test_total += labels.size(0)
            test_correct += predicted.eq(labels).sum().item()

    final_test_acc = 100. * test_correct / test_total
    print(f"final clean CIFAR-10 accuracy: {final_test_acc:.2f}%\n")
    history.append({"final_test_accuracy": round(final_test_acc, 2)})
    torch.save(model.state_dict(), f'results/resnet18_{loss_type}.pth')
    
    # save training log as JSON
    log_path = f'results/training_log_{loss_type}.json'
    with open(log_path, 'w') as f:
        json.dump(history, f, indent=4)
    return final_test_acc


if __name__ == "__main__":
    for l_type in  ['ce', 'logitnorm', 'l2svm', 'hybrid']:
        train_model(loss_type=l_type)