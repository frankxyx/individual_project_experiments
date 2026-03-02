import torch
import torch.nn as nn
import torchvision.models as models 

def get_resnet18(num_classes=10):
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool == nn.Identity()
    model.fc = nn.Linear(512, num_classes)

    return model

model = get_resnet18(num_classes=10)
