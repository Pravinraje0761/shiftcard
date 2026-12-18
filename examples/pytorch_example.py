"""Stress-test a PyTorch image classifier with shiftcard.

Replace the model and data loading with your own. Images go in as (N, H, W, C)
uint8 or float in [0, 1]; normalisation happens inside the predictor.
"""

import numpy as np
import torch
import torchvision

from shiftcard import stress_test
from shiftcard.adapters import torch_predictor

model = torchvision.models.resnet18(num_classes=2)
# model.load_state_dict(torch.load("my_model.pt"))

images = np.random.randint(0, 256, (64, 224, 224, 3), dtype=np.uint8)  # your test images
labels = np.random.randint(0, 2, 64)                                     # your test labels

predict = torch_predictor(model, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
report = stress_test(predict, images, labels, class_names=["normal", "abnormal"], model_name="ResNet-18")
print(report)
report.save_html("pytorch_report.html")
