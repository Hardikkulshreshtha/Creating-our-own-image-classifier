#!/usr/bin/env python3
# classifier.py - fixed to use torchvision weights API and robust I/O

import ast
from PIL import Image
import torchvision.transforms as transforms
import torchvision.models as tv_models
import torch

# load models with modern weights API to avoid deprecation warnings
resnet18 = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
alexnet = tv_models.alexnet(weights=tv_models.AlexNet_Weights.DEFAULT)
vgg16 = tv_models.vgg16(weights=tv_models.VGG16_Weights.DEFAULT)

_models = {'resnet': resnet18, 'alexnet': alexnet, 'vgg': vgg16}

# obtain ImageNet labels file (should be present in project root)
with open('imagenet1000_clsid_to_human.txt') as imagenet_classes_file:
    imagenet_classes_dict = ast.literal_eval(imagenet_classes_file.read())

# transforms for evaluation
_preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

def classifier(img_path, model_name):
    """Classify an image and return the human readable prediction label.

    Args:
        img_path (str): path to image file
        model_name (str): one of 'resnet', 'alexnet', 'vgg'

    Returns:
        str: predicted label(s) string from ImageNet labels
    """
    # load the image (PIL)
    img_pil = Image.open(img_path).convert('RGB')

    # preprocess and batch dimension
    img_tensor = _preprocess(img_pil).unsqueeze(0)

    # select model and set eval mode
    model = _models.get(model_name)
    if model is None:
        raise ValueError(f"Unknown model: {model_name}. Choose from resnet/alexnet/vgg")

    model.eval()
    # run model (no_grad for inference)
    with torch.no_grad():
        output = model(img_tensor)
        # get predicted index
        pred_idx = int(output.argmax(dim=1).item())

    # map to human label
    return imagenet_classes_dict.get(pred_idx, "Unknown")