import os
import torch
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import ast

# Load ImageNet label map
with open("imagenet1000_clsid_to_human.txt") as f:
    imagenet_labels = ast.literal_eval(f.read())

# Preprocessing for models
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Load models with weights
model_list = {
    "AlexNet": models.alexnet(weights=models.AlexNet_Weights.DEFAULT),
    "VGG": models.vgg16(weights=models.VGG16_Weights.DEFAULT),
    "ResNet": models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
}

for m in model_list.values():
    m.eval()

def predict(img_path):
    img = Image.open(img_path).convert("RGB")
    tensor = preprocess(img).unsqueeze(0)

    predictions = {}
    for name, model in model_list.items():
        with torch.no_grad():
            outputs = model(tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            top_idx = probabilities.argmax().item()
            confidence = probabilities[top_idx].item() * 100
            label = imagenet_labels[top_idx]
            predictions[name] = (label, round(confidence, 2))

    return predictions

def calculate_accuracy(preds):
    labels = [preds[m][0] for m in preds]
    confidences = [preds[m][1] for m in preds]

    # If majority vote
    final_label = max(set(labels), key=labels.count)

    # Agreement score
    agreement = (labels.count(final_label) / 3) * 100

    # Confidence score
    confidence_score = sum(confidences) / 3

    # Final accuracy score (weighted)
    final_accuracy = (agreement * 0.4) + (confidence_score * 0.6)

    return final_label, agreement, confidence_score, final_accuracy

if __name__ == "__main__":
    img_path = input("Enter image path: ")
    preds = predict(img_path)
    final_label, agree, conf, acc = calculate_accuracy(preds)

    print("\n---------------------------------------------------")
    print(f"Image: {img_path}")
    print("---------------------------------------------------")
    print("Model       | Prediction                | Confidence")
    print("---------------------------------------------------")

    for model in preds:
        print(f"{model:<11} | {preds[model][0]:<25} | {preds[model][1]}%")

    print("---------------------------------------------------")
    print(f"Agreement Score:       {agree:.2f}%")
    print(f"Average Confidence:    {conf:.2f}%")
    print(f"Overall Accuracy:      {acc:.2f}%")
    print("---------------------------------------------------")
    print(f"Final Predicted Breed: {final_label}")
