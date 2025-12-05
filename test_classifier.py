#!/usr/bin/env python3
# test_classifier.py

from classifier import classifier
import argparse
import os

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, default="pet_images", help="Folder containing images")
    parser.add_argument("--arch", type=str, default="vgg", help="Model: vgg, alexnet, resnet")
    return parser.parse_args()

def main():
    args = get_args()
    image_dir = args.dir
    images = os.listdir(image_dir)
    for img in images:
        if not img.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        img_path = os.path.join(image_dir, img)
        prediction = classifier(img_path, args.arch)
        print(f"Image: {img_path}  |  Model: {args.arch}  |  Classified as: {prediction}")

if __name__ == "__main__":
    main()