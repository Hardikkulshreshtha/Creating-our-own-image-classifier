#!/usr/bin/env python3
# get_input_args.py

import argparse

def get_input_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', type=str, default='pet_images',
                        help='path to folder of images (default: pet_images)')
    parser.add_argument('--arch', type=str, default='vgg',
                        help='CNN model architecture to use (resnet, alexnet, or vgg)')
    parser.add_argument('--dogfile', type=str, default='dognames.txt',
                        help='text file containing dog names')
    parser.add_argument('--compare', action='store_true',
                        help='If set, run and compare all 3 models (alexnet/vgg/resnet)')
    return parser.parse_args()