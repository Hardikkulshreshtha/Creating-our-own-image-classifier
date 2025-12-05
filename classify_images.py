#!/usr/bin/env python3
# classify_images.py

from classifier import classifier 
import os

def classify_images(images_dir, results_dic, model):
    """
    Populate results_dic with classifier label and match flag.
    results_dic: {filename: [pet_label]} => after: [pet_label, classifier_label, match_flag]
    """
    for key in results_dic:
        img_path = os.path.join(images_dir, key)
        # handle missing file gracefully
        try:
            model_label = classifier(img_path, model)
        except Exception as e:
            model_label = "error"
        model_label = model_label.lower().strip()
        truth = results_dic[key][0]
        if truth in model_label:
            results_dic[key].extend([model_label, 1])
        else:
            results_dic[key].extend([model_label, 0])