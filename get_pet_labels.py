#!/usr/bin/env python3
# get_pet_labels.py

from os import listdir

def get_pet_labels(image_dir):
    in_files = listdir(image_dir)
    results_dic = dict()

    for filename in in_files:
        if filename.startswith('.'):
            continue
        low_filename = filename.lower().split('_')
        word_list = [word for word in low_filename if word.isalpha()]
        pet_label = " ".join(word_list).strip()
        if filename not in results_dic:
            results_dic[filename] = [pet_label]
        else:
            print("** Warning: Duplicate files exist in directory:", filename)
    return results_dic