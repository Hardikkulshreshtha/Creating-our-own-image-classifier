#!/usr/bin/env python3
# adjust_results4_isadog.py

def adjust_results4_isadog(results_dic, dogfile):
    """
    Adds two items to each results_dic value list:
    index 3 = 1 if pet image label is a dog, else 0
    index 4 = 1 if classifier label is-a-dog, else 0
    dogfile: text file containing dog names (one per line)
    """
    # read dog names file into a set
    dognames = set()
    with open(dogfile, 'r') as f:
        for line in f:
            name = line.strip().lower()
            if name:
                dognames.add(name)

    for key in results_dic:
        pet_label = results_dic[key][0].lower()
        classifier_label = results_dic[key][1].lower()

        pet_is_dog = 1 if pet_label in dognames else 0

        # classifier label may contain multiple comma-separated names; check any
        class_is_dog = 0
        for cl in [x.strip() for x in classifier_label.split(',')]:
            if cl in dognames:
                class_is_dog = 1
                break

        results_dic[key].extend([pet_is_dog, class_is_dog])