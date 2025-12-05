#!/usr/bin/env python3
# check_images.py - enhanced: can compare alexnet/vgg/resnet with --compare flag

from time import time
from print_functions_for_lab_checks import *
from get_input_args import get_input_args
from get_pet_labels import get_pet_labels
from classify_images import classify_images
from adjust_results4_isadog import adjust_results4_isadog
from calculates_results_stats import calculates_results_stats
from print_results import print_results

def run_full_pipeline(image_dir, arch, dogfile):
    print(f"\n--- Running pipeline for model: {arch} ---")
    results = get_pet_labels(image_dir)
    classify_images(image_dir, results, arch)
    adjust_results4_isadog(results, dogfile)
    stats = calculates_results_stats(results)
    print_results(results, stats, arch, True, True)
    return stats

def main():
    in_arg = get_input_args()
    check_command_line_arguments(in_arg)

    start_time = time()

    if getattr(in_arg, "compare", False):
        models = ['alexnet', 'vgg', 'resnet']
        summaries = {}
        for m in models:
            summaries[m] = run_full_pipeline(in_arg.dir, m, in_arg.dogfile)
        # Comparison summary
        print("\n\n=== Model comparison summary ===")
        for m in models:
            s = summaries[m]
            print(f"Model: {m.upper()}  | DogAcc: {s['pct_correct_dogs']:.1f}%  | BreedAcc: {s['pct_correct_breed']:.1f}%  | TotalImgs: {s['n_images']}")
        # choose best by breed accuracy
        best = max(models, key=lambda x: summaries[x]['pct_correct_breed'])
        print(f"\nBEST MODEL (by breed accuracy): {best.upper()}")
    else:
        run_full_pipeline(in_arg.dir, in_arg.arch, in_arg.dogfile)

    end_time = time()
    tot_time = end_time - start_time
    print("\n** Total Elapsed Runtime:", f"{int((tot_time/3600))}:{int((tot_time%3600)/60)}:{int((tot_time%60))}")

if __name__ == "__main__":
    main()