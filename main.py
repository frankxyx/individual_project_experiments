import os
import torch
import pandas as pd
from train import train_model
from ood import evaluate_ood
from robustness import run_robustness_analysis

def main():
    loss_variants = ['ce', 'l2svm', 'logitnorm', 'hybrid']
    results_dir = './results'
    summary_file = os.path.join(results_dir, 'experiment_summary.csv')

    if not os.path.exists(results_dir):
        os.makedirs(results_dir)

    all_results = []

    print("starting hybrid model tiered evaluation...")

    for loss_type in loss_variants:
        model_path = f'results/resnet18_{loss_type}.pth'
        if not os.path.exists(model_path):
            print(f"training model with {loss_type} loss...")
            train_model(loss_type=loss_type, epochs=100)

        else:
            print(f"model already exists for {loss_type} loss.")

        auroc = evaluate_ood(loss_type=loss_type)   
        mce = run_robustness_analysis(loss_type=loss_type)

        all_results.append({
            'loss_type': loss_type,
            'ood auroc (SVHN)': auroc,
            'mean corruption error (mCE)': mce
        })

        df = pd.DataFrame(all_results)
        df.to_csv(summary_file, index=False)

        print("\n" + "#"*30)
        print("FINAL EXPERIMENT SUMMARY")
        print("#"*30)
        print(df.to_string(index=False))
        print(f"\nResults saved to {summary_file}")

if __name__ == "__main__":
    main()