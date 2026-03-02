import os
import sys
import torch
from train import train_model
from ood import evaluate_ood
from robustness import run_robustness_analysis

def main():
    target_loss = sys.argv[1] if len(sys.argv) > 1 else 'l2svm'
    
    results_dir = './results'
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)

    print(f"\n{'='*40}")
    print(f"DEBUGGING TARGET: {target_loss.upper()}")
    print(f"{'='*40}")

    # 1. Tier 1: Training
    # Check if weights already exist to save time
    model_path = f'results/resnet18_{target_loss}.pth'
    if not os.path.exists(model_path):
        print(f"Starting training for {target_loss}...")
        train_model(loss_type=target_loss, epochs=100)
    else:
        print(f"Found existing weights: {model_path}. Skipping training.")

    # 2. Tier 2: OOD Evaluation
    print(f"\nEvaluating OOD performance on SVHN...")
    try:
        auroc = evaluate_ood(loss_type=target_loss)
        print(f"Success! {target_loss.upper()} SVHN AUROC: {auroc:.4f}")
    except Exception as e:
        print(f"OOD Evaluation failed for {target_loss}: {e}")

    # 3. Tier 3: Robustness Analysis
    print(f"\nEvaluating Robustness on CIFAR-10-C...")
    try:
        mce = run_robustness_analysis(loss_type=target_loss)
        print(f"Success! {target_loss.upper()} mCE: {mce:.4f}")
    except Exception as e:
        print(f"Robustness Analysis failed for {target_loss}: {e}")

if __name__ == "__main__":
    main()