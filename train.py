import matplotlib
matplotlib.use('Agg')

import os
import json
import time
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from dataset import download_dataset, get_data_loaders, get_combined_data_loaders, get_dataset_stats
from models import get_model, count_parameters
from retraining import evaluate_thresholds, robust_segmentation_loss


def _bce_dice_loss(pred, target, smooth=1.0):
    """Backward-compatible alias for the shared class-aware training loss."""
    del smooth
    return robust_segmentation_loss(
        pred, target, clean_penalty=0.35, boundary_weight=0.10
    )


def train_model(
    model,
    train_loader,
    val_loader,
    model_name,
    epochs=15,
    lr=0.001,
    weight_decay=1e-4,
    patience=5,
    min_delta=1e-4,
    use_amp=True,
    grad_clip=1.0,
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    criterion = _bce_dice_loss
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    amp_enabled = bool(use_amp and device.type == 'cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled)

    train_losses = []
    val_losses = []
    val_accuracies = []
    val_ious = []
    val_dices = []
    val_precisions = []
    val_recalls = []
    best_val_iou = -1.0
    best_epoch = 0
    best_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    epochs_without_improvement = 0
    num_parameters = count_parameters(model)

    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        epoch_train_loss = 0.0
        num_train_batches = 0

        for images, masks in train_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16,
                enabled=amp_enabled,
            ):
                outputs = model(images)
                loss = criterion(outputs, masks)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            epoch_train_loss += loss.item()
            num_train_batches += 1

        avg_train_loss = epoch_train_loss / max(num_train_batches, 1)
        train_losses.append(avg_train_loss)

        model.eval()
        epoch_val_loss = 0.0
        num_val_batches = 0
        total_correct = 0
        total_pixels = 0
        total_intersection = 0
        total_union = 0
        total_pred_sum = 0
        total_target_sum = 0
        total_tp = 0
        total_fp = 0
        total_fn = 0

        with torch.inference_mode():
            for images, masks in val_loader:
                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                outputs = model(images)
                loss = criterion(outputs, masks)
                epoch_val_loss += loss.item()
                num_val_batches += 1

                preds = (outputs > 0.5).float()
                targets = masks

                total_correct += (preds == targets).sum().item()
                total_pixels += targets.numel()

                intersection = (preds * targets).sum().item()
                union = ((preds + targets) > 0).float().sum().item()
                total_intersection += intersection
                total_union += union
                total_pred_sum += preds.sum().item()
                total_target_sum += targets.sum().item()

                total_tp += intersection
                total_fp += (preds * (1 - targets)).sum().item()
                total_fn += ((1 - preds) * targets).sum().item()

        avg_val_loss = epoch_val_loss / max(num_val_batches, 1)
        val_losses.append(avg_val_loss)

        accuracy = total_correct / total_pixels
        iou = total_intersection / (total_union + 1e-7)
        dice = 2 * total_intersection / (total_pred_sum + total_target_sum + 1e-7)
        precision = total_tp / (total_tp + total_fp + 1e-7)
        recall = total_tp / (total_tp + total_fn + 1e-7)

        val_accuracies.append(accuracy)
        val_ious.append(iou)
        val_dices.append(dice)
        val_precisions.append(precision)
        val_recalls.append(recall)

        previous_best = best_val_iou
        if iou > best_val_iou:
            best_val_iou = iou
            best_epoch = epoch + 1
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        if iou > previous_best + min_delta:
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(f"[{model_name}] Epoch {epoch+1}/{epochs} - "
              f"Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, "
              f"Acc: {accuracy:.4f}, IoU: {iou:.4f}, Dice: {dice:.4f}")
        scheduler.step()

        if patience and epochs_without_improvement >= patience:
            print(
                f"[{model_name}] Early stopping after epoch {epoch + 1}; "
                "validation IoU did not improve."
            )
            break

    training_time = time.time() - start_time

    model.load_state_dict(best_state)
    print(f"[{model_name}] Restored best epoch {best_epoch} (val IoU {best_val_iou:.4f})")
    calibrated_metrics, _ = evaluate_thresholds(model, val_loader, device)
    calibrated_threshold = calibrated_metrics["threshold"]
    print(
        f"[{model_name}] Validation-calibrated threshold "
        f"{calibrated_threshold:.2f} (score "
        f"{calibrated_metrics['selection_score']:.4f})"
    )

    return {
        'model_name': model_name,
        'epochs': len(train_losses),
        'epochs_requested': epochs,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'val_accuracies': val_accuracies,
        'val_ious': val_ious,
        'val_dices': val_dices,
        'val_precisions': val_precisions,
        'val_recalls': val_recalls,
        'best_val_iou': best_val_iou,
        'best_epoch': best_epoch,
        'training_time': training_time,
        'num_parameters': num_parameters,
        'amp': amp_enabled,
        'weight_decay': weight_decay,
        'best_threshold': calibrated_threshold,
        'confirmation_threshold': min(
            0.90, max(0.65, calibrated_threshold + 0.15)
        ),
        'best_validation_metrics': calibrated_metrics,
    }


def evaluate_model(model, test_loader, threshold=0.5):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    total_correct = 0
    total_pixels = 0
    total_intersection = 0
    total_union = 0
    total_pred_sum = 0
    total_target_sum = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0

    samples = []

    with torch.inference_mode():
        for images, masks in test_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            outputs = model(images)

            preds = (outputs >= float(threshold)).float()
            targets = masks

            total_correct += (preds == targets).sum().item()
            total_pixels += targets.numel()

            intersection = (preds * targets).sum().item()
            union = ((preds + targets) > 0).float().sum().item()
            total_intersection += intersection
            total_union += union
            total_pred_sum += preds.sum().item()
            total_target_sum += targets.sum().item()

            total_tp += intersection
            total_fp += (preds * (1 - targets)).sum().item()
            total_fn += ((1 - preds) * targets).sum().item()

            if len(samples) < 5:
                for i in range(min(images.size(0), 5 - len(samples))):
                    samples.append((
                        images[i].cpu().numpy(),
                        masks[i].cpu().numpy(),
                        preds[i].cpu().numpy()
                    ))

    accuracy = total_correct / total_pixels
    iou = total_intersection / (total_union + 1e-7)
    dice = 2 * total_intersection / (total_pred_sum + total_target_sum + 1e-7)
    precision = total_tp / (total_tp + total_fp + 1e-7)
    recall = total_tp / (total_tp + total_fn + 1e-7)
    f1_score = 2 * precision * recall / (precision + recall + 1e-7)

    metrics = {
        'accuracy': accuracy,
        'iou': iou,
        'dice': dice,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
    }

    return metrics, samples


def save_results(all_results, save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs("saved_models", exist_ok=True)

    json_data = {}
    for result in all_results:
        name = result['model_name']
        json_data[name] = {
            'model_name': name,
            'train_losses': result['train_losses'],
            'val_losses': result['val_losses'],
            'val_accuracies': result['val_accuracies'],
            'val_ious': result['val_ious'],
            'val_dices': result['val_dices'],
            'val_precisions': result['val_precisions'],
            'val_recalls': result['val_recalls'],
            'best_epoch': result['best_epoch'],
            'training_time': result['training_time'],
            'num_parameters': result['num_parameters'],
            'test_metrics': result['test_metrics'],
            'best_threshold': result.get('best_threshold', 0.5),
            'confirmation_threshold': result.get('confirmation_threshold', 0.80),
            'best_validation_metrics': result.get('best_validation_metrics', {}),
        }

    with open(os.path.join(save_dir, "results.json"), 'w') as f:
        json.dump(json_data, f, indent=2)

    plt.figure(figsize=(10, 6))
    for result in all_results:
        plt.plot(
            range(1, len(result['train_losses']) + 1),
            result['train_losses'], label=result['model_name']
        )
    plt.xlabel('Epoch')
    plt.ylabel('Training Loss')
    plt.title('Training Loss Curves')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "training_loss_curves.png"), dpi=150, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(10, 6))
    for result in all_results:
        plt.plot(
            range(1, len(result['val_ious']) + 1),
            result['val_ious'], label=result['model_name']
        )
    plt.xlabel('Epoch')
    plt.ylabel('Validation IoU')
    plt.title('Validation IoU Curves')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "validation_iou_curves.png"), dpi=150, bbox_inches='tight')
    plt.close()

    metric_names = ['accuracy', 'iou', 'dice', 'precision', 'recall']
    model_names = [r['model_name'] for r in all_results]
    x = np.arange(len(metric_names))
    width = 0.25

    plt.figure(figsize=(12, 6))
    for i, result in enumerate(all_results):
        values = [result['test_metrics'][m] for m in metric_names]
        plt.bar(x + i * width, values, width, label=result['model_name'])
    plt.xlabel('Metric')
    plt.ylabel('Score')
    plt.title('Test Metrics Comparison')
    plt.xticks(x + width, metric_names)
    plt.legend()
    plt.grid(True, axis='y')
    plt.savefig(os.path.join(save_dir, "test_metrics_comparison.png"), dpi=150, bbox_inches='tight')
    plt.close()

    for result in all_results:
        name = result['model_name'].replace(' ', '_').replace('+', 'plus')
        if 'samples' in result and result['samples']:
            for idx, (image, mask_true, mask_pred) in enumerate(result['samples']):
                fig, axes = plt.subplots(1, 3, figsize=(12, 4))
                axes[0].imshow(np.transpose(image, (1, 2, 0)))
                axes[0].set_title('Image')
                axes[0].axis('off')
                axes[1].imshow(mask_true.squeeze(), cmap='gray')
                axes[1].set_title('Ground Truth')
                axes[1].axis('off')
                axes[2].imshow(mask_pred.squeeze(), cmap='gray')
                axes[2].set_title('Prediction')
                axes[2].axis('off')
                plt.suptitle(f'{result["model_name"]} - Sample {idx+1}')
                plt.savefig(os.path.join(save_dir, f"{name}_sample_{idx+1}.png"), dpi=150, bbox_inches='tight')
                plt.close()

        torch.save(result['model'].state_dict(), os.path.join("saved_models", f"{name}.pth"))


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Train and compare the oil-spill segmentation models."
    )
    parser.add_argument(
        "--models", nargs="+",
        choices=("CNN", "DeepLabV3+", "Hybrid CNN-Transformer"),
        default=("CNN", "DeepLabV3+", "Hybrid CNN-Transformer"),
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--target-size", type=int, choices=(64, 96, 128), default=64)
    parser.add_argument("--max-train", type=int, default=6000)
    parser.add_argument("--max-val", type=int, default=900)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument(
        "--workers", type=int,
        default=max(0, min(4, (os.cpu_count() or 2) - 1)),
    )
    parser.add_argument(
        "--amp", action=argparse.BooleanOptionalAction, default=True,
        help="use CUDA mixed precision when a GPU is available",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = _parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")

    print("Downloading dataset...")
    download_dataset()

    print("\nDataset Statistics:")
    stats = get_dataset_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")

    print("\nCreating data loaders...")
    train_loader, val_loader, test_loader, split_info = get_combined_data_loaders(
        batch_size=args.batch_size,
        target_size=args.target_size,
        max_train=args.max_train,
        max_val=args.max_val,
        num_workers=args.workers,
        seed=args.seed,
    )
    print(f"  Train: {split_info['train']}, Val: {split_info['val']}, Test: {split_info['test']}")
    print(f"  Selected by source: {split_info['selected_sources']}")

    all_results = []

    for model_name in args.models:
        print(f"\n{'='*60}")
        print(f"Training {model_name}...")
        print(f"{'='*60}")

        model = get_model(model_name)
        print(f"Parameters: {count_parameters(model):,}")

        result = train_model(
            model, train_loader, val_loader, model_name,
            epochs=args.epochs, lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience, use_amp=args.amp,
            grad_clip=args.grad_clip,
        )

        print(f"\nEvaluating {model_name} on test set...")
        test_metrics, samples = evaluate_model(
            model, test_loader, threshold=result['best_threshold']
        )
        result['test_metrics'] = test_metrics
        result['samples'] = samples
        result['model'] = model

        print(f"Test Results - Acc: {test_metrics['accuracy']:.4f}, "
              f"IoU: {test_metrics['iou']:.4f}, Dice: {test_metrics['dice']:.4f}, "
              f"Precision: {test_metrics['precision']:.4f}, Recall: {test_metrics['recall']:.4f}")

        all_results.append(result)

    print(f"\n{'='*60}")
    print("Saving results...")
    save_results(all_results)
    print("Results saved to 'results/' and models saved to 'saved_models/'")

    print(f"\n{'='*60}")
    print("Final Comparison Table")
    print(f"{'='*60}")
    print(f"{'Model':<25} {'Params':>10} {'Acc':>8} {'IoU':>8} {'Dice':>8} {'Prec':>8} {'Recall':>8} {'Time(s)':>10}")
    print("-" * 90)

    best_model = None
    best_iou = 0.0

    for result in all_results:
        tm = result['test_metrics']
        print(f"{result['model_name']:<25} {result['num_parameters']:>10,} "
              f"{tm['accuracy']:>8.4f} {tm['iou']:>8.4f} {tm['dice']:>8.4f} "
              f"{tm['precision']:>8.4f} {tm['recall']:>8.4f} {result['training_time']:>10.1f}")
        if tm['iou'] > best_iou:
            best_iou = tm['iou']
            best_model = result['model_name']

    print(f"\nBest model based on IoU: {best_model} (IoU: {best_iou:.4f})")


if __name__ == "__main__":
    main()
