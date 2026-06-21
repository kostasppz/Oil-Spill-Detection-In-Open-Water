import matplotlib
matplotlib.use('Agg')
import os, json, time, sys
import numpy as np
import torch
import torch.nn as nn
from dataset import get_data_loaders, get_combined_data_loaders
from models import get_model, count_parameters
from train import train_model, evaluate_model

model_name = sys.argv[1]
epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 2
use_combined = (len(sys.argv) > 3 and sys.argv[3] == "combined")

print(f"Training {model_name} for {epochs} epochs (combined={use_combined})...")
if use_combined:
    train_loader, val_loader, test_loader, info = get_combined_data_loaders(
        batch_size=32, target_size=64, max_train=2500, max_val=600)
    print(f"Sources: {info['sources']}")
else:
    train_loader, val_loader, test_loader, info = get_data_loaders(
        batch_size=32, target_size=64, max_train=1000, max_val=300)
print(f"Data: train={info['train']}, val={info['val']}, test={info['test']}")

model = get_model(model_name)
print(f"Parameters: {count_parameters(model):,}")

result = train_model(model, train_loader, val_loader, model_name, epochs=epochs, lr=0.001)

print(f"\nEvaluating on test set...")
test_metrics, samples = evaluate_model(model, test_loader)
result['test_metrics'] = test_metrics

os.makedirs('saved_models', exist_ok=True)
name = model_name.replace('+', 'plus').replace(' ', '_')
torch.save(model.state_dict(), f'saved_models/{name}.pth')

print(f"\n{model_name} Results:")
print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
print(f"  IoU: {test_metrics['iou']:.4f}")
print(f"  Dice: {test_metrics['dice']:.4f}")
print(f"  Precision: {test_metrics['precision']:.4f}")
print(f"  Recall: {test_metrics['recall']:.4f}")
print(f"  Training time: {result['training_time']:.1f}s")

# Save incremental result
os.makedirs('results', exist_ok=True)
result_file = f'results/{name}_result.json'
save_data = {
    'model_name': model_name,
    'num_parameters': result['num_parameters'],
    'training_time': result['training_time'],
    'train_losses': result['train_losses'],
    'val_losses': result['val_losses'],
    'val_accuracies': result['val_accuracies'],
    'val_ious': result['val_ious'],
    'val_dices': result['val_dices'],
    'val_precisions': result['val_precisions'],
    'val_recalls': result['val_recalls'],
    'test_metrics': result['test_metrics'],
    'best_epoch': result['best_epoch']
}
json.dump(save_data, open(result_file, 'w'), indent=2)

# Save sample predictions
import matplotlib.pyplot as plt
model.eval()
with torch.no_grad():
    for batch_idx, (images, masks) in enumerate(test_loader):
        if batch_idx > 0:
            break
        outputs = model(images)
        preds = (outputs > 0.5).float()
        for i in range(min(3, images.size(0))):
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            img = images[i].numpy().transpose(1, 2, 0)
            axes[0].imshow(img)
            axes[0].set_title('Input')
            axes[0].axis('off')
            axes[1].imshow(masks[i].squeeze().numpy(), cmap='gray')
            axes[1].set_title('Ground Truth')
            axes[1].axis('off')
            axes[2].imshow(preds[i].squeeze().numpy(), cmap='gray')
            axes[2].set_title('Prediction')
            axes[2].axis('off')
            plt.suptitle(f'{model_name} - Sample {i+1}')
            plt.savefig(f'results/{name}_sample_{i+1}.png', dpi=150, bbox_inches='tight')
            plt.close()

print(f"\nDone! Model saved to saved_models/{name}.pth")
