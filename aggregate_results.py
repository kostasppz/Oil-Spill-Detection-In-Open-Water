import matplotlib
matplotlib.use('Agg')
import json, os
import matplotlib.pyplot as plt
import numpy as np

MODELS = [("CNN", "CNN"),
          ("DeepLabV3+", "DeepLabV3plus"),
          ("Hybrid CNN-Transformer", "Hybrid_CNN-Transformer")]

results = {}
for display, fname in MODELS:
    path = f"results/{fname}_result.json"
    if not os.path.exists(path):
        print(f"missing {path}"); continue
    with open(path) as f:
        results[display] = json.load(f)

with open("results/results.json", "w") as f:
    json.dump(results, f, indent=2)
print("wrote results/results.json")

colors = {'CNN': '#00D4AA', 'DeepLabV3+': '#7AB8FF', 'Hybrid CNN-Transformer': '#FFA502'}

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for name, r in results.items():
    ep = range(1, len(r['train_losses']) + 1)
    axes[0].plot(ep, r['train_losses'], '-o', label=f"{name} train", color=colors[name])
    axes[0].plot(ep, r['val_losses'], '--s', label=f"{name} val", color=colors[name], alpha=0.6)
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss'); axes[0].set_title('Training & Validation Loss')
axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
for name, r in results.items():
    ep = range(1, len(r['val_ious']) + 1)
    axes[1].plot(ep, r['val_ious'], '-o', label=name, color=colors[name], linewidth=2)
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('IoU'); axes[1].set_title('Validation IoU')
axes[1].legend(); axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig('results/training_curves.png', dpi=130, bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(8, 4.5))
for name, r in results.items():
    ep = range(1, len(r['val_ious']) + 1)
    ax.plot(ep, r['val_ious'], '-o', label=name, color=colors[name], linewidth=2)
ax.set_xlabel('Epoch'); ax.set_ylabel('Validation IoU')
ax.set_title('Validation IoU Curves'); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('results/val_iou_curves.png', dpi=130, bbox_inches='tight')
plt.close()

metrics_keys = ['accuracy', 'iou', 'dice', 'precision', 'recall']
names = list(results.keys())
x = np.arange(len(metrics_keys))
width = 0.25
fig, ax = plt.subplots(figsize=(11, 5))
for i, name in enumerate(names):
    vals = [results[name]['test_metrics'][k] for k in metrics_keys]
    ax.bar(x + i * width - width, vals, width, label=name, color=colors[name])
ax.set_xticks(x); ax.set_xticklabels([k.capitalize() for k in metrics_keys])
ax.set_ylabel('Score'); ax.set_ylim(0, 1)
ax.set_title('Test Set — Model Comparison')
ax.legend(); ax.grid(alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('results/model_comparison.png', dpi=130, bbox_inches='tight')
plt.close()

print("Wrote training_curves.png, val_iou_curves.png, model_comparison.png")
for name, r in results.items():
    m = r['test_metrics']
    print(f"  {name}: IoU={m['iou']:.4f}  Dice={m['dice']:.4f}  Acc={m['accuracy']:.4f}")
