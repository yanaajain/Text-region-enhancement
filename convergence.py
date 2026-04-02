import json
import matplotlib.pyplot as plt

# Load JSON data
with open("results_compare.json", "r", encoding="utf-8") as f:
    results = json.load(f)

# Extract training history
history = results["dl_icdar_history"]
epochs = history["epoch"]
train_loss = history["train_loss"]
val_loss = history["val_loss"]
val_f1 = history["val_f1"]

# Best epoch from JSON
best_epoch = 20

# Find index of best epoch
best_idx = epochs.index(best_epoch)

# Common style settings
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

# Plot 1: Loss Convergence
plt.figure(figsize=(10, 6))
plt.plot(epochs, train_loss, marker="o", linewidth=2, label="Training Loss")
plt.plot(epochs, val_loss, marker="s", linewidth=2, label="Validation Loss")

plt.scatter(epochs[best_idx], val_loss[best_idx], color="red", s=80, zorder=5)
plt.annotate(
    f"Best Epoch = {best_epoch}",
    (epochs[best_idx], val_loss[best_idx]),
    textcoords="offset points",
    xytext=(10, -15),
    ha="left",
    color="red",
    fontsize=11
)

plt.title("Training vs Validation Loss (Convergence Analysis)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("loss_convergence.png", dpi=300)
plt.show()

# Plot 2: Performance Convergence
plt.figure(figsize=(10, 6))
plt.plot(epochs, val_f1, marker="^", linewidth=2, color="green", label="Validation F1 Score")

plt.scatter(epochs[best_idx], val_f1[best_idx], color="red", s=80, zorder=5)
plt.annotate(
    f"Best Epoch = {best_epoch}",
    (epochs[best_idx], val_f1[best_idx]),
    textcoords="offset points",
    xytext=(10, 10),
    ha="left",
    color="red",
    fontsize=11
)

plt.title("Validation F1 Score over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Score")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("f1_convergence.png", dpi=300)
plt.show()