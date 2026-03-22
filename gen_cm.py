import matplotlib.pyplot as plt
import numpy as np

cm = np.array([
    [90, 5, 1, 11],
    [1, 119, 8, 4],
    [2, 14, 136, 11],
    [100, 80, 121, 1373]
])
classes = ['glass', 'metal', 'paper', 'plastic']

fig, ax = plt.subplots(figsize=(8, 6))
cax = ax.matshow(cm, cmap=plt.cm.Blues, alpha=0.8)
fig.colorbar(cax)

ax.set_xticks(np.arange(len(classes)))
ax.set_yticks(np.arange(len(classes)))
ax.set_xticklabels(classes, rotation=45)
ax.set_yticklabels(classes)
plt.xlabel('Predicted Label', fontweight='bold')
plt.ylabel('True Label', fontweight='bold')
ax.xaxis.set_ticks_position('bottom')


for i in range(len(classes)):
    for j in range(len(classes)):
        ax.text(j, i, str(cm[i, j]), va='center', ha='center')

plt.title('Final Validation Confusion Matrix', pad=20, fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
