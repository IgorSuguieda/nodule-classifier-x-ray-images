from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve)
import numpy as np
from matplotlib import pyplot as plt
def CustomConfusionMatrix(y_true, y_pred, model, dataset):
    TN, FP, FN, TP = confusion_matrix(y_true, y_pred).ravel()

    cm_plot = np.array([
        [TP, FN],
        [FP, TN]
    ])

    plt.figure(figsize=(6, 5))

    # 'cmap' define a paleta de cores (ex: 'Blues', 'Greens', 'cividis', 'Blues_r')
    plt.imshow(cm_plot, cmap='Blues')
    # plt.colorbar()

    # X = Predito
    plt.xticks([0, 1], ['Nódulo', 'Não Nódulo'])
    plt.xlabel('Predição')

    # Y = Real
    plt.yticks([0, 1], ['Nódulo', 'Não Nódulo'])
    plt.ylabel('Rótulo Esperado')

    plt.title('Matriz de Confusão')

    # Insere os rótulos com ajuste de contraste
    limiar = cm_plot.max() / 2.0
    for i in range(2):
        for j in range(2):
            cor_texto = 'white' if cm_plot[i, j] > limiar else 'black'
            plt.text(
                j,
                i,
                f'{cm_plot[i, j]:,}',
                ha='center',
                va='center',
                color=cor_texto,
                fontsize=11
            )

    plt.tight_layout()
    plt.savefig(f'{model}_{dataset}.png', dpi=300)
    plt.show()
