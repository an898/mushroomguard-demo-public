import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.dataset_utils import get_dataloaders
from src.model import build_model


def load_model(model_path="best_model.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(model_path, map_location=device)
    class_names = checkpoint["class_names"]

    model = build_model(num_classes=len(class_names), fine_tune=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, class_names, device


def evaluate():
    # Load model
    model, class_names, device = load_model()

    # Load test data
    _, _, test_loader, _, _ = get_dataloaders(data_dir="data")

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)

            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    # Metrics
    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average=None)
    recall = recall_score(all_labels, all_preds, average=None)
    f1 = f1_score(all_labels, all_preds, average=None)
    cm = confusion_matrix(all_labels, all_preds)

    print("\n=== EVALUATION RESULTS ===")
    print(f"\nAccuracy: {acc:.4f}")

    print("\nPer-class metrics:")
    for i, class_name in enumerate(class_names):
        print(f"\nClass: {class_name}")
        print(f"Precision: {precision[i]:.4f}")
        print(f"Recall:    {recall[i]:.4f}")
        print(f"F1-score:  {f1[i]:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nFull Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))


if __name__ == "__main__":
    evaluate()