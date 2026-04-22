import torch
from torch.utils.data import DataLoader
import numpy as np
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import torch.nn.functional as F

from src.data.multimodal_dataset import EAVMultimodalDataset, load_subject_multimodal
from src.models.multimodal_model import EAVMultimodalFusionNetwork

# Class Mappings (Remapped to binary logic)
EMOTION_CLASSES = ['Sadness', 'Happiness']

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # Set up Data Root
    DATA_ROOT = r'C:\Users\minho.lee\Dropbox\Datasets\EAV' # Fallback
    if os.path.exists('/Users/visheshkasuhal/EAV_Project/data'):
        DATA_ROOT = '/Users/visheshkasuhal/EAV_Project/data'

    # ---------------------------------------------
    # 1. Load ONLY Test Data
    # ---------------------------------------------
    print("Loading test data...")
    all_test_eeg, all_test_aud, all_test_vis, all_test_y = [], [], [], []

    # Loop over all 42 subjects
    for subject_id in range(1, 43):
        eeg_data, aud_data, vis_data, labels = load_subject_multimodal(subject_id, DATA_ROOT)
        if eeg_data is None:
            continue
            
        # BINARY FILTER
        valid_mask = np.isin(labels, [1, 3])
        if not np.any(valid_mask): continue
        
        eeg_data = eeg_data[valid_mask]
        aud_data = aud_data[valid_mask]
        vis_data = vis_data[valid_mask]
        labels = labels[valid_mask]
        
        # Remap: 1 -> 0, 3 -> 1
        labels = np.where(labels == 1, 0, 1)
            
        te_idx = []
        for class_idx in range(2):
            class_mask = np.where(labels == class_idx)[0]
            if len(class_mask) == 0: continue
            
            # The exact same 70/30 split logic, but extracting the 30% remainder
            split_point = int(len(class_mask) * 0.7)
            te_idx.extend(class_mask[split_point:])
            
        te_idx = np.array(te_idx)
        
        all_test_eeg.append(eeg_data[te_idx])
        all_test_aud.append(aud_data[te_idx])
        all_test_vis.append(vis_data[te_idx])
        all_test_y.append(labels[te_idx])

    if not all_test_eeg:
        print("No evaluation data could be loaded. Ensure the subject data exists.")
        return

    test_eeg = np.concatenate(all_test_eeg, axis=0)
    test_aud = np.concatenate(all_test_aud, axis=0)
    test_vis = np.concatenate(all_test_vis, axis=0)
    test_y = np.concatenate(all_test_y, axis=0)

    test_dataset = EAVMultimodalDataset(test_eeg, test_aud, test_vis, test_y)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    print(f"Total Test Samples: {len(test_dataset)}")

    # ---------------------------------------------
    # 2. Load Model
    # ---------------------------------------------
    model_path = "best_multimodal_model.pth"
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found. Please train the model first.")
        return

    model = EAVMultimodalFusionNetwork(num_classes=2, embedding_dim=128)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # ---------------------------------------------
    # 3. Model Inference
    # ---------------------------------------------
    y_true = []
    y_pred = []
    y_probs = []

    print("Running inference... this may take a moment.")
    with torch.no_grad():
        for b_eeg, b_aud, b_vis, b_y in test_loader:
            b_eeg, b_aud, b_vis = b_eeg.to(device), b_aud.to(device), b_vis.to(device)
            
            logits = model(b_eeg, b_aud, b_vis)
            preds = torch.argmax(logits, dim=1)
            
            # Calculate raw probability for Class 1 (Happiness) required for ROC curves
            probs = F.softmax(logits, dim=1)[:, 1]
            y_probs.extend(probs.cpu().numpy())
            
            y_pred.extend(preds.cpu().numpy())
            y_true.extend(b_y.numpy())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_probs = np.array(y_probs)

    # ---------------------------------------------
    # 4. Generate Classification Report
    # ---------------------------------------------
    print("\n" + "="*50)
    print("Classification Report")
    print("="*50)
    report = classification_report(y_true, y_pred, target_names=EMOTION_CLASSES)
    print(report)
    
    # Extract numerical matrix for plotting
    report_dict = classification_report(y_true, y_pred, target_names=EMOTION_CLASSES, output_dict=True)
    
    # Plot precision, recall, and f1-score comparison
    metrics = ['precision', 'recall', 'f1-score']
    
    x = np.arange(len(EMOTION_CLASSES))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create grouped bars
    for i, metric in enumerate(metrics):
        values = [report_dict[cls][metric] for cls in EMOTION_CLASSES]
        ax.bar(x + i*width, values, width, label=metric.capitalize())
        
    # Draw a line for overall accuracy
    overall_acc = report_dict['accuracy']
    ax.axhline(y=overall_acc, color='r', linestyle='--', label=f'Overall Accuracy ({overall_acc:.2f})')
        
    ax.set_ylabel('Score (0.0 to 1.0)')
    ax.set_title('Model Performance Metrics by Emotion Class')
    ax.set_xticks(x + width)
    ax.set_xticklabels(EMOTION_CLASSES)
    ax.set_ylim([0.0, 1.05])
    ax.legend(loc='lower left')
    
    # Save Image
    os.makedirs('docs/images', exist_ok=True)
    metric_save_path = 'docs/images/classification_metrics.png'
    plt.savefig(metric_save_path, bbox_inches='tight', dpi=300)
    plt.close()
    
    print(f"\nSaved metrics bar plot to: {metric_save_path}")

    # ---------------------------------------------
    # 5. Plot Confusion Matrix
    # ---------------------------------------------
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=EMOTION_CLASSES, 
                yticklabels=EMOTION_CLASSES)
    
    plt.title('Multimodal Emotion Recognition Confusion Matrix')
    plt.ylabel('Actual Emotion')
    plt.xlabel('Predicted Emotion')
    
    # Save image
    os.makedirs('docs/images', exist_ok=True)
    save_path = 'docs/images/confusion_matrix.png'
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"\nSaved confusion matrix to: {save_path}")
    
    # ---------------------------------------------
    # 6. Plot ROC / AUC Curve (Probability Modeling)
    # ---------------------------------------------
    # The ROC Curve evaluates True Positive vs False Positive rates independently of 50/50 thresholds.
    # Area Under Curve (AUC) represents the absolute chance your model can distinguish right from wrong! (1.0 = flawless)
    fpr, tpr, thresholds = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) - Binary Emotion Model')
    plt.legend(loc="lower right")
    
    roc_save_path = 'docs/images/roc_curve.png'
    plt.savefig(roc_save_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"Saved ROC curve plot to: {roc_save_path}")

if __name__ == "__main__":
    main()
