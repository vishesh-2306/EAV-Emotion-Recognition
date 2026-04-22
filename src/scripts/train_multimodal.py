import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
import copy
from src.data.EAV_datasplit import EAVDataSplit

# Import our custom dataset and model
from src.data.multimodal_dataset import EAVMultimodalDataset, load_subject_multimodal
from src.models.multimodal_model import EAVMultimodalFusionNetwork

def main():
    # Setup Device
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    DATA_ROOT = r'C:\Users\minho.lee\Dropbox\Datasets\EAV' # Fallback default
    
    # Quick override to use absolute project path if available to Mac user
    LOCAL_ROOT = '/Users/visheshkasuhal/EAV_Project/data/EAV-main/Datasets/EAV'
    if os.path.exists('/Users/visheshkasuhal/EAV_Project/data'):
        DATA_ROOT = '/Users/visheshkasuhal/EAV_Project/data'
    
    # ---------------------------------------------
    # 1. Load the data for ALL Subjects
    # ---------------------------------------------
    all_train_eeg, all_test_eeg = [], []
    all_train_aud, all_test_aud = [], []
    all_train_vis, all_test_vis = [], []
    all_train_y, all_test_y = [], []
    
    for subject_id in range(1, 43):
        eeg_data, aud_data, vis_data, labels = load_subject_multimodal(subject_id, DATA_ROOT)
        if eeg_data is None:
            continue
            
        # BINARY FILTER: Keep only classes 1 (Sadness) and 3 (Happiness)
        valid_mask = np.isin(labels, [1, 3])
        if not np.any(valid_mask): continue
        
        eeg_data = eeg_data[valid_mask]
        aud_data = aud_data[valid_mask]
        vis_data = vis_data[valid_mask]
        labels = labels[valid_mask]
        
        # Remap: 1 -> 0, 3 -> 1
        labels = np.where(labels == 1, 0, 1)

        tr_idx = []
        te_idx = []
        for class_idx in range(2):
            class_mask = np.where(labels == class_idx)[0]
            if len(class_mask) == 0: continue
            
            # 70/30 split logic
            split_point = int(len(class_mask)*0.7)
            tr_idx.extend(class_mask[:split_point])
            te_idx.extend(class_mask[split_point:])
            
        tr_idx = np.array(tr_idx)
        te_idx = np.array(te_idx)
        
        all_train_eeg.append(eeg_data[tr_idx])
        all_test_eeg.append(eeg_data[te_idx])
        all_train_aud.append(aud_data[tr_idx])
        all_test_aud.append(aud_data[te_idx])
        all_train_vis.append(vis_data[tr_idx])
        all_test_vis.append(vis_data[te_idx])
        all_train_y.append(labels[tr_idx])
        all_test_y.append(labels[te_idx])
        
    train_eeg = np.concatenate(all_train_eeg, axis=0)
    test_eeg = np.concatenate(all_test_eeg, axis=0)
    train_aud = np.concatenate(all_train_aud, axis=0)
    test_aud = np.concatenate(all_test_aud, axis=0)
    train_vis = np.concatenate(all_train_vis, axis=0)
    test_vis = np.concatenate(all_test_vis, axis=0)
    train_y = np.concatenate(all_train_y, axis=0)
    test_y = np.concatenate(all_test_y, axis=0)

    # Create PyTorch datasets
    train_dataset = EAVMultimodalDataset(train_eeg, train_aud, train_vis, train_y)
    test_dataset = EAVMultimodalDataset(test_eeg, test_aud, test_vis, test_y)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

    print(f"Train samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    # ---------------------------------------------
    # 2. Build the Model
    # ---------------------------------------------
    model = EAVMultimodalFusionNetwork(num_classes=2, embedding_dim=128)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)

    # ---------------------------------------------
    # 3. Training Loop
    # ---------------------------------------------
    epochs = 20
    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        corrects = 0
        total = 0

        for batch_idx, (b_eeg, b_aud, b_vis, b_y) in enumerate(train_loader):
            b_eeg = b_eeg.to(device)
            b_aud = b_aud.to(device)
            b_vis = b_vis.to(device)
            b_y = b_y.to(device)

            optimizer.zero_grad()

            logits = model(b_eeg, b_aud, b_vis)
            loss = criterion(logits, b_y)
            
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * b_y.size(0)
            preds = torch.argmax(logits, dim=1)
            corrects += torch.sum(preds == b_y).item()
            total += b_y.size(0)

        epoch_loss = running_loss / total
        epoch_acc = corrects / total

        # Evaluation
        model.eval()
        val_loss = 0.0
        val_corrects = 0
        val_total = 0
        with torch.no_grad():
            for b_eeg, b_aud, b_vis, b_y in test_loader:
                b_eeg = b_eeg.to(device)
                b_aud = b_aud.to(device)
                b_vis = b_vis.to(device)
                b_y = b_y.to(device)

                logits = model(b_eeg, b_aud, b_vis)
                loss = criterion(logits, b_y)

                val_loss += loss.item() * b_y.size(0)
                preds = torch.argmax(logits, dim=1)
                val_corrects += torch.sum(preds == b_y).item()
                val_total += b_y.size(0)

        val_epoch_loss = val_loss / val_total
        val_epoch_acc = val_corrects / val_total

        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f} - Val Loss: {val_epoch_loss:.4f} Val Acc: {val_epoch_acc:.4f}")

        # Save Best Model
        if val_epoch_acc > best_acc:
            best_acc = val_epoch_acc
            best_model_wts = copy.deepcopy(model.state_dict())

    print(f"Training Complete. Best Validation Accuracy: {best_acc:.4f}")
    
    # Save to disk
    torch.save(best_model_wts, "best_multimodal_model.pth")
    print("Saved best_multimodal_model.pth")

if __name__ == "__main__":
    main()
