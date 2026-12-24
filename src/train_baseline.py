import os
import glob
import random
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torchvision import transforms
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")
SHOTS_LIST = [5, 20, 100]
NUM_TRIALS = 5

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def load_dinov2():
    print("Loading frozen DINOv2 ViT-S/14 backbone...")
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    model.eval().to(DEVICE)
    return model

@torch.no_grad()
def extract_split_features(model, split_dir, checkpoint):
    features, labels = [], []
    for label_idx, class_name in enumerate(["ok", "not_ok"]):
        folder = os.path.join(split_dir, checkpoint, class_name)
        img_paths = sorted(
            glob.glob(os.path.join(folder, "*.jpg")) +
            glob.glob(os.path.join(folder, "*.jpeg")) +
            glob.glob(os.path.join(folder, "*.png"))
        )
        for path in img_paths:
            img = Image.open(path).convert("RGB")
            tensor = transform(img).unsqueeze(0).to(DEVICE)
            emb = model(tensor).squeeze(0).cpu().numpy()
            emb = emb / (np.linalg.norm(emb) + 1e-8)
            features.append(emb)
            labels.append(label_idx)
    return np.array(features), np.array(labels)

def compute_plant_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = (tp + tn) / (tp + tn + fp + fn)
    frr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    miss_rate = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    return acc * 100, frr * 100, miss_rate * 100

def main():
    train_root = "data/raw/train_pool"
    test_root = "data/raw/test_set"

    checkpoints = sorted([
        d for d in os.listdir(train_root)
        if os.path.isdir(os.path.join(train_root, d))
    ])

    model = load_dinov2()
    results = []

    for cp in checkpoints:
        print(f"\n--- Evaluating checkpoint: {cp} ---")
        X_train, y_train = extract_split_features(model, train_root, cp)
        X_test, y_test = extract_split_features(model, test_root, cp)

        if len(X_train) == 0 or len(X_test) == 0:
            print(f"Skipping {cp}: no images found yet.")
            continue

        ok_indices = np.where(y_train == 0)[0]
        nok_indices = np.where(y_train == 1)[0]

        for k in SHOTS_LIST:
            if len(ok_indices) < k or len(nok_indices) < k:
                print(f"Skipping {k}-shot (need at least {k} images per class).")
                continue

            accs, frrs, mrs = [], [], []
            for trial in range(NUM_TRIALS):
                rng = np.random.default_rng(SEED + trial)
                sel_ok = rng.choice(ok_indices, size=k, replace=False)
                sel_nok = rng.choice(nok_indices, size=k, replace=False)
                idx = np.concatenate([sel_ok, sel_nok])

                clf = LogisticRegression(max_iter=1000, C=1.0)
                clf.fit(X_train[idx], y_train[idx])
                preds = clf.predict(X_test)

                acc, frr, mr = compute_plant_metrics(y_test, preds)
                accs.append(acc)
                frrs.append(frr)
                mrs.append(mr)

            results.append({
                "Checkpoint": cp,
                "Shots_per_class": k,
                "Accuracy_%": round(np.mean(accs), 2),
                "False_Reject_%": round(np.mean(frrs), 2),
                "Miss_Rate_%": round(np.mean(mrs), 2),
            })

    if results:
        df = pd.DataFrame(results)
        print("\n=== Few-Shot Supervised Baseline Results ===")
        print(df.to_string(index=False))
        os.makedirs("reports", exist_ok=True)
        df.to_csv("reports/baseline_results.csv", index=False)
        print("\nSaved table to reports/baseline_results.csv")
    else:
        print("\nNo results generated yet—add images to data/raw/ first.")

if __name__ == "__main__":
    main()