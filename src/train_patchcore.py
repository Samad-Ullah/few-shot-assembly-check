import os
import glob
import random
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torchvision import transforms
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
    print("Loading frozen DINOv2 ViT-S/14 for patch-level anomaly detection...")
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    model.eval().to(DEVICE)
    return model

@torch.no_grad()
def extract_patch_tokens(model, split_dir, checkpoint):
    all_patches, labels = [], []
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
            patch_tokens = model.get_intermediate_layers(tensor, n=1)[0].squeeze(0).cpu().numpy()
            patch_tokens = patch_tokens / (np.linalg.norm(patch_tokens, axis=-1, keepdims=True) + 1e-8)
            all_patches.append(patch_tokens)
            labels.append(label_idx)
    return np.array(all_patches), np.array(labels)

def score_images(memory_bank, test_patches):
    scores = []
    for img_patches in test_patches:
        dists = np.linalg.norm(img_patches[:, None, :] - memory_bank[None, :, :], axis=-1)
        min_patch_dists = dists.min(axis=1)
        scores.append(float(min_patch_dists.max()))
    return np.array(scores)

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
        print(f"\n--- PatchCore Memory Bank Evaluation: {cp} ---")
        P_train, y_train = extract_patch_tokens(model, train_root, cp)
        P_test, y_test = extract_patch_tokens(model, test_root, cp)

        if len(P_train) == 0 or len(P_test) == 0:
            continue

        ok_indices = np.where(y_train == 0)[0]

        for k in SHOTS_LIST:
            if len(ok_indices) < k:
                print(f"Skipping {k}-shot (need at least {k} OK images).")
                continue
            accs, frrs, mrs = [], [], []
            for trial in range(NUM_TRIALS):
                rng = np.random.default_rng(SEED + trial)
                sel_ok = rng.choice(ok_indices, size=k, replace=False)

                bank = P_train[sel_ok].reshape(-1, P_train.shape[-1])
                sub_idx = rng.choice(len(bank), size=max(64, len(bank) // 4), replace=False)
                memory_bank = bank[sub_idx]

                train_ok_scores = score_images(memory_bank, P_train[sel_ok])
                threshold = np.percentile(train_ok_scores, 95) * 1.05

                test_scores = score_images(memory_bank, P_test)
                preds = (test_scores > threshold).astype(int)

                acc, frr, mr = compute_plant_metrics(y_test, preds)
                accs.append(acc)
                frrs.append(frr)
                mrs.append(mr)

            results.append({
                "Checkpoint": cp,
                "Method": "PatchCore_OK_Only",
                "OK_Shots": k,
                "Accuracy_%": round(np.mean(accs), 2),
                "False_Reject_%": round(np.mean(frrs), 2),
                "Miss_Rate_%": round(np.mean(mrs), 2),
            })


    if results:
        df = pd.DataFrame(results)
        print("\n=== OK-Only Anomaly Detection Results ===")
        print(df.to_string(index=False))
        os.makedirs("reports", exist_ok=True)
        df.to_csv("reports/patchcore_results.csv", index=False)
        print("\nSaved table to reports/patchcore_results.csv")

if __name__ == "__main__":
    main()