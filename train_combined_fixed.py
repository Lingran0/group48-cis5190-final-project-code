# -*- coding: utf-8 -*-
import copy
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

from preprocess import prepare_data
from model import get_model


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_batches(X, y, batch_size=64, shuffle=True):
    indices = np.arange(len(X))
    if shuffle:
        np.random.shuffle(indices)

    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start:start + batch_size]
        batch_x = [X[i] for i in batch_idx]
        batch_y = [y[i] for i in batch_idx]
        yield batch_x, batch_y


@torch.no_grad()
def evaluate(model, X, y, batch_size=64):
    model.eval()
    all_preds = []
    all_labels = []

    for batch_x, batch_y in make_batches(X, y, batch_size=batch_size, shuffle=False):
        preds = model.predict(batch_x)
        all_preds.extend(preds.tolist())
        all_labels.extend(batch_y)

    return {
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision": precision_score(all_labels, all_preds, zero_division=0),
        "recall": recall_score(all_labels, all_preds, zero_division=0),
        "f1": f1_score(all_labels, all_preds, zero_division=0),
    }


def train_one_epoch(model, X_train, y_train, criterion, optimizer, batch_size=64, device="cpu"):
    model.train()
    total_loss = 0.0
    total_count = 0

    for batch_x, batch_y in make_batches(X_train, y_train, batch_size=batch_size, shuffle=True):
        y_tensor = torch.tensor(batch_y, dtype=torch.float32, device=device)

        optimizer.zero_grad()
        logits = model(batch_x)
        loss = criterion(logits, y_tensor)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(batch_y)
        total_count += len(batch_y)

    return total_loss / total_count


def build_model_for_training(train_texts, device):
    model = get_model()
    model.fit_vectorizer(train_texts)
    model = model.to(device)
    return model


def main():
    train_csv = "train.csv"
    test_csv = "test.csv"
    save_path = "model.pt"

    seed = 42
    batch_size = 64
    epochs = 20

    # These match your group's latest train_combined.py.
    lr = 1e-3
    weight_decay = 1e-4

    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    X_train_full, y_train_full = prepare_data(train_csv)
    X_test, y_test = prepare_data(test_csv)

    print("Train(full) size:", len(X_train_full))
    print("Test size:", len(X_test))

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=1 / 9,
        random_state=seed,
        stratify=y_train_full,
        shuffle=True,
    )

    print("Actual Train size:", len(X_train))
    print("Val size:", len(X_val))
    print("Test size:", len(X_test))

    model = build_model_for_training(X_train, device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    best_val_acc = -1.0
    best_linear_state = None

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model,
            X_train,
            y_train,
            criterion,
            optimizer,
            batch_size,
            device,
        )

        val_metrics = evaluate(model, X_val, y_val, batch_size)

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_precision={val_metrics['precision']:.4f} | "
            f"val_recall={val_metrics['recall']:.4f} | "
            f"val_f1={val_metrics['f1']:.4f}"
        )

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_linear_state = copy.deepcopy(model.linear.state_dict())

    model.linear.load_state_dict(best_linear_state)

    # IMPORTANT: save the fitted TF-IDF vocabularies plus the linear weights.
    torch.save(model.export_state(), save_path)
    print(f"\nBest model saved to: {save_path}")
    print(f"Best val accuracy: {best_val_acc:.4f}")

    test_metrics = evaluate(model, X_test, y_test, batch_size)

    print("\n===== Final Test Results =====")
    print(
        f"accuracy={test_metrics['accuracy']:.4f}, "
        f"precision={test_metrics['precision']:.4f}, "
        f"recall={test_metrics['recall']:.4f}, "
        f"f1={test_metrics['f1']:.4f}"
    )

    # Quick backend-style sanity check.
    checkpoint = torch.load(save_path, map_location="cpu")
    fresh_model = get_model()
    fresh_model.load_state_dict(checkpoint)
    sanity_preds = fresh_model.predict(X_test[:5])
    print("Backend-style sanity predictions:", sanity_preds.tolist())


if __name__ == "__main__":
    main()
