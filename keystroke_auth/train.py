"""
train.py — метрическое обучение энкодеров (раздел 3.6).

Содержит функцию потерь Triplet Loss с онлайн-майнингом, цикл обучения
с ранней остановкой и вспомогательные утилиты для формирования батчей
из помеченных окон.
"""

import copy
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from .config import Config


# --------------------------------------------------------------------- #
# Triplet Loss с онлайн-майнингом
# --------------------------------------------------------------------- #
def cosine_dist(a, b):
    """Косинусное расстояние между L2-нормированными векторами."""
    return 1.0 - torch.matmul(a, b.t())


def batch_triplet_loss(embeddings, labels, margin=1.0):
    """
    Онлайн-майнинг: для каждого якоря берётся самый дальний positive
    и ближайший negative (hardest mining внутри батча).
    """
    dist = cosine_dist(embeddings, embeddings)         # (B, B)
    labels = labels.unsqueeze(0)
    same = labels == labels.t()
    diff = ~same

    pos = dist.clone()
    pos[diff] = -1.0
    hardest_pos = pos.max(dim=1).values

    neg = dist.clone()
    neg[same] = float("inf")
    hardest_neg = neg.min(dim=1).values

    losses = F.relu(hardest_pos - hardest_neg + margin)
    # отбрасываем якоря без валидных positive/negative
    valid = torch.isfinite(hardest_neg) & (hardest_pos >= 0)
    if valid.sum() == 0:
        return torch.tensor(0.0, requires_grad=True, device=embeddings.device)
    return losses[valid].mean()


def batch_all_triplet_loss(embeddings, labels, margin=1.0):
    """
    Усреднение по всем валидным (semi-hard и hard) тройкам батча.
    Менее склонна к схлопыванию эмбеддингов, чем hardest-only вариант,
    поэтому применяется для устойчивого обучения на малых выборках.
    """
    dist = cosine_dist(embeddings, embeddings)         # (B, B)
    ap = dist.unsqueeze(2)                             # anchor-positive (B,B,1)
    an = dist.unsqueeze(1)                             # anchor-negative (B,1,B)
    triplet = ap - an + margin                         # (B,B,B)

    lab = labels.unsqueeze(0)
    same = (lab == lab.t())
    i_eq_j = same.unsqueeze(2)
    i_eq_k = same.unsqueeze(1)
    valid = i_eq_j & (~i_eq_k)                          # pos одного класса, neg другого
    # исключаем тривиальные тройки a==p
    eye = torch.eye(len(labels), dtype=torch.bool, device=embeddings.device)
    valid = valid & (~eye.unsqueeze(2))

    losses = F.relu(triplet) * valid.float()
    n_pos = (losses > 1e-12).sum()
    if n_pos == 0:
        return torch.tensor(0.0, requires_grad=True, device=embeddings.device)
    return losses.sum() / n_pos


# --------------------------------------------------------------------- #
# Датасет одной ветви
# --------------------------------------------------------------------- #
class WindowDataset(Dataset):
    """Помеченные окна одной ветви: X (n, ...), y (n,)."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def split_train_val(X, y, cfg: Config):
    """Разбиение 70/30 со стратификацией по пользователям."""
    rng = np.random.RandomState(cfg.seed)
    idx_tr, idx_val = [], []
    for u in np.unique(y):
        idx = np.where(y == u)[0]
        rng.shuffle(idx)
        n_val = max(1, int(len(idx) * cfg.val_fraction))
        idx_val.extend(idx[:n_val])
        idx_tr.extend(idx[n_val:])
    return (X[idx_tr], y[idx_tr]), (X[idx_val], y[idx_val])


# --------------------------------------------------------------------- #
# Цикл обучения одного энкодера
# --------------------------------------------------------------------- #
def train_encoder(model, X, y, cfg: Config, verbose=True):
    """
    Обучает один энкодер на помеченных окнах X, y методом Triplet Loss.
    Возвращает обученную модель (лучшее состояние по валидации).
    """
    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    (Xtr, ytr), (Xval, yval) = split_train_val(X, y, cfg)
    train_loader = DataLoader(WindowDataset(Xtr, ytr),
                              batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(WindowDataset(Xval, yval),
                            batch_size=cfg.batch_size, shuffle=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = batch_all_triplet_loss if cfg.loss == "all" else batch_triplet_loss
    best_val, best_state, no_improve = float("inf"), None, 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb, cfg.margin)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_loss += loss_fn(model(xb), yb, cfg.margin).item()
        val_loss /= max(len(val_loader), 1)

        if verbose:
            print(f"  epoch {epoch:02d}  "
                  f"train={tr_loss/max(len(train_loader),1):.4f}  "
                  f"val={val_loss:.4f}")

        if val_loss < best_val - 1e-4:
            best_val, best_state, no_improve = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                if verbose:
                    print("  early stopping")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model
