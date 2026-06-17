"""
models.py — три нейросетевых экстрактора эмбеддингов (раздел 3.5).

Каждый энкодер реализует отображение f_θ : W → R^128 и выдаёт
L2-нормированный 128-мерный вектор, что обеспечивает совместимость ветвей
и корректность голосования по расстояниям / взвешенной конкатенации.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config


class CNNEncoder(nn.Module):
    """Свёрточная ветвь: частотно-временно́е представление -> эмбеддинг."""

    def __init__(self, cfg: Config):
        super().__init__()

        def conv_block(c_in, c_out):
            return nn.Sequential(
                nn.Conv1d(c_in, c_out, kernel_size=3, padding=1),
                nn.BatchNorm1d(c_out),
                nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            conv_block(cfg.n_channels, 64),
            conv_block(64, 128),
            conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)        # Global Average Pooling
        self.fc = nn.Linear(256, cfg.emb_dim)

    def forward(self, x):                          # x: (B, 4, F)
        x = self.features(x)
        x = self.pool(x).squeeze(-1)
        x = self.fc(x)
        return F.normalize(x, p=2, dim=1)


class LSTMEncoder(nn.Module):
    """Рекуррентная ветвь: последовательно-временно́е представление."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=cfg.n_channels,
            hidden_size=cfg.lstm_hidden,
            num_layers=cfg.lstm_layers,
            batch_first=True,
            dropout=0.2,
            bidirectional=True,
        )
        self.fc = nn.Linear(2 * cfg.lstm_hidden, cfg.emb_dim)

    def forward(self, x):                          # x: (B, N, 4)
        _, (h_n, _) = self.lstm(x)
        h_last = torch.cat([h_n[-2], h_n[-1]], dim=1)
        return F.normalize(self.fc(h_last), p=2, dim=1)


class MLPEncoder(nn.Module):
    """Полносвязная ветвь: агрегированные статистики окна."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.mlp_in_dim, 256),
            nn.ELU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 256),
            nn.ELU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, cfg.emb_dim),
        )

    def forward(self, x):                          # x: (B, 25)
        return F.normalize(self.net(x), p=2, dim=1)


def build_models(cfg: Config) -> dict:
    """Создаёт три ветви и возвращает их словарём {'cnn','lstm','mlp'}."""
    return {
        "cnn": CNNEncoder(cfg),
        "lstm": LSTMEncoder(cfg),
        "mlp": MLPEncoder(cfg),
    }




def build_branch_profiles(models, enrollment):
    profiles = {}
    for name, model in models.items():
        model.eval()
        with torch.no_grad():
            emb = model(enrollment[name])
            p = F.normalize(emb.mean(dim=0, keepdim=True), p=2, dim=1)
        profiles[name] = p
    return profiles

def voting_distance(models, profiles, windows, weights):
    d_final = 0.0
    for name, model in models.items():
        model.eval()
        with torch.no_grad():
            e = model(windows[name])
            d = 1.0 - torch.matmul(e, profiles[name].t()).item()
        d_final += weights[name] * d
    return d_final

def verify_by_voting(models, profiles, windows, weights, threshold):
    return voting_distance(models, profiles, windows, weights) <= threshold




def branch_votes(models, profiles, window_stream, thresholds):
    votes = {}
    for name, model in models.items():
        model.eval()
        with torch.no_grad():
            e = model(window_stream[name])
            d = 1.0 - torch.matmul(e, profiles[name].t()).item()
        votes[name] = (d <= thresholds[name])
    return votes

def decide_with_consensus(models, profiles, stream, thresholds,
                          next_windows_fn, max_extra=3):

    votes = branch_votes(models, profiles, stream, thresholds)
    n_yes = sum(votes.values())

    if n_yes == 3:
        return {"decision": "genuine", "confident": True}
    if n_yes == 0:
        return {"decision": "impostor", "confident": True,
                "warning": "возможная подмена оператора"}

    agg_yes, total = n_yes, 3
    for _ in range(max_extra):
        extra = next_windows_fn()
        if extra is None:
            break
        v = branch_votes(models, profiles, extra, thresholds)
        agg_yes += sum(v.values())
        total += 3

    legitimate = agg_yes > (total - agg_yes)
    return {"decision": "genuine" if legitimate else "impostor",
            "confident": False, "windows_used": total // 3}