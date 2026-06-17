#!/usr/bin/env python3
"""
train_pipeline.py — сквозное обучение трёх ветвей ансамбля.

Использование:
    python -m scripts.train_pipeline                # синтетические данные
    python -m scripts.train_pipeline --aalto PATH   # реальный набор Aalto

Для набора Aalto ожидается, что функция load_aalto() будет адаптирована
под конкретный формат файлов (код клавиши, время нажатия и отпускания).
"""

import os
import argparse
import random
import numpy as np
import torch

from keystroke_auth.config import Config
from keystroke_auth.logger import KeystrokeLogger, make_user_profile
from keystroke_auth.features import preprocess_all
from keystroke_auth.models import build_models
from keystroke_auth.train import train_encoder


# --------------------------------------------------------------------- #
def build_synthetic_dataset(cfg: Config, n_users=10, sessions=4):
    """
    Формирует помеченный датасет окон по трём ветвям из синтетических
    сессий с индивидуальными профилями пользователей.
    Возвращает: dict {branch: (X, y)}.
    """
    logger = KeystrokeLogger(synthetic=True)
    X = {"cnn": [], "lstm": [], "mlp": []}
    y = []

    for user in range(n_users):
        profile = make_user_profile(user, seed=cfg.seed)
        for s in range(sessions):
            rng = random.Random(cfg.seed * 1000 + user * 10 + s)
            events = logger.synth_session(n_keys=700, profile=profile, rng=rng)
            reps = preprocess_all(events, cfg)
            n = len(reps["lstm"])
            if n == 0:
                continue
            for b in ("cnn", "lstm", "mlp"):
                X[b].append(reps[b])
            y.extend([user] * n)

    y = np.asarray(y, dtype=np.int64)
    for b in ("cnn", "lstm", "mlp"):
        X[b] = np.concatenate(X[b], axis=0)
    return {b: (X[b], y) for b in ("cnn", "lstm", "mlp")}


def load_aalto(path: str, cfg: Config):
    """
    Заглушка-адаптер для набора Aalto. Должна вернуть dict
    {branch: (X, y)} в том же формате, что build_synthetic_dataset.
    Реализуется под конкретную структуру файлов набора.
    """
    raise NotImplementedError(
        "Адаптируйте load_aalto() под формат набора Aalto: считайте события "
        "{'key','down','up'} по сессиям и пропустите через preprocess_all().")


# --------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aalto", type=str, default=None,
                        help="путь к набору Aalto (иначе синтетика)")
    parser.add_argument("--users", type=int, default=10)
    args = parser.parse_args()

    cfg = Config()
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)

    print("== Подготовка датасета ==")
    if args.aalto:
        dataset = load_aalto(args.aalto, cfg)
    else:
        dataset = build_synthetic_dataset(cfg, n_users=args.users)
    for b, (X, y) in dataset.items():
        print(f"  {b}: X={X.shape}, классов={len(np.unique(y))}")

    models = build_models(cfg)
    for branch in ("cnn", "lstm", "mlp"):
        print(f"\n== Обучение ветви: {branch.upper()} ==")
        X, y = dataset[branch]
        train_encoder(models[branch], X, y, cfg, verbose=True)
        path = os.path.join(cfg.checkpoint_dir, f"{branch}.pt")
        torch.save(models[branch].state_dict(), path)
        print(f"  сохранено -> {path}")

    print("\nОбучение завершено. Чекпойнты в", cfg.checkpoint_dir)


if __name__ == "__main__":
    main()
