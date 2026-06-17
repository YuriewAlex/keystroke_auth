#!/usr/bin/env python3
"""
evaluate_system.py — оценка качества обученной системы верификации.

Сценарий:
  1. загрузка обученных энкодеров (или быстрое обучение на синтетике);
  2. регистрация пользователя и сбор расстояний genuine/impostor;
  3. расчёт метрик (EER, AUC, FAR, FRR) для каждой ветви и для ансамбля
     (таблица 4.2 / 4.3) и сохранение ROC-кривой ансамбля в файл.

Использование:
    python -m scripts.evaluate_system

Примечание: на синтетических данных метрики служат лишь проверкой
работоспособности; осмысленные значения достигаются на наборе Aalto.
"""

import os
import random
import numpy as np
import torch

from keystroke_auth.config import Config
from keystroke_auth.logger import KeystrokeLogger, make_user_profile
from keystroke_auth.features import preprocess_all
from keystroke_auth.models import build_models
from keystroke_auth.train import train_encoder
from keystroke_auth.verification import VerificationSystem
from keystroke_auth.evaluate import (
    evaluate, format_report, save_roc_plot,
    collect_distances, collect_branch_distances,
)
from scripts.train_pipeline import build_synthetic_dataset


def session_windows(cfg, profile, seed, limit=20):
    """Готовит список окон одной сессии в формате для verification."""
    logger = KeystrokeLogger(synthetic=True)
    events = logger.synth_session(n_keys=700, profile=profile,
                                  rng=random.Random(seed))
    reps = preprocess_all(events, cfg)
    n = min(len(reps["lstm"]), limit)
    return [{b: reps[b][k:k + 1] for b in ("cnn", "lstm", "mlp")}
            for k in range(n)]


def main():
    cfg = Config()
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)

    models = build_models(cfg)
    ckpt_ok = all(os.path.exists(os.path.join(cfg.checkpoint_dir, f"{b}.pt"))
                  for b in ("cnn", "lstm", "mlp"))
    if ckpt_ok:
        print("== Загрузка обученных энкодеров ==")
        for b in ("cnn", "lstm", "mlp"):
            models[b].load_state_dict(torch.load(
                os.path.join(cfg.checkpoint_dir, f"{b}.pt"), map_location="cpu"))
    else:
        print("== Чекпойнты не найдены: быстрое обучение на синтетике ==")
        cfg.epochs = 12
        dataset = build_synthetic_dataset(cfg, n_users=8, sessions=5)
        for b in ("cnn", "lstm", "mlp"):
            X, y = dataset[b]
            train_encoder(models[b], X, y, cfg, verbose=False)

    system = VerificationSystem(models, cfg)

    legit = make_user_profile(1, seed=cfg.seed)
    impostor = make_user_profile(2, seed=cfg.seed)
    system.enroll("U1", {k: v for k, v in
                         _enroll_reps(cfg, legit).items()})

    # окна для оценки
    gen_w, imp_w = [], []
    for s in range(5):
        gen_w += session_windows(cfg, legit, seed=4000 + s)
        imp_w += session_windows(cfg, impostor, seed=8000 + s)

    # --- метрики по ветвям (таблица 4.2) ---
    print("\n== Метрики по отдельным ветвям ==")
    branch_d = collect_branch_distances(system, "U1", gen_w, imp_w)
    for b in ("cnn", "lstm", "mlp"):
        g, i = branch_d[b]
        m = evaluate(g, i)
        print(format_report(m, f"Ветвь {b.upper()}"))

    # --- метрики ансамбля (таблица 4.3) ---
    print("\n== Метрики ансамбля (голосование по расстояниям) ==")
    dd = collect_distances(system, "U1", gen_w, imp_w)
    m_ens = evaluate(dd["genuine"], dd["impostor"])
    print(format_report(m_ens, "Ансамбль"))

    # калибровка порога по EER и сохранение ROC
    system.calibrate(dd["genuine"], dd["impostor"],
                     branch_distances=branch_d)
    out = save_roc_plot(dd["genuine"], dd["impostor"],
                        "roc_ensemble.png", label="Ансамбль")
    if out:
        print(f"\nROC-кривая сохранена -> {out}")

    # сохранение профилей
    system.save_profiles("profiles.json")
    print("Профили сохранены -> profiles.json")


def _enroll_reps(cfg, profile):
    logger = KeystrokeLogger(synthetic=True)
    events = logger.synth_session(n_keys=700, profile=profile,
                                  rng=random.Random(100))
    reps = preprocess_all(events, cfg)
    return {b: reps[b] for b in ("cnn", "lstm", "mlp")}


if __name__ == "__main__":
    main()
