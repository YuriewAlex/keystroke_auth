#!/usr/bin/env python3
"""
verify_demo.py — демонстрация финальной системы верификации.

Сценарий:
  1. загрузка обученных энкодеров (или обучение «на лету» на синтетике);
  2. регистрация пользователей (формирование профилей по трём ветвям);
  3. калибровка порога τ по точке равной ошибки (EER);
  4. проверка легитимного пользователя и имитатора через голосование
     по расстояниям и через схему с обработкой несогласия ветвей.

Использование:
    python -m scripts.verify_demo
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

# переиспользуем генератор датасета из train_pipeline
from scripts.train_pipeline import build_synthetic_dataset


def session_reps(cfg, user_profile, seed):
    """Готовит представления окон одной синтетической сессии."""
    logger = KeystrokeLogger(synthetic=True)
    rng = random.Random(seed)
    events = logger.synth_session(n_keys=700, profile=user_profile, rng=rng)
    return preprocess_all(events, cfg)


def collect_distances(system, user_id, genuine_profile, impostor_profile, cfg):
    """Распределения расстояний genuine/impostor для калибровки порога."""
    g, i = [], []
    for k in range(6):
        gr = session_reps(cfg, genuine_profile, seed=5000 + k)
        ir = session_reps(cfg, impostor_profile, seed=9000 + k)
        for idx in range(min(len(gr["lstm"]), 8)):
            g.append(system.voting_distance(
                user_id, {b: gr[b][idx:idx+1] for b in ("cnn", "lstm", "mlp")}))
        for idx in range(min(len(ir["lstm"]), 8)):
            i.append(system.voting_distance(
                user_id, {b: ir[b][idx:idx+1] for b in ("cnn", "lstm", "mlp")}))
    return np.asarray(g), np.asarray(i)


def main():
    cfg = Config()
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)

    models = build_models(cfg)
    ckpt_ok = all(os.path.exists(os.path.join(cfg.checkpoint_dir, f"{b}.pt"))
                  for b in ("cnn", "lstm", "mlp"))

    if ckpt_ok:
        print("== Загрузка обученных энкодеров ==")
        for b in ("cnn", "lstm", "mlp"):
            models[b].load_state_dict(
                torch.load(os.path.join(cfg.checkpoint_dir, f"{b}.pt"),
                           map_location="cpu"))
    else:
        print("== Чекпойнты не найдены: быстрое обучение на синтетике ==")
        cfg.epochs = 15                                 # короткое демо-обучение
        dataset = build_synthetic_dataset(cfg, n_users=8, sessions=5)
        for b in ("cnn", "lstm", "mlp"):
            X, y = dataset[b]
            train_encoder(models[b], X, y, cfg, verbose=False)

    system = VerificationSystem(models, cfg)

    # --- регистрация легитимного пользователя ---
    legit_profile = make_user_profile(1, seed=cfg.seed)
    impostor_profile = make_user_profile(2, seed=cfg.seed)
    print("\n== Регистрация пользователя U1 ==")
    enroll = session_reps(cfg, legit_profile, seed=100)
    system.enroll("U1", {b: enroll[b] for b in ("cnn", "lstm", "mlp")})

    # --- калибровка порога по EER ---
    g, i = collect_distances(system, "U1", legit_profile, impostor_profile, cfg)
    tau, eer = system.calibrate(g, i)
    for b in ("cnn", "lstm", "mlp"):
        system.branch_tau[b] = tau
    print(f"  порог τ = {tau:.3f} (калибровка по EER на синтетике)")
    print("  ПРИМЕЧАНИЕ: осмысленные EER/AUC достигаются на наборе Aalto;")
    print("  синтетический режим служит только проверкой работоспособности.")

    # --- проверка легитимного и имитатора ---
    print("\n== Голосование по расстояниям ==")
    gr = session_reps(cfg, legit_profile, seed=777)
    ir = session_reps(cfg, impostor_profile, seed=778)
    wg = {b: gr[b][0:1] for b in ("cnn", "lstm", "mlp")}
    wi = {b: ir[b][0:1] for b in ("cnn", "lstm", "mlp")}
    print("  легитимный:", system.verify("U1", wg))
    print("  имитатор:  ", system.verify("U1", wi))

    print("\n== Решение с обработкой несогласия ветвей ==")
    # генератор следующих окон легитимного потока для накопления
    gstream = [{b: gr[b][k:k+1] for b in ("cnn", "lstm", "mlp")}
               for k in range(1, min(len(gr["lstm"]), 6))]
    it = iter(gstream)
    next_fn = lambda: next(it, None)
    print("  легитимный:", system.verify_with_consensus("U1", wg, next_fn))
    print("  имитатор:  ", system.verify_with_consensus("U1", wi, lambda: None))


if __name__ == "__main__":
    main()
