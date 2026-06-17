#!/usr/bin/env python3
"""
smoke_test.py — проверка корректности конвейера (формы, потоки, логика).

Тест не оценивает точность распознавания (для этого нужен реальный набор
Aalto), а проверяет, что все компоненты согласованы и работают без ошибок:
логгер -> признаки -> модели -> обучение -> система верификации, включая
голосование по расстояниям и обработку несогласия ветвей.

Запуск:  python -m scripts.smoke_test
"""

import numpy as np
import torch

from keystroke_auth.config import Config
from keystroke_auth.logger import KeystrokeLogger, make_user_profile
from keystroke_auth.features import preprocess_all, extract_digraph_features, error_rate
from keystroke_auth.models import build_models
from keystroke_auth.train import train_encoder, batch_all_triplet_loss
from keystroke_auth.verification import VerificationSystem, _eer_threshold


def check(name, cond):
    status = "OK " if cond else "FAIL"
    print(f"  [{status}] {name}")
    assert cond, name


def main():
    cfg = Config()
    print("== 1. Логгер (синтетический режим) ==")
    logger = KeystrokeLogger(synthetic=True)
    events = logger.synth_session(n_keys=400, profile=make_user_profile(1))
    check("сессия непустая", len(events) == 400)
    check("событие содержит ключи key/down/up", set(events[0]) == {"key", "down", "up"})
    check("монотонность времени", all(events[i]["down"] <= events[i+1]["down"]
                                      for i in range(len(events)-1)))

    print("== 2. Признаки и предобработка ==")
    feats = extract_digraph_features(events)
    check("диграфы имеют 4 признака", feats.shape[1] == 4)
    check("error_rate в [0,1]", 0.0 <= error_rate(events) <= 1.0)
    reps = preprocess_all(events, cfg)
    check("CNN-представление (n,4,F)",
          reps["cnn"].ndim == 3 and reps["cnn"].shape[1] == cfg.n_channels
          and reps["cnn"].shape[2] == cfg.branch_freq_bins())
    check("LSTM-представление (n,W,4)",
          reps["lstm"].shape[1:] == (cfg.window, cfg.n_channels))
    check("MLP-представление (n,25)", reps["mlp"].shape[1] == cfg.mlp_in_dim)
    n = len(reps["lstm"])
    check("окна выровнены между ветвями",
          len(reps["cnn"]) == n and len(reps["mlp"]) == n)

    print("== 3. Модели: формы и L2-норма ==")
    models = build_models(cfg)
    for b in ("cnn", "lstm", "mlp"):
        models[b].eval()
        with torch.no_grad():
            e = models[b](torch.as_tensor(reps[b][:4]))
        check(f"{b}: эмбеддинг (B,128)", e.shape == (4, cfg.emb_dim))
        norms = e.norm(dim=1)
        check(f"{b}: L2-норма ≈ 1", torch.allclose(norms, torch.ones_like(norms), atol=1e-4))

    print("== 4. Функция потерь Triplet ==")
    emb = torch.nn.functional.normalize(torch.randn(12, cfg.emb_dim), dim=1)
    lab = torch.tensor([0,0,0,1,1,1,2,2,2,3,3,3])
    loss = batch_all_triplet_loss(emb, lab, cfg.margin)
    check("потеря неотрицательна и конечна", torch.isfinite(loss) and loss.item() >= 0)

    print("== 5. Обучение (короткое, без падений) ==")
    cfg.epochs = 3
    X = np.concatenate([reps["lstm"]] * 4)
    y = np.array(([0]*n + [1]*n + [2]*n + [3]*n))[:len(X)]
    train_encoder(models["lstm"], X, y, cfg, verbose=False)
    check("обучение завершилось", True)

    print("== 6. Система верификации: голосование и консенсус ==")
    system = VerificationSystem(models, cfg)
    enroll = {b: reps[b][:n] for b in ("cnn", "lstm", "mlp")}
    system.enroll("U1", enroll)
    check("профили по 3 ветвям сформированы",
          set(system.profiles["U1"]) == {"cnn", "lstm", "mlp"})
    check("профиль L2-нормирован",
          abs(float(system.profiles["U1"]["cnn"].norm()) - 1.0) < 1e-4)

    # калибровка порога на искусственно разделимых распределениях
    g = np.random.normal(0.3, 0.1, 200).clip(0, 2)
    im = np.random.normal(1.2, 0.2, 200).clip(0, 2)
    tau, eer = system.calibrate(g, im)
    for b in ("cnn", "lstm", "mlp"):
        system.branch_tau[b] = system.tau
    check("порог между распределениями", 0.3 < tau < 1.2)
    check("EER корректен (0..0.5)", 0.0 <= eer <= 0.5)

    w = {b: reps[b][0:1] for b in ("cnn", "lstm", "mlp")}
    res = system.verify("U1", w)
    check("verify возвращает решение", res["decision"] in ("genuine", "impostor"))

    cons = system.verify_with_consensus("U1", w, next_window_fn=lambda: None)
    check("консенсус возвращает решение", cons["decision"] in ("genuine", "impostor"))
    check("консенсус сообщает число окон", "windows_used" in cons)

    # проверка единогласной логики напрямую
    def forced_votes(votes):
        system._branch_votes = lambda uid, win: votes
        return system.verify_with_consensus("U1", w, lambda: None)
    r_all_yes = forced_votes({"cnn": True, "lstm": True, "mlp": True})
    check("единогласно 'за' -> уверенное genuine",
          r_all_yes["decision"] == "genuine" and r_all_yes["confident"])
    r_all_no = forced_votes({"cnn": False, "lstm": False, "mlp": False})
    check("единогласно 'против' -> уверенный impostor + предупреждение",
          r_all_no["decision"] == "impostor" and "warning" in r_all_no)

    print("== 7. Оценка качества (evaluate) ==")
    from keystroke_auth.evaluate import (
        compute_eer, compute_auc, evaluate as eval_metrics,
        far_frr_curves, format_report)
    rng = np.random.RandomState(0)
    gd = rng.normal(0.3, 0.1, 300).clip(0, 2)     # легитимные — близко
    idd = rng.normal(1.2, 0.2, 300).clip(0, 2)    # имитаторы — далеко
    eer, t_eer = compute_eer(gd, idd)
    auc = compute_auc(gd, idd)
    metrics = eval_metrics(gd, idd)
    check("EER мал на разделимых данных", eer < 0.1)
    check("AUC высок на разделимых данных", auc > 0.9)
    check("evaluate возвращает все метрики",
          set(metrics) == {"eer", "auc", "threshold", "far", "frr"})
    far_c = far_frr_curves(gd, idd)
    check("FAR монотонно не убывает по порогу",
          np.all(np.diff(far_c["far"]) >= -1e-9))
    same = rng.normal(0.7, 0.15, 300)
    check("неразделимые данные -> AUC≈0.5", abs(compute_auc(same, same.copy()) - 0.5) < 0.15)
    print("  " + format_report(metrics, "Демо-метрики").replace("\n", "\n  "))

    print("== 8. Сохранение и загрузка профилей ==")
    import tempfile, os as _os
    tmp = _os.path.join(tempfile.mkdtemp(), "profiles.json")
    # восстановим штатный метод голосов (был подменён в проверке консенсуса)
    system2 = VerificationSystem(models, cfg)
    system2.enroll("U1", enroll)
    system2.enroll("U2", {b: reps[b][:n] for b in ("cnn", "lstm", "mlp")})
    system2.tau = 0.55
    system2.branch_tau = {"cnn": 0.5, "lstm": 0.6, "mlp": 0.52}
    system2.save_profiles(tmp)
    check("файл профилей создан", _os.path.exists(tmp))

    fresh = VerificationSystem(build_models(cfg), cfg)
    n_loaded = fresh.load_profiles(tmp)
    check("загружены оба профиля", n_loaded == 2 and set(fresh.profiles) == {"U1", "U2"})
    check("порог τ восстановлен", abs(fresh.tau - 0.55) < 1e-9)
    check("пороги ветвей восстановлены", fresh.branch_tau["lstm"] == 0.6)
    check("профиль остаётся L2-нормированным",
          abs(float(fresh.profiles["U1"]["cnn"].norm()) - 1.0) < 1e-4)
    check("отзыв пользователя работает",
          fresh.remove_user("U2") and "U2" not in fresh.profiles)

    print("\nВсе проверки пройдены. Конвейер согласован и работоспособен.")


if __name__ == "__main__":
    main()
