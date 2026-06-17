"""
verification.py — финальная система верификации (разделы 2.4, 3.7).

Реализует рабочий режим, в котором предполагается эксплуатация системы:
  * формирование индивидуальных биометрических профилей по каждой ветви;
  * подбор порога τ по точке равной ошибки (EER) на валидации;
  * голосование по расстояниям: d_final = α·d_cnn + β·d_lstm + γ·d_mlp;
  * обработка несогласия ветвей с накоплением дополнительных окон.
"""

from typing import Dict, List, Optional, Callable
import os
import json
import numpy as np
import torch
import torch.nn.functional as F

from .config import Config


class VerificationSystem:
    """Рабочая система непрерывной верификации по клавиатурному почерку."""

    def __init__(self, models: Dict[str, torch.nn.Module], cfg: Config):
        self.models = models
        self.cfg = cfg
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        for m in self.models.values():
            m.to(self.device).eval()

        # эталонные профили и пороги заполняются при регистрации/калибровке
        self.profiles: Dict[str, Dict[str, torch.Tensor]] = {}   # user -> {branch: p}
        self.tau: float = 1.0                                    # общий порог голосования
        self.branch_tau: Dict[str, float] = {}                   # пороги ветвей

    # ------------------------------------------------------------------ #
    # Эмбеддинги
    # ------------------------------------------------------------------ #
    def _embed(self, branch: str, x: np.ndarray) -> torch.Tensor:
        t = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            return self.models[branch](t)               # (n, 128)

    # ------------------------------------------------------------------ #
    # Регистрация пользователя — формирование профилей по трём ветвям
    # ------------------------------------------------------------------ #
    def enroll(self, user_id: str, enrollment: Dict[str, np.ndarray]):
        """
        enrollment: {"cnn": (K,4,F), "lstm": (K,W,4), "mlp": (K,25)} —
        окна регистрационной сессии в представлении каждой ветви.
        Профиль ветви = усреднённый L2-нормированный эмбеддинг.
        """
        prof = {}
        for branch in ("cnn", "lstm", "mlp"):
            emb = self._embed(branch, enrollment[branch])
            p = F.normalize(emb.mean(dim=0, keepdim=True), p=2, dim=1)
            prof[branch] = p                            # (1, 128)
        self.profiles[user_id] = prof

    # ------------------------------------------------------------------ #
    # Расстояния
    # ------------------------------------------------------------------ #
    def _branch_distance(self, branch: str, user_id: str,
                         window: Dict[str, np.ndarray]) -> float:
        """Косинусное расстояние от эмбеддинга окна до профиля ветви."""
        e = self._embed(branch, window[branch])          # (1, 128)
        p = self.profiles[user_id][branch]               # (1, 128)
        return float(1.0 - torch.matmul(e, p.t()).item())

    def voting_distance(self, user_id: str, window: Dict[str, np.ndarray]) -> float:
        """Взвешенное среднее косинусных расстояний по трём ветвям (формула 3.11)."""
        w = self.cfg.normalized_vote_weights()
        return sum(w[b] * self._branch_distance(b, user_id, window)
                   for b in ("cnn", "lstm", "mlp"))

    # ------------------------------------------------------------------ #
    # Базовое решение по голосованию
    # ------------------------------------------------------------------ #
    def verify(self, user_id: str, window: Dict[str, np.ndarray]) -> dict:
        """Решение по схеме голосования: d_final ≤ τ -> легитимный."""
        d = self.voting_distance(user_id, window)
        return {"decision": "genuine" if d <= self.tau else "impostor",
                "d_final": d, "threshold": self.tau}

    # ------------------------------------------------------------------ #
    # Решение с обработкой несогласия ветвей (раздел 2.4)
    # ------------------------------------------------------------------ #
    def _branch_votes(self, user_id: str, window: Dict[str, np.ndarray]) -> Dict[str, bool]:
        """Голос каждой ветви относительно её индивидуального порога."""
        votes = {}
        for b in ("cnn", "lstm", "mlp"):
            d = self._branch_distance(b, user_id, window)
            tau_b = self.branch_tau.get(b, self.tau)
            votes[b] = (d <= tau_b)
        return votes

    def verify_with_consensus(self, user_id: str, window: Dict[str, np.ndarray],
                              next_window_fn: Optional[Callable[[], Optional[Dict]]] = None) -> dict:
        """
        Логика согласованного решения:
          * все три ветви "за"     -> уверенное принятие;
          * все три ветви "против" -> уверенный отказ (предупреждение о подмене);
          * иначе                  -> накопление до max_extra доп. окон и
                                      решение большинством голосов по совокупности.
        next_window_fn() возвращает следующее окно потока (или None).
        """
        votes = self._branch_votes(user_id, window)
        n_yes = sum(votes.values())

        if n_yes == 3:
            return {"decision": "genuine", "confident": True,
                    "votes": votes, "windows_used": 1}
        if n_yes == 0:
            return {"decision": "impostor", "confident": True,
                    "votes": votes, "windows_used": 1,
                    "warning": "возможная подмена оператора"}

        # --- ситуация неопределённости ---
        agg_yes, total = n_yes, 3
        used = 1
        if next_window_fn is not None:
            for _ in range(self.cfg.max_extra_windows):
                extra = next_window_fn()
                if extra is None:
                    break
                v = self._branch_votes(user_id, extra)
                agg_yes += sum(v.values())
                total += 3
                used += 1

        legitimate = agg_yes > (total - agg_yes)         # правило большинства
        return {"decision": "genuine" if legitimate else "impostor",
                "confident": False, "votes": votes, "windows_used": used}

    # ------------------------------------------------------------------ #
    # Калибровка порогов по EER
    # ------------------------------------------------------------------ #
    def calibrate(self, genuine_d: np.ndarray, impostor_d: np.ndarray,
                  branch_distances: Optional[Dict[str, tuple]] = None):
        """
        Подбор общего порога τ по точке равной ошибки на распределениях
        расстояний легитимных (genuine_d) и имитаторов (impostor_d).
        branch_distances: {branch: (genuine_arr, impostor_arr)} для порогов ветвей.
        """
        self.tau, eer = _eer_threshold(genuine_d, impostor_d)
        if branch_distances:
            for b, (g, i) in branch_distances.items():
                self.branch_tau[b], _ = _eer_threshold(g, i)
        return self.tau, eer

    # ------------------------------------------------------------------ #
    # Сохранение и загрузка профилей (персистентность регистрации)
    # ------------------------------------------------------------------ #
    def save_profiles(self, path: str):
        """
        Сохраняет эталонные профили пользователей и пороги в JSON.
        Профили хранятся как списки float (128-мерные векторы по каждой ветви),
        что делает файл переносимым и не зависящим от формата тензоров.
        """
        data = {
            "version": 1,
            "emb_dim": self.cfg.emb_dim,
            "tau": float(self.tau),
            "branch_tau": {b: float(v) for b, v in self.branch_tau.items()},
            "vote_weights": self.cfg.normalized_vote_weights(),
            "profiles": {
                uid: {b: prof[b].squeeze(0).cpu().tolist()
                      for b in ("cnn", "lstm", "mlp")}
                for uid, prof in self.profiles.items()
            },
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return path

    def load_profiles(self, path: str):
        """
        Загружает профили и пороги из JSON, восстанавливая L2-нормированные
        тензоры на текущем устройстве. Возвращает число загруженных профилей.
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if data.get("emb_dim") != self.cfg.emb_dim:
            raise ValueError(
                f"размерность эмбеддинга в файле ({data.get('emb_dim')}) "
                f"не совпадает с конфигурацией ({self.cfg.emb_dim})")

        self.tau = float(data.get("tau", self.tau))
        self.branch_tau = {b: float(v) for b, v in data.get("branch_tau", {}).items()}

        self.profiles = {}
        for uid, prof in data.get("profiles", {}).items():
            restored = {}
            for b in ("cnn", "lstm", "mlp"):
                vec = torch.tensor(prof[b], dtype=torch.float32,
                                   device=self.device).unsqueeze(0)
                restored[b] = F.normalize(vec, p=2, dim=1)   # страховка нормировки
            self.profiles[uid] = restored
        return len(self.profiles)

    def remove_user(self, user_id: str) -> bool:
        """Удаляет профиль пользователя (отзыв регистрации)."""
        return self.profiles.pop(user_id, None) is not None


# --------------------------------------------------------------------- #
# Вспомогательная функция: порог и EER
# --------------------------------------------------------------------- #
def _eer_threshold(genuine_d: np.ndarray, impostor_d: np.ndarray, steps: int = 500):
    """Возвращает (порог, EER) по точке равенства FAR и FRR."""
    lo = float(min(genuine_d.min(), impostor_d.min()))
    hi = float(max(genuine_d.max(), impostor_d.max()))
    best_t, best_gap, best_eer = lo, 1e9, 1.0
    for t in np.linspace(lo, hi, steps):
        frr = float(np.mean(genuine_d > t))      # легитимные отвергнуты
        far = float(np.mean(impostor_d <= t))    # имитаторы приняты
        gap = abs(far - frr)
        if gap < best_gap:
            best_gap, best_t, best_eer = gap, float(t), (far + frr) / 2
    return best_t, best_eer
