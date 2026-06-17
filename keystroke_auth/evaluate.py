"""
evaluate.py — оценка качества верификации (глава 4).

Содержит расчёт биометрических метрик (FAR, FRR, EER, AUC), построение
ROC-кривой, а также утилиту сбора распределений расстояний genuine/impostor
из обученной системы верификации.

Метрики вычисляются на основе двух массивов косинусных расстояний:
расстояния легитимных пар (genuine) и расстояния пар «легитимный—имитатор»
(impostor). Решение принимается по правилу d ≤ τ, поэтому меньшее расстояние
соответствует большей уверенности в подлинности.
"""

from typing import Dict, Tuple, Optional, List
import numpy as np


# --------------------------------------------------------------------- #
# Кривые ошибок и метрики
# --------------------------------------------------------------------- #
def far_frr_curves(genuine_d: np.ndarray, impostor_d: np.ndarray,
                   steps: int = 500) -> Dict[str, np.ndarray]:
    """
    Возвращает массивы порогов и соответствующих FAR/FRR.
      FAR(t) = доля имитаторов, принятых при d <= t;
      FRR(t) = доля легитимных, отвергнутых при d > t.
    """
    genuine_d = np.asarray(genuine_d, dtype=float)
    impostor_d = np.asarray(impostor_d, dtype=float)
    lo = float(min(genuine_d.min(), impostor_d.min()))
    hi = float(max(genuine_d.max(), impostor_d.max()))
    thresholds = np.linspace(lo, hi, steps)

    far = np.array([np.mean(impostor_d <= t) for t in thresholds])
    frr = np.array([np.mean(genuine_d > t) for t in thresholds])
    return {"threshold": thresholds, "far": far, "frr": frr}


def compute_eer(genuine_d: np.ndarray, impostor_d: np.ndarray,
                steps: int = 500) -> Tuple[float, float]:
    """Возвращает (EER, порог τ в точке равной ошибки)."""
    c = far_frr_curves(genuine_d, impostor_d, steps)
    idx = int(np.argmin(np.abs(c["far"] - c["frr"])))
    eer = float((c["far"][idx] + c["frr"][idx]) / 2.0)
    return eer, float(c["threshold"][idx])


def roc_curve(genuine_d: np.ndarray, impostor_d: np.ndarray,
              steps: int = 500) -> Dict[str, np.ndarray]:
    """
    ROC в координатах (FAR, TPR), где TPR = 1 - FRR.
    Точки упорядочены по возрастанию FAR.
    """
    c = far_frr_curves(genuine_d, impostor_d, steps)
    far = c["far"]
    tpr = 1.0 - c["frr"]
    order = np.argsort(far)
    return {"far": far[order], "tpr": tpr[order]}


def compute_auc(genuine_d: np.ndarray, impostor_d: np.ndarray,
                steps: int = 500) -> float:
    """Площадь под ROC-кривой методом трапеций."""
    roc = roc_curve(genuine_d, impostor_d, steps)
    # np.trapz переименован в np.trapezoid в NumPy 2.0 — поддержим обе версии
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(roc["tpr"], roc["far"]))


def far_frr_at_threshold(genuine_d: np.ndarray, impostor_d: np.ndarray,
                         tau: float) -> Tuple[float, float]:
    """FAR и FRR при конкретном пороге τ."""
    far = float(np.mean(np.asarray(impostor_d) <= tau))
    frr = float(np.mean(np.asarray(genuine_d) > tau))
    return far, frr


def evaluate(genuine_d: np.ndarray, impostor_d: np.ndarray,
             tau: Optional[float] = None, steps: int = 500) -> Dict[str, float]:
    """
    Полный набор метрик. Если порог τ не задан, используется порог EER.
    Возвращает словарь: eer, auc, threshold, far, frr.
    """
    eer, tau_eer = compute_eer(genuine_d, impostor_d, steps)
    auc = compute_auc(genuine_d, impostor_d, steps)
    use_tau = tau_eer if tau is None else float(tau)
    far, frr = far_frr_at_threshold(genuine_d, impostor_d, use_tau)
    return {"eer": eer, "auc": auc, "threshold": use_tau, "far": far, "frr": frr}


# --------------------------------------------------------------------- #
# Сбор распределений расстояний из системы верификации
# --------------------------------------------------------------------- #
def collect_distances(system, user_id: str,
                      genuine_windows: List[Dict[str, np.ndarray]],
                      impostor_windows: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """
    Считает итоговые расстояния голосования для набора окон легитимного
    пользователя и имитаторов относительно профиля user_id.

    genuine_windows / impostor_windows: списки окон вида
        {"cnn": (1,4,F), "lstm": (1,W,4), "mlp": (1,25)}.
    Возвращает {"genuine": массив, "impostor": массив}.
    """
    g = np.array([system.voting_distance(user_id, w) for w in genuine_windows])
    i = np.array([system.voting_distance(user_id, w) for w in impostor_windows])
    return {"genuine": g, "impostor": i}


def collect_branch_distances(system, user_id: str,
                             genuine_windows: List[Dict[str, np.ndarray]],
                             impostor_windows: List[Dict[str, np.ndarray]]
                             ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Расстояния по каждой ветви отдельно (для калибровки порогов ветвей и
    сравнения одиночных моделей с ансамблем, как в таблице 4.2).
    Возвращает {branch: (genuine_arr, impostor_arr)}.
    """
    out = {}
    for b in ("cnn", "lstm", "mlp"):
        g = np.array([system._branch_distance(b, user_id, w) for w in genuine_windows])
        i = np.array([system._branch_distance(b, user_id, w) for w in impostor_windows])
        out[b] = (g, i)
    return out


# --------------------------------------------------------------------- #
# Текстовый отчёт и ROC-график
# --------------------------------------------------------------------- #
def format_report(metrics: Dict[str, float], title: str = "Результаты") -> str:
    """Форматирует метрики в читаемую таблицу."""
    return (
        f"{title}:\n"
        f"  AUC        = {metrics['auc']:.3f}\n"
        f"  EER        = {metrics['eer']*100:.2f} %\n"
        f"  порог tau  = {metrics['threshold']:.4f}\n"
        f"  FAR        = {metrics['far']*100:.2f} %\n"
        f"  FRR        = {metrics['frr']*100:.2f} %"
    )


def save_roc_plot(genuine_d: np.ndarray, impostor_d: np.ndarray,
                  path: str, label: str = "модель"):
    """
    Сохраняет ROC-кривую в файл (PNG). Требует matplotlib; при его
    отсутствии функция тихо пропускается и возвращает None.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    roc = roc_curve(genuine_d, impostor_d)
    auc = compute_auc(genuine_d, impostor_d)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(roc["far"], roc["tpr"], linewidth=2,
            label=f"{label} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    ax.set_xlabel("False Acceptance Rate (FAR)")
    ax.set_ylabel("True Positive Rate (1 - FRR)")
    ax.set_title("ROC-кривая")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path
