"""
features.py — извлечение признаков и конвейер предобработки.

Реализует цепочку из главы 3:
  события -> диграфные признаки (DT, FT, DD, UU) -> фильтрация артефактов
  -> сглаживание Савицкого–Голея -> скользящие окна -> z-нормализация
  -> (для CNN) частотно-временно́е представление / (для MLP) статистики окна.
"""

import numpy as np
from scipy.signal import savgol_filter

from .config import Config


# --------------------------------------------------------------------- #
# Диграфные признаки
# --------------------------------------------------------------------- #

def extract_digraph_features(events) -> np.ndarray:
    feats = []
    for i in range(len(events) - 1):
        cur, nxt = events[i], events[i + 1]
        dt = cur["up"] - cur["down"]              # Dwell Time
        ft = nxt["down"] - cur["up"]              # Flight Time
        dd = nxt["down"] - cur["down"]            # Down-Down Latency
        uu = nxt["up"] - cur["up"]                # Up-Up Latency
        feats.append([dt, ft, dd, uu])
    return np.asarray(feats, dtype=np.float32)


def error_rate(events) -> float:
    if not events:
        return 0.0
    n_bs = sum(1 for e in events if e["key"] == "Backspace")
    return n_bs / len(events)


# --------------------------------------------------------------------- #
# Фильтрация и сглаживание
# --------------------------------------------------------------------- #
def filter_artifacts(feats: np.ndarray, cfg: Config) -> np.ndarray:
    """Удаляет диграфы с недопустимой длительностью удержания (DT)."""
    if len(feats) == 0:
        return feats
    dt = feats[:, 0]
    mask = (dt >= cfg.min_dwell_ms) & (dt <= cfg.max_dwell_ms)
    return feats[mask]


def smooth_channels(feats: np.ndarray, cfg: Config) -> np.ndarray:
    """Сглаживание каждого канала фильтром Савицкого–Голея."""
    if len(feats) < cfg.savgol_window:
        return feats
    smoothed = np.empty_like(feats)
    for ch in range(feats.shape[1]):
        smoothed[:, ch] = savgol_filter(
            feats[:, ch], cfg.savgol_window, cfg.savgol_poly)
    return smoothed


# --------------------------------------------------------------------- #
# Окна и нормализация
# --------------------------------------------------------------------- #
def make_windows(feats: np.ndarray, cfg: Config) -> np.ndarray:
    """Нарезка последовательности диграфов на перекрывающиеся окна."""
    w, s = cfg.window, cfg.stride
    windows = [feats[i:i + w] for i in range(0, len(feats) - w + 1, s)]
    if not windows:
        return np.empty((0, w, cfg.n_channels), dtype=np.float32)
    return np.stack(windows).astype(np.float32)


def z_normalize(window: np.ndarray, cfg: Config) -> np.ndarray:
    """Поканальная z-нормализация окна (по оси времени)."""
    mu = window.mean(axis=0, keepdims=True)
    sigma = window.std(axis=0, keepdims=True)
    return (window - mu) / (sigma + cfg.eps)


# --------------------------------------------------------------------- #
# Представления для конкретных ветвей
# --------------------------------------------------------------------- #
def to_spectrum(window: np.ndarray) -> np.ndarray:
    """
    Частотно-временно́е представление окна (для CNN).
    Возвращает амплитудный спектр формы (channels=4, freq=W//2+1).
    """
    W = window.shape[0]
    hann = np.hanning(W)[:, None]
    spectrum = np.fft.rfft(window * hann, axis=0)
    return np.abs(spectrum).T.astype(np.float32)


def stat_features(window: np.ndarray, er: float) -> np.ndarray:
    """25-компонентный статистический вектор окна (для MLP): 6×4 + ER."""
    stats = []
    for ch in range(window.shape[1]):
        col = window[:, ch]
        q75, q25 = np.percentile(col, [75, 25])
        stats.extend([col.mean(), np.median(col), col.std(),
                      q75 - q25, col.min(), col.max()])
    stats.append(er)
    return np.asarray(stats, dtype=np.float32)


# --------------------------------------------------------------------- #
# Сквозной конвейер: события -> представления по всем трём ветвям
# --------------------------------------------------------------------- #
def preprocess_all(events, cfg: Config) -> dict:

    er = error_rate(events)
    feats = extract_digraph_features(events)
    feats = filter_artifacts(feats, cfg)
    feats = smooth_channels(feats, cfg)
    windows = make_windows(feats, cfg)

    cnn, lstm, mlp = [], [], []
    for w in windows:
        wn = z_normalize(w, cfg)
        lstm.append(wn)
        cnn.append(to_spectrum(wn))
        mlp.append(stat_features(wn, er))

    return {
        "cnn": np.asarray(cnn, dtype=np.float32) if cnn else np.empty((0, cfg.n_channels, cfg.branch_freq_bins()), np.float32),
        "lstm": np.asarray(lstm, dtype=np.float32) if lstm else np.empty((0, cfg.window, cfg.n_channels), np.float32),
        "mlp": np.asarray(mlp, dtype=np.float32) if mlp else np.empty((0, cfg.mlp_in_dim), np.float32),
    }
