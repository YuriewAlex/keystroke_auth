"""
config.py — централизованная конфигурация всех параметров системы.

Значения по умолчанию соответствуют параметрам, описанным в главах 3–4:
длина окна 50 диграфов, шаг 25, эмбеддинг 128, Triplet Loss с запасом 1,0,
веса голосования, инициализированные пропорционально AUC ветвей.
"""

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class Config:
    # --- признаки и окна (раздел 3.2, 3.4) ---
    window: int = 50               # длина окна в диграфах (~15 c набора)
    stride: int = 25               # шаг скольжения (50 % перекрытие)
    n_channels: int = 4            # DT, FT, DD, UU
    min_dwell_ms: float = 10.0     # нижняя граница длительности удержания
    max_dwell_ms: float = 1000.0   # верхняя граница
    savgol_window: int = 7         # окно фильтра Савицкого–Голея
    savgol_poly: int = 2           # степень полинома
    eps: float = 1e-6              # защита от деления на ноль

    # --- модели (раздел 3.5) ---
    emb_dim: int = 128             # размерность эмбеддинга
    lstm_hidden: int = 128
    lstm_layers: int = 2
    mlp_in_dim: int = 25           # 6 статистик × 4 канала + ER

    # --- обучение (раздел 3.6) ---
    margin: float = 1.0            # запас Triplet Loss
    loss: str = "all"              # "hardest" (как в тексте) или "all" (устойчивый)
    lr: float = 1e-3
    batch_size: int = 64
    epochs: int = 50
    patience: int = 8              # ранняя остановка
    val_fraction: float = 0.30     # доля валидации (70/30)
    seed: int = 42

    # --- верификация и голосование (разделы 2.4, 3.7) ---
    # веса инициализируются пропорционально AUC ветвей
    vote_weights: Dict[str, float] = field(default_factory=lambda: {
        "cnn": 0.387, "lstm": 0.344, "mlp": 0.274,
    })
    n_aggregate: int = 3           # окон для скользящего усреднения
    max_extra_windows: int = 3     # доп. окна при несогласии ветвей

    # --- пути ---
    data_dir: str = "data"
    checkpoint_dir: str = "checkpoints"

    def branch_freq_bins(self) -> int:
        """Число частотных компонент для CNN-ветви: N//2 + 1."""
        return self.window // 2 + 1

    def normalized_vote_weights(self) -> Dict[str, float]:
        """Нормировка весов голосования к сумме 1."""
        s = sum(self.vote_weights.values())
        return {k: v / s for k, v in self.vote_weights.items()}
