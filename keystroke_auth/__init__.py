"""
keystroke_auth — верификация пользователя по клавиатурному почерку
для онлайн-систем прокторинга.

Пакет реализует методику из глав 3–4:
  * сбор клавиатурных событий (логгер);
  * конвейер предобработки (диграфы, фильтрация, сглаживание, окна,
    z-нормализация, частотно-временно́е представление);
  * три нейросетевых экстрактора эмбеддингов (CNN, LSTM, MLP);
  * метрическое обучение с функцией потерь Triplet Loss;
  * финальная система верификации: индивидуальные профили,
    голосование по расстояниям и обработка несогласия ветвей.
"""

from .config import Config
from .logger import KeystrokeLogger
from .features import (
    extract_digraph_features, error_rate,
    filter_artifacts, smooth_channels, make_windows,
    z_normalize, to_spectrum, stat_features,
)
from .models import CNNEncoder, LSTMEncoder, MLPEncoder, build_models
from .train import batch_triplet_loss, batch_all_triplet_loss, train_encoder
from .verification import VerificationSystem
from .evaluate import (
    evaluate, compute_eer, compute_auc, roc_curve,
    far_frr_curves, far_frr_at_threshold,
    collect_distances, collect_branch_distances,
    format_report, save_roc_plot,
)

__all__ = [
    "Config",
    "KeystrokeLogger",
    "extract_digraph_features", "error_rate",
    "filter_artifacts", "smooth_channels", "make_windows",
    "z_normalize", "to_spectrum", "stat_features",
    "CNNEncoder", "LSTMEncoder", "MLPEncoder", "build_models",
    "batch_triplet_loss", "batch_all_triplet_loss", "train_encoder",
    "VerificationSystem",
    "evaluate", "compute_eer", "compute_auc", "roc_curve",
    "far_frr_curves", "far_frr_at_threshold",
    "collect_distances", "collect_branch_distances",
    "format_report", "save_roc_plot",
]

__version__ = "1.0.0"
