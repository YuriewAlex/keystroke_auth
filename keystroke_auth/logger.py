

import time
import threading
import random
from collections import deque
from typing import List, Dict, Optional

try:
    from pynput import keyboard
    _HAS_PYNPUT = True
except Exception:
    keyboard = None
    _HAS_PYNPUT = False


class KeystrokeLogger:
    def __init__(self, synthetic: Optional[bool] = None):
        self.synthetic = (not _HAS_PYNPUT) if synthetic is None else synthetic
        self._buffer: deque = deque()
        self._down_ts: Dict[str, float] = {}
        self._lock = threading.Lock()
        self._listener = None

    @staticmethod
    def _now_ms() -> float:
        return time.perf_counter() * 1000.0

    def _normalize(self, key) -> str:
        if hasattr(key, "char") and key.char is not None:
            return "char"
        return str(key).replace("Key.", "")

    def _on_press(self, key):
        code = self._normalize(key)
        if code not in self._down_ts:
            self._down_ts[code] = self._now_ms()

    def _on_release(self, key):
        code = self._normalize(key)
        down = self._down_ts.pop(code, None)
        if down is None:
            return
        event = {"key": code, "down": down, "up": self._now_ms()}
        with self._lock:
            self._buffer.append(event)

    # ------------------------------------------------------------------ #
    def start(self):
        """Запуск перехвата (реальный режим) либо подготовка синтетики."""
        if self.synthetic:
            return
        self._listener = keyboard.Listener(
            on_press=self._on_press, on_release=self._on_release)
        self._listener.start()

    def stop(self):
        if self._listener is not None:
            self._listener.stop()
            self._listener = None

    def drain(self) -> List[Dict]:
        """Извлекает накопленные события и очищает буфер."""
        with self._lock:
            events = list(self._buffer)
            self._buffer.clear()
        return events

    # ------------------------------------------------------------------ #
    def synth_session(self, n_keys: int = 600, profile=1.0,
                      backspace_rate: float = 0.04, rng=None) -> List[Dict]:
        """
        Генерация синтетической сессии для отладки конвейера.

        profile может быть скаляром (общий темп) либо словарём с
        индивидуальными параметрами пользователя:
            {"dwell": μ_dwell, "flight": μ_flight,
             "dwell_sd": σ, "flight_sd": σ, "bs": backspace_rate}
        Богатый профиль обеспечивает различимость пользователей.
        """
        rng = rng or random.Random()
        if isinstance(profile, dict):
            mu_d = profile.get("dwell", 95.0)
            mu_f = profile.get("flight", 120.0)
            sd_d = profile.get("dwell_sd", 18.0)
            sd_f = profile.get("flight_sd", 35.0)
            backspace_rate = profile.get("bs", backspace_rate)
        else:                                   # скаляр — общий множитель темпа
            mu_d, mu_f = 95.0 * profile, 120.0 * profile
            sd_d, sd_f = 18.0, 35.0

        events, t = [], 0.0
        rho = profile.get("rho", 0.0) if isinstance(profile, dict) else 0.0
        prev_z = 0.0
        for _ in range(n_keys):
            is_bs = rng.random() < backspace_rate
            key = "Backspace" if is_bs else "char"
            # коррелированный во времени компонент (индивидуальный ритм),
            # сохраняющийся после z-нормализации окна
            z = rho * prev_z + (1.0 - abs(rho)) * rng.gauss(0.0, 1.0)
            prev_z = z
            dwell = self_clip(rng.gauss(mu_d, sd_d) + z * sd_d)
            down = t
            up = down + dwell
            events.append({"key": key, "down": down, "up": up})
            flight = max(rng.gauss(mu_f, sd_f) - z * sd_f, 5.0)  # антифаза к dwell
            t = down + dwell + flight
        return events


def self_clip(x: float, lo: float = 12.0, hi: float = 900.0) -> float:
    return max(lo, min(hi, x))


def make_user_profile(user_id: int, seed: int = 0) -> dict:
    """
    Детерминированный индивидуальный профиль пользователя для синтетики.
    Варьирует средние и разброс времён удержания/перелёта и частоту Backspace,
    что делает пользователей различимыми в пространстве признаков.

    Между пользователями средние времена разнесены широко, а внутри
    пользователя разброс умеренный — это обеспечивает преобладание
    межпользовательского расстояния над внутрипользовательским.
    """
    rng = random.Random(seed * 7919 + user_id)
    return {
        "dwell":     rng.uniform(60.0, 160.0),
        "flight":    rng.uniform(70.0, 230.0),
        "dwell_sd":  rng.uniform(6.0, 12.0),
        "flight_sd": rng.uniform(10.0, 20.0),
        "bs":        rng.uniform(0.02, 0.09),
        "rho":       rng.uniform(-0.85, 0.85),   # индивидуальный ритм (инвариант z-норм)
    }
