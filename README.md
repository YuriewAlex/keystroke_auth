# keystroke_auth — верификация пользователя по клавиатурному почерку

Реализация методики непрерывной идентификации пользователя для онлайн-систем
прокторинга (главы 3–4 ВКР). Система построена по принципу ансамблевого
объединения трёх взаимодополняющих нейросетевых моделей (CNN, LSTM, MLP) с
эмбеддинговым представлением пользователей и принятием решения по схеме
голосования по расстояниям.

## Структура проекта

```
keystroke_auth/
├── keystroke_auth/            # пакет с основной логикой
│   ├── __init__.py            # публичный API
│   ├── config.py              # все гиперпараметры (Config)
│   ├── logger.py              # логгер клавиатурных событий (pynput + синтетика)
│   ├── features.py            # извлечение признаков и конвейер предобработки
│   ├── models.py              # три энкодера эмбеддингов (CNN/LSTM/MLP)
│   ├── train.py               # Triplet Loss, онлайн-майнинг, цикл обучения
│   ├── verification.py        # финальная система: профили, голосование, консенсус
│   └── evaluate.py            # метрики FAR/FRR/EER/AUC, ROC, сбор расстояний
├── scripts/
│   ├── train_pipeline.py      # сквозное обучение трёх ветвей
│   ├── verify_demo.py         # демонстрация работы системы верификации
│   ├── evaluate_system.py     # оценка качества: метрики ветвей и ансамбля, ROC
│   └── smoke_test.py          # проверка корректности всех компонентов (37 проверок)
└── requirements.txt
```

## Установка

```bash
pip install -r requirements.txt
```

`pynput` опционален: без него логгер автоматически работает в синтетическом
режиме (генерация правдоподобного потока событий), что позволяет прогонять
весь конвейер без доступа к клавиатуре.

## Использование

Проверка корректности конвейера (24 проверки форм, потоков и логики):

```bash
python -m scripts.smoke_test
```

Сквозное обучение трёх ветвей (синтетические данные по умолчанию):

```bash
python -m scripts.train_pipeline --users 10
# для реального набора:
python -m scripts.train_pipeline --aalto /path/to/aalto
```

Демонстрация системы верификации (регистрация, калибровка, голосование,
обработка несогласия ветвей):

```bash
python -m scripts.verify_demo
```

Оценка качества (метрики по ветвям и ансамблю, ROC-кривая):

```bash
python -m scripts.evaluate_system
# создаёт roc_ensemble.png и profiles.json
```

## Оценка качества (модуль evaluate)

```python
from keystroke_auth.evaluate import evaluate, collect_distances, save_roc_plot

# distances: окна genuine и impostor относительно профиля пользователя
dd = collect_distances(system, "U1", genuine_windows, impostor_windows)
metrics = evaluate(dd["genuine"], dd["impostor"])
# {"eer", "auc", "threshold", "far", "frr"}
save_roc_plot(dd["genuine"], dd["impostor"], "roc.png", label="Ансамбль")
```

Модуль `evaluate` содержит: `compute_eer`, `compute_auc`, `roc_curve`,
`far_frr_curves`, `far_frr_at_threshold`, `evaluate` (полный набор метрик),
`collect_distances` / `collect_branch_distances` (сбор расстояний из системы),
`format_report` и `save_roc_plot`.

## Сохранение и загрузка профилей

Регистрация пользователей сохраняется на диск и переживает перезапуск:

```python
system.enroll("U1", enrollment)
system.calibrate(genuine_d, impostor_d)
system.save_profiles("profiles.json")     # профили + пороги в JSON

# позднее, в новом процессе:
system2 = VerificationSystem(build_models(cfg), cfg)
system2.load_profiles("profiles.json")    # восстановление профилей и порогов
system2.remove_user("U1")                  # отзыв регистрации
```

Профили хранятся как 128-мерные векторы по каждой ветви (списки float),
вместе с порогом τ, порогами ветвей и весами голосования. Формат переносим
и не зависит от версии PyTorch.

## Сбор данных в эксплуатации

```python
from keystroke_auth import KeystrokeLogger
from keystroke_auth.features import preprocess_all
from keystroke_auth.config import Config

logger = KeystrokeLogger()          # реальный режим, если доступен pynput
logger.start()
# ... пользователь набирает текст ...
events = logger.drain()             # [{'key','down','up'}, ...]
logger.stop()

reps = preprocess_all(events, Config())   # представления для трёх ветвей
```

## Схема принятия решения (раздел 2.4)

Итоговое расстояние — взвешенное среднее косинусных расстояний трёх ветвей
до индивидуальных эталонных профилей:

```
d_final = α·d_cnn + β·d_lstm + γ·d_mlp,   α≈0.387, β≈0.344, γ≈0.274
```

Окно признаётся легитимным при `d_final ≤ τ`, где `τ` калибруется по точке
равной ошибки (EER). Дополнительно реализован механизм обработки несогласия:

* все три ветви «за» → уверенное положительное решение;
* все три ветви «против» → уверенный отказ с предупреждением о подмене;
* иначе → накопление до `max_extra_windows` дополнительных окон и решение
  большинством голосов по их совокупности.

## О данных и точности

Обучение моделей и оценка точности (EER, AUC) рассчитаны на реальный набор
**Aalto Keystroke Dataset**. Встроенный синтетический генератор предназначен
для проверки работоспособности и согласованности конвейера, а **не** для
достижения целевых показателей качества: после поканальной z-нормализации
синтетические сессии несут ограниченный объём различающей информации, поэтому
осмысленные значения EER/AUC получаются только на реальных данных. Для
воспроизведения экспериментов главы 4 необходимо адаптировать `load_aalto()`
в `scripts/train_pipeline.py` под формат набора.
```
```
