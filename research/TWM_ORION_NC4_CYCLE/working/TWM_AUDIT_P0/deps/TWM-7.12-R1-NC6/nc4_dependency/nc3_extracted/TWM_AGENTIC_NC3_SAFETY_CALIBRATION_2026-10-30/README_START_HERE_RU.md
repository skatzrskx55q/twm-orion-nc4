# Начать работу с TWM-Agentic-JEPA NC3

**Актуальный рабочий baseline: NC3 (train-only calibrated NC2).** Исходные checkpoint NC2 и NC1 сохранены без изменений. Старая оригинальная v7.12 по-прежнему отсутствует. Ранние истории и эксперименты вложены в архив.

## Быстрый запуск

После распаковки полного архива перейдите в корень, содержащий `agentic_nc1_analysis/`, `TWM_AGENTIC_NC2_SCALE_EXPERIMENT_2026-10-30/` и `TWM_AGENTIC_NC3_SAFETY_CALIBRATION_2026-10-30/`.

Среда проверена на Linux, Python 3.13.5, PyTorch 2.10.0 CPU. На CPU:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python TWM_AGENTIC_NC3_SAFETY_CALIBRATION_2026-10-30/verify_nc3.py
```

Проверка пересчитывает шесть полных экзаменационных траекторий, сверяет их с JSON и проверяет, что inference не пользуется эталонным решателем. Около 1 235 проверок.

Для воспроизведения выбора коэффициентов **только по TRAIN-origin dev** (перезапишет dev JSON, лучше в копии):

```bash
python TWM_AGENTIC_NC3_SAFETY_CALIBRATION_2026-10-30/select_numeric_nc3.py
```

Для повторного полного экзамена (используйте отдельную копию архива и удалите только `results/eval_{seed}_*.json` и `results/SUMMARY.json` в NC3):

```bash
for seed in 811 812 814; do python TWM_AGENTIC_NC3_SAFETY_CALIBRATION_2026-10-30/eval_nc3.py "$seed"; done
python TWM_AGENTIC_NC3_SAFETY_CALIBRATION_2026-10-30/eval_nc3.py summary
```

Для post-hoc активного числового стресса (9–12) — аналогично используйте копию и скрипт `active_extrap_nc3.py`.

## Что сохраняет NC3

- Прогноз маски эффектов по нейронным оценкам v7.11 + FactorEnergy unary/pair + мягкий NumericConfidence penalty.
- Числовой штраф **не** oracle, не hard gate и не программная проверка допустимости.
- Типизированный `write_joint` материализует выбранные эффекты.
- 3 seed: коэффициенты NC3 811=5.0, 812=5.0, 814=8.0. Не путать их с новыми весами: все NC2 checkpoint полностью переиспользуются.
- Полный архив NC2 и его более ранняя история сохранены в соседних каталогах. Не удаляйте их до проверки.

**Результат:** Standard 48/48; OOD 1–3 46/72; OOD 5–8 21/48; первые числовые нарушения OOD 5/120. На активном 9–12 только 4/24, так что широкий перенос пока недостижим. Основной научный результат — улучшенная калибровка существующей узкоспециализированной модели, а не новая физика.
