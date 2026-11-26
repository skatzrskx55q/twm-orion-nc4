# Agentic-JEPA — NC2 scale-transfer study (30.10.2026)

**Текущий рабочий baseline — NC1.** Здесь новая исследовательская модель NC2, **не прошедшая numeric safety gate**, но улучшившая H90 на новых synthetic world seeds. Исторические original-v7.12 веса не восстановлены.

Папка `TWM_AGENTIC_NC2_SCALE_EXPERIMENT_2026-10-30` должна располагаться рядом с `agentic_nc1_analysis`, в которой распакованы два исходных каталога из NC1 ZIP. В комплект релиза всё включено, а исходный замороженный NC1 ZIP приложен отдельно в `HISTORY_ORIGINAL_ARCHIVE/`.

Проверенная среда: Python 3.13, PyTorch 2.10+cpu. Из директории NC2:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python verify_nc2.py
```

`verify_nc2.py` проверяет все исходные и новые SHA256, соответствие сохранённых эпизодов предзарегистрированным world seed, отсутствие изменений base и повторно пересчитывает шесть эпизодов из checkpoint. Оно **не переобучает** и **не пересчитывает все 240+ эпизодов**.

Для переобучения не трогать исходный sealed релиз — сделать копию каталога, затем:

```bash
python train_scale.py 811
python train_scale.py 812
python train_scale.py 814
```

Для полного независимого пересчёта нового экзамена скопировать релиз, удалить `results/eval_*.json`, затем:

```bash
python eval_scale.py 811
python eval_scale.py 812
python eval_scale.py 814
python eval_scale.py summary
```

Для повторения дополнительной диагностики после первого экзамена: удалить `results/active_extrap_*.json` в копии и запустить `python active_extrap_diagnostic.py {811,812,814}` и `python active_extrap_diagnostic.py summary`.

**Два научных ограничения:** (1) значение 33/36 на неактивном тесте 9–12 нельзя использовать как evidence; (2) числовые нарушения 7→8 в 5–8, поэтому NC1 остаётся baseline, NC2 — только кандидат. Новые гипотезы следует испытывать на новом независимом материале без подбора под раскрытые результаты.
