# TWM-Agentic-JEPA — NC1: как восстановить и продолжить

**NC1 — новый рабочий baseline** (от 30.10.2026) на базе **Local Reconstruction**;
изменён только числовой коэффициент. **Все веса полностью неизменны**.
Точное восстановление исторической v7.12 невозможно: её оригинальные checkpoint утрачены.

## Содержимое

- `../TWM_v712_LOCAL_CONSISTENCY_RECON_2026-10-29/` — **полный исходный самостоятельный релиз** с 605 первоначальными файловыми записями, исходниками, весами и вложенной доступной историей 30 исследований.
- `FROZEN_PROTOCOL.json` — **замороженный до нового экзамена** выбор коэффициентов по TRAIN-validation и SHA256 исходных checkpoint.
- `STRESS_PROTOCOL_FROZEN.json` — отдельный последующий, не настроенный под результат, стресс-тест на величинах 5–8.
- `calibrated_candidate.py` — использование существующей модели с новым числовым коэффициентом без новых весов.
- `eval_calibrated.py`, `stress_test.py` — попарные тесты, результаты в `results/`.
- `verify_calibrated.py` — целостность, подсчёты, запрет oracle и точный повтор проверочных эпизодов.
- `RESEARCH_REPORT_RU.md` — полный отчёт с отрицательными результатами.

## Запуск в чистой распакованной папке

Проверенная среда: Python 3.13, PyTorch 2.10 CPU.
Из папки `TWM_AGENTIC_NUMERIC_STABILITY_2026-10-30`:

```bash
export PYTHONPATH="$PWD:$PWD/../TWM_v712_LOCAL_CONSISTENCY_RECON_2026-10-29:$PWD/../TWM_v712_LOCAL_CONSISTENCY_RECON_2026-10-29/project"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python verify_calibrated.py
```

Для полного пересчёта нового экзамена используйте **отдельную копию архива** и удалите `results/new_{seed}_{schedule}.json` вместе с `results/new_summary.json`. Затем запустите:

```bash
python eval_calibrated.py
```

Для повторения стресс-теста удалите из копии `results/stress_{seed}.json` и запустите:

```bash
python stress_test.py
```

Пример получения предсказания с обученными весами:

```python
from calibrated_candidate import load_calibrated
model = load_calibrated(811)
selected_effects = model.selection(world)  # world: MultiCase из исходного проекта
```

`selection()` предсказывает набор типизированных эффектов; числовая проверка истинных правил недоступна в пути инференса. Избранные эффекты применяются исходным `write_joint` для получения нового состояния.

**Внимание:** встроенные результаты и прежние OOD-экзамены уже раскрыты. Повторный прогон проверяет воспроизводимость, но не является новым слепым экспериментом. Самый трудный числовой стресс-тест NC1 прошла лишь в 5/36 эпизодах.

Для продолжения разработки: **сохраняйте NC1, Local Reconstruction и R1 как три отдельные неизменные контрольные точки**.
