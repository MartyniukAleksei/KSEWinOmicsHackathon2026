# Рішення: код пайплайну

Цей файл описує **код** у `src/`. Правила роботи — [`AGENTS.md`](AGENTS.md), накопичений
контекст — [`harness/`](harness/README.md). `README.md` у корені належить організаторам
і не змінювався.

Що де лежить з нашого:

- [`harness/ml/02-experiment-log.md`](harness/ml/02-experiment-log.md) — усі заміри
- [`harness/ml/03-heorhii-scoring-and-experiments.md`](harness/ml/03-heorhii-scoring-and-experiments.md) — скорер, структура балів, гілки
- [`harness/biology/01-heorhii-ires-type-tropism.md`](harness/biology/01-heorhii-ires-type-tropism.md) — чому гепатоцити йдуть проти решти
- [`harness/presentation/limitations.md`](harness/presentation/limitations.md) — обмеження

---

## Середовище

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
    pandas numpy scipy scikit-learn lightgbm xgboost ViennaRNA pyarrow
```

Або `conda env create -f environment.yml`. Сід 42, фіксований у `src/config.py`.

**macOS без Homebrew:** LightGBM і XGBoost не завантажаться — їхній rpath шукає
`libomp.dylib` лише в `/opt/homebrew` і `/opt/local` і не містить `@loader_path`, тож
симлінк поруч не допомагає. Позичаємо копію з колеса scikit-learn:

```bash
SP="$PWD/.venv/lib/python3.12/site-packages"
install_name_tool -add_rpath "$SP/sklearn/.dylibs" "$SP/lightgbm/lib/lib_lightgbm.dylib"
install_name_tool -add_rpath "$SP/sklearn/.dylibs" "$SP/xgboost/lib/libxgboost.dylib"
```

На Linux і Colab цього не потрібно.

---

## Як запускати

З кореня репозиторію.

```bash
.venv/bin/python src/scoring.py        # самоперевірка скорера, 5 сценаріїв
.venv/bin/python src/eda.py            # факти з даних, без моделювання
.venv/bin/python src/baseline.py       # гілка A
.venv/bin/python src/variant_g.py      # гілка G
.venv/bin/python src/blend.py          # злиття A+G, бутстреп, калібрування
.venv/bin/python src/block3.py         # проєкція блоку 3 за rho
.venv/bin/python src/length_check.py   # діагностика залежності від довжини
.venv/bin/python src/evaluate.py       # обидва CV-протоколи, 5 сідок
```

Перший запуск рахує структурні ознаки ViennaRNA — близько 14 хвилин на 8 ядрах, далі
кеш у `artifacts/struct_train_pf.npy` і секунди.

`evaluate.py` довгий: 2 протоколи × 5 сідок × 5 фолд × 3 типи клітин.

---

## Файли

| Файл | Призначення |
|---|---|
| `src/config.py` | **єдине джерело правди**: типи клітин, константи, обидва CV-протоколи |
| `src/scoring.py` | репліка офіційного скорера + самоперевірки |
| `src/features.py` | 2117 ознак із послідовності, кеш структури |
| `src/eda.py` | факти з даних |
| `src/baseline.py` | гілка A |
| `src/variant_g.py` | гілка G: класифікатор + регресор на активних |
| `src/blend.py` | злиття гілок, бутстреп, калібрування |
| `src/block3.py` | проєкція блоку 3 як функції rho |
| `src/length_check.py` | діагностика довжини |
| `src/evaluate.py` | обидва протоколи × сідки, у форматі журналу |
| `artifacts/oof_*.npy` | OOF-прогнози, 3×1686, спільний контракт для стекінгу |

---

## Три правила, які легко порушити

1. **Таксономія не є ознакою.** `organism`, `family`, `taxonomy`, `cluster` є лише в train.
   Дозволено як допоміжна ціль і для стратифікації CV — ніколи як вхід моделі.

2. **Тип клітин — параметр.** `CELLS` живе в `src/config.py`, усе ходить циклом по ньому,
   ваги блоків рахуються як `BLOCK_TOTALS[...] / len(CELLS)`. Четвертий тип додається
   правкою одного рядка плюс `derive_constants` для його kappa.

3. **Два числа, не одне.** Результат — це `cluster-CV` **і** `family-CV` з Picornaviridae
   окремою відкладеною фолдою, плюс середнє ± стандартне відхилення по сідках.
   `src/evaluate.py` друкує одразу в форматі журналу.

**Перед кожним submission:** `std(delta) > 0` (інакше блок 4 обнуляється), усі значення
скінченні й строго додатні, кількість рядків і guid збігаються з шаблоном.

---

## Чого ще немає

Нейромережеві гілки, передтреновані RNA-енкодери, передтренування на GSE74277, стекінг,
**скрипт інференсу з деліверабла 2** і сам submission.
