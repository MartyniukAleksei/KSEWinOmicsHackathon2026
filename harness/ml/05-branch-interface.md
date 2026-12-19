# Інтерфейс гілки в `src/predict.py`

Щоб підключити модель в ансамбль о 04:00, читати код `predict.py` не треба — достатньо цієї
сторінки.

## Три речення

1. **Гілка — це об'єкт із трьома членами:** `name`, дешевий `available() -> bool` (перевірка
   файлів, без важких імпортів) і `predict_log2(sequences, cells) -> {cell: np.ndarray}` у
   шкалі **log2**, без калібровки.
2. **Гілки реєструються за «видом»** (`@register_branch("мій_вид")` над фабрикою
   `make(**spec) -> branch`), а які саме гілки бігти — каже конфіг `artifacts/branches.json`,
   не код: підключення четвертої гілки — це правка JSON.
3. **Композиція й калібровка спільні й недоторкані:** `predict.py` змішує log2-виходи гілок
   за вагами, один раз застосовує `κ_c + s·(y_c − centre_c)` з `s = 0.20` (виведене як
   `ρ·R_hi`, **не підбирається сіткою**) і лише потім переводить у відношення. Гілка на це не
   впливає, бо повертає log2 **до** калібровки.

Файлу `artifacts/branches.json` за замовчуванням **немає** → працює рівно одна гілка,
`lightgbm`, і вихід побайтово той самий, що й до появи інтерфейсу (перевірено `cmp`).

## Приклад: додати донавчений RNA-FM у блендінг

```jsonc
// artifacts/branches.json
{"branches": [
  {"name": "lgbm",  "kind": "lightgbm", "weight": 1.0, "required": true},
  {"name": "rnafm", "kind": "rnafm",    "weight": 0.4, "zscore": true,
   "ckpt_dir": "artifacts/rnafm", "device": "cpu"}
]}
```

```bash
.venv/bin/python src/predict.py --list-branches          # READY / MISSING по кожній
.venv/bin/python src/predict.py in.csv submission_StayHard.csv
```

Ключі спеки: `name`, `kind`, `weight` (блендінг у log2: `Σ wᵢ·yᵢ / Σ wᵢ`), `required`
(за замовчуванням `false`), `zscore` (z-нормувати вихід гілки перед зважуванням — це те
саме «scale matching», яким M4 міряв приріст). Будь-який інший ключ іде у фабрику гілки
(`ckpt_dir`, `device`, `art_dir`, …).

## Якщо ваг немає

`available()` гілки `rnafm` — це просто пошук `artifacts/rnafm/*/model.pt`. Якщо чекпойнтів
немає (ще качаються з Colab), гілка **пропускається з попередженням**, і прогноз збирається
з решти гілок; з однією живою гілкою вихід побайтово той самий, що без конфігу. Поставити
`"required": true` — і замість пропуску буде зрозуміла помилка. `torch` і `multimolecule`
імпортуються **всередині** `src/branch_rnafm.py`, тож на ноутбуці без них `predict.py`
працює; якщо гілку попросили без них — читабельний `ImportError` з командою встановлення.

## Нова сімейка гілок за 20 рядків

```python
# src/branch_mine.py — torch/jax/що завгодно імпортувати ВСЕРЕДИНІ методів
class MyBranch:
    def __init__(self, name="mine", ckpt_dir="artifacts/mine", **_):
        self.name, self.ckpt_dir = name, ckpt_dir
    def available(self):        return os.path.isdir(self.ckpt_dir)
    def why_unavailable(self):  return f"немає {self.ckpt_dir}/"
    def predict_log2(self, sequences, cells):
        ...                      # тільки sequence на вході!
        return {c: np.asarray(y[c], dtype=float) for c in cells}   # log2

def make_branch(**spec): return MyBranch(**spec)
```

```python
# src/predict.py — єдина правка в коді
@register_branch("mine")
def _make_mine(**spec):
    from branch_mine import make_branch
    return make_branch(**spec)
```

Контракт, який `predict.py` перевіряє сам і через який гілка не пройде мовчки: форма
`(len(sequences),)` на кожен тип клітини, усі значення скінченні, цикл по `cells` (список
приходить із `config.CELLS` через `calibration.json`, четвертий тип додається без правок
логіки), на вході **тільки `sequence`** — ніякої таксономії, кластерів чи кешу прогнозів.
