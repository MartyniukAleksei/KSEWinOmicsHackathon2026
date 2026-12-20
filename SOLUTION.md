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
.venv/bin/python src/fit_final.py       # навчити начисто й записати ваги
.venv/bin/python src/predict.py --self-test   # перевірка інференсу на вигаданих даних
.venv/bin/python src/evaluate.py       # обидва CV-протоколи, 5 сідок
```

Перший запуск рахує структурні ознаки ViennaRNA — близько 14 хвилин на 8 ядрах, далі
кеш у `artifacts/struct_train_pf.npy` і секунди.

`evaluate.py` довгий: 2 протоколи × 5 сідок × 5 фолд × 3 типи клітин.

---

## Як отримати сабміт

Модель, яку ми здаємо, лежить у `artifacts/final/` — 9 бустерів LightGBM і
`calibration.json`, разом 9.4 МБ. Ваги в репозиторії, перетренування для інференсу не треба.

Коли організатори дадуть тестовий файл:

```bash
.venv/bin/python src/predict.py benchmark.csv submission_StayHard.csv
```

Скрипт рахує ознаки для тих послідовностей, які прийшли, ViennaRNA включно, тож на 430
рядках це кілька хвилин. На виході перевіряється: порядок `guid` збережено, усі значення
скінченні й строго додатні, і прогнози по типах клітин не однакові — інакше блок 4 нуль.

### Конфігурацію обирає замір, а не константа

`predict.py` більше не вважає, що найкраща конфігурація — та, під яку писались ваги. Перед
прогнозом він кличе [`src/select_best.py`](src/select_best.py): той рахує **кожного
кандидата, якого ми маємо**, out-of-fold, на **обох** протоколах, нашим скорером і нашими
фолдами, друкує таблицю й повертає переможця. Правило — гейт із
[`harness/ml/06-architecture-of-record.md`](harness/ml/06-architecture-of-record.md) §3: не
гірше на обох протоколах і краще хоча б на одному, з запасом понад 0.05. Нічия лишає
чинну конфігурацію, тож сідовий шум сабміт не змінює.

Кандидат, у якого є OOF-матриця, але немає ваг на диску, потрапляє в таблицю з позначкою
`run? NO` і **ніколи не обирається**: інакше вибір назвав би сабміт, якого ми не вміємо
зробити. Саме так у таблиці видно, що `50/50 feat_motifs + pooled_mt_motifs` (35.57 на
кластері) і `feat_junction` (17.33 на родинному) лишились поза здачею лише через
відсутність серіалізованих ваг.

Станом на 20.12 вибір дає **m0 + hepa-спеціаліст @ 0.5 у колонці `rel_hepa`**:

| конфігурація | cluster | family |
|---|---:|---:|
| m0, чинна композиція A+G | 34.360 ± 0.18 | 16.865 ± 1.29 |
| **обрана** | **34.579 ± 0.20** | **17.996 ± 1.22** |

Змішування — рангове, після чого колонка відображається назад на **власні** відсортовані
значення. Тобто вона зберігає точно той самий набір чисел, що й m0: амплітуда, під яку
виведено `s = 0.20`, не рухається, блок 3 змінитись не може, змінюється лише порядок —
блоки 1, 2 і 4. Перевірено на 40 реальних послідовностях: `rel_mtubes` і `rel_tcell`
побайтово такі самі, як із `--no-select`, `rel_hepa` — той самий мультимножинний набір,
30 рангів із 40 інші.

Таблиця пишеться в `artifacts/selection_main.json`. Корисні режими:

```bash
.venv/bin/python src/predict.py --select-only          # лише таблиця, без прогнозу
.venv/bin/python src/predict.py --no-select ...        # стара фіксована конфігурація
.venv/bin/python src/select_best.py --criterion sum    # інший критерій, для огляду
```

Вибір потребує розмічених даних і читає лише тренувальну таблицю — файл, який
прогнозується, не має міток і не скорується ніколи. Якщо тренувальної таблиці чи
OOF-матриць немає (журі з самими вагами), вибір пропускається з попередженням і працює
стара фіксована конфігурація.

Підібрані на CV константи: `lambda` 0.1, `nu_shared` 1.5, `nu_cell` 0.6, `s` 0.05.
Кластерний протокол, seed 42: b1 13.41, b2 7.05, b4 16.34, b3 1.80 (проєкція), разом 38.60.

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
| `src/fit_final.py` | тренування начисто й серіалізація ваг у `artifacts/final/` |
| `src/predict.py` | **інференс**: submission-CSV на вході, заповнений CSV на виході |
| `src/select_best.py` | **вибір конфігурації**: скорить усіх кандидатів OOF на обох протоколах і повертає переможця |
| `src/predict_bonus.py` | **інференс бонусу**: спеціаліст проти основної моделі, обирається кращий |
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

## Бонус

Спеціаліст по гепатоцитах — окремий деліверабл: [`BONUS.md`](BONUS.md). Код у
`src/bonus.py`, ваги в `artifacts/bonus/`, сабміт через
`python src/bonus.py predict --cell hepa --template benchmark.csv out.csv`.

## Стан на здачу, 20.12.2026

Конфігурація **заморожена**: `predict.py` і `predict_bonus.py` більше не обирають модель
на льоту. Шиється те, що в `artifacts/branches.json` — `lgbm + rank + delta`, саме той
склад, під який виведене `s = 0.29` у `artifacts/final/calibration.json`. Вибір по OOF
лишився під прапорцем `--select` і до сабміту не причетний: він читає тренувальну
таблицю, тож на чужій машині дав би іншу модель.

Сабміт:

```bash
.venv/bin/python src/predict.py benchmark.csv submission_StayHard.csv
.venv/bin/python src/predict_bonus.py --cell hepa benchmark.csv bonus_StayHard.csv
```

Чого немає: нейромережеві гілки й передтреновані RNA-енкодери у складі, що здається
(виміряні, відхилені — див. `harness/presentation/limitations.md`), і стекінг.
