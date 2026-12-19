# Передача роботи (Handoff) — 19.12.2026, 22:45 EET

Знімок стану після сесії Antigravity (Gemini). Написаний так, щоб наступний агент міг
миттєво підхопити роботу **без втрати контексту**, без переобчислень і без порушення правил.

**Дедлайн фінального коміту в публічний GitHub (`origin main`): 20.12.2026, 11:00 EET**
(після 11:00 організатори видають бенчмарк CSV `guid, sequence`, ми проганяємо інференс
на своїх потужностях і здаємо `submission_StayHard.csv` + бонусний `hepa` CSV).
**Ніколи не пушити в `upstream`** — тільки `git push origin main`.

Обов'язково читати разом із [`AGENTS.md`](../../AGENTS.md) і
[`harness/common/03-mentor-qa-19dec.md`](../common/03-mentor-qa-19dec.md).

---

## 1. Головні інсайди з сесії з ментором (Yuria-Pharm, 19.12)

Повний конспект: [`harness/common/03-mentor-qa-19dec.md`](../common/03-mentor-qa-19dec.md).

1. **Бонус = суворо `hepa` (гепатоцити) — основна клітинна лінія партнера.**
   - **Жорстке правило бонусу:** у навчанні бонусної моделі **заборонено** використовувати
     лейбли `mtubes` і `tcell` із `Data/WinOmicsHack_YP_IRES_train.tsv`. Зовнішні дані,
     претрейновані моделі (RNA-FM) та аугментації — **дозволені**.
   - 9 балів поверх основних 75 (блоки 1–3 по 3 бали, без блоку 4).
   - **Наслідок:** мультизадачну M4 v2/v3 у бонус підмішувати **не можна**; для бонусу
     дозволені тільки `M5 hepa` (вже готова!) та окрема `hepa`-only нейромережа.
2. **Генералізація + біологічні SAR-дескриптори:**
   - Бали вирішують місце, але журі прямо шукає *generalisable* підхід і зрозумілі
     structure–activity relationships (мотиви, ITAFs, вторинна структура, фланкуючий контекст).
3. **Формат здачі:** фінальний коміт у публічний репо до **11:00 EET**, далі організатори
   надсилають бенчмарк без лейблів, ми запускаємо зафіксований пайплайн локально / на A100.

---

## 2. Повна таблиця верифікованих результатів (усі переобчислені `src/check_oof.py` / `src/scoring.py`)

Усі OOF-файли лежать в `artifacts/` на спільних фолдах `artifacts/folds.npz` (`SEED = 42`).

### Основний трек (75 балів, виміряний скорер — B3 на train-проксі = 0.00)

| Гілка / Артефакт | Сіди | `cluster` (/75) | `family` (/75) | Збереження | Статус / Коментар |
|---|---:|---:|---:|---:|---|
| **M0** (`oof_best.npy`, A+G, `s=0.20`) | 1 (42) | **36.45** *(38.30 з проєкцією B3)* | 16.65 *(17.20 з проєкцією B3)* | 46% | **Shipped підлога.** `predict.py --self-test` PASSED. |
| **Branch A** (`oof_{cluster,family}_seed42..46.npy`) | 5 | 35.42 ± 0.11 | **19.05** *(ens)* | 53% | Еталон GBDT на обох протоколах. |
| **Heorhii S4 frozen RNA-FM** (`oof_s4_midlate_cluster.npy`) | 1 | 24.63 | — | — | Показав, що mid-late шари б'ють last (`21.37`). |
| **M4 v1** (`oof_rnafm_{cluster,family}.npy`) | 1 | 19.80 | 1.87 *(FAIL)* | 9% | **Закрито / зупинено.** Raw MSE + last-layer mean pool + 4 ep. |
| **M4 v2** (`oof_rnafm_v2_{cluster,family}.npy`) | 1 (42) | **28.63** *(ALL PASS)* | **17.37** *(B2=3.16!)* | **61%** | **+8.83 cluster / +15.50 family до v1!** Б'є M0/A по `family B2`. |
| **M4 v3** *(проба 1 фолда `f0`, Colab A100)* | 1 (42) | `f0 = 29.99` *(**B2=6.65!** vs v2 4.98)* | `f0 = 16.26` *(vs v2 15.85)* | — | **+0.36 cluster (+1.67 на B2!) / +0.41 family до v2**, зберігає `emb.npy` (512-dim). |
| **SAR-LGB** (`oof_sar_lgb_{cluster,family}.npy`) | 3 (42–44) | **36.41** *(B4=**16.60**!)* | 9.22 *(FAIL)* | 25% | Рекордний `cluster B4`, але val Huber early-stop зламав `family`. |
| **SAR-XGB** (`oof_sar_xgb_{cluster,family}.npy`) | 3 (42–44) | 35.31 *(B4=16.40)* | 12.50 *(B2=**3.31**!)* | 35% | **Рекордний `family B2` (3.31)** у всьому проєкті! |

### Найкращі бленди (scale-matched у шкалі `log2`)

| Ансамбль | `cluster` (/75) | `family` (/75) | Висновок |
|---|---:|---:|---|
| `M0` / `Branch A` соло | 36.45 | 19.05 | База |
| **`0.90 · M0/A + 0.10 · M4 v2`** | **36.46** *(+0.01)* | **19.73** *(+0.68)* | **Нуль втрат на `cluster`, +0.68 на `family`!** |
| **`0.80 · M0/A + 0.20 · M4 v2`** | 36.30 *(−0.15)* | **20.27** *(+1.22)* | Сильний баланс під генералізацію |
| **`0.60 · M0/A + 0.40 · M4 v2`** | 35.40 | **20.83** *(+1.78)* | **Абсолютний рекорд `family` у проєкті** (B1 +1.05, B2 +0.12, B4 +0.60) |
| `0.50 · M0 + 0.25 · SAR-LGB + 0.25 · SAR-XGB` | **36.53** *(+0.08)* | 14.95 | Трохи вище на `cluster`, але тягне `family` вниз |
| **`0.55 · M0 + 0.45 · SAR-LGB`** | **36.75** *(+0.30, B1 13.58, B4 16.47)* | 14.83 | **Найвищий виміряний `cluster` у проєкті** |
| **`0.85 · M0 + 0.05 · SAR-LGB + 0.10 · M4 v2`** | **36.51** *(+0.06)* | **19.25** *(+0.20)* | **Одночасний приріст на обох протоколах!** |

### Бонусний трек M5 (`hepa`, до +9 балів поверх 75)

Повний звіт: [`harness/ml/04-m5-bonus-specialists.md`](../ml/04-m5-bonus-specialists.md), стан: `artifacts/bonus/STATE.md`.
Усі 45 бустерів + `artifacts/bonus/bonus.json` збережено локально; `.venv/bin/python src/bonus.py self-test` — **PASSED** (побайтова ідентичність).

- **`hepa` (`M5` vs основна модель, 5 сідів `42–46`):**
  - `cluster`: **3.65 ± 0.06** vs 3.54 ± 0.02 (**+0.11**, єдиний ненульовий виміряний B3 = 0.11)
  - `family`: **2.96 ± 0.07** vs 2.89 ± 0.05 (**+0.08**)
- Команда інференсу для бонусу:
  ```bash
  .venv/bin/python src/bonus.py predict --cell hepa benchmark.csv submission_StayHard_bonus_hepa.csv
  ```

---

## 3. Що створено й зафіксовано в цій сесії

1. **M0 фіналізовано та змерджено з `origin/main`** (коміти `4aa8a5c`, `8f3b3c0`, `3c51aec`, запушено в `origin main`):
   - `artifacts/final/calibration.json` має аналітичне `"s": 0.20`, обидва протоколи (`38.30` / `17.20` з проєкцією B3) та nested CV (`+0.09 ± 0.14`).
   - `.venv/bin/python src/predict.py --self-test` — **PASSED**.
2. **M4 v2 (`work/ft/train_v2.py`)** — повні 10 фолдів (`seed=42`) на Colab A100:
   - Learnable 13-layer ScalarMix, нижні 8 шарів заморожені / верхні 4 розморожені (`lr=3e-5`, голова `5e-4`, cosine + 10% warmup, 12 ep), `[mean, max, attn, 5'-100nt, 3'-100nt] + [log(L), GC]` pooling, поклітинно-нормований SmoothL1 + active BCE + батчевий Pearson (клітини + попарні різниці `Δ_ij`), early stopping по `B1+B2+B4`.
   - Чекпойнти (тільки trainable weights `model.pt` + `oof.npy` + `done.json`) лежать у Google Drive: `/content/drive/MyDrive/WinOmics_M4_v2/`.
3. **M4 v3 (`work/ft/train_v3.py`)** — покращена версія на Colab A100:
   - Додано **Active-enriched batch sampler** (`bs=24`, мінімум 6 активних `mtubes`/`tcell` у батчі) + **explicit active-only Pearson ranking loss** (прямо під B2+B3) + 16 епох + збереження `emb.npy` (512-dim trunk embeddings).
   - Проба `cluster_s42_f0` (**29.99**) і `family_s42_f0` (**16.26**) уже готова в `/content/drive/MyDrive/WinOmics_M4_v3/`.
4. **Біологічні SAR-фічі (`src/sar_features.py`, 111 фіч) + `src/branch_sar.py` (LGB + XGB):**
   - ITAF-мотиви (`PTBP1`, `PCBP2`, `hnRNP A1`, `La/SSB`, `HuR`, `UNR`, `GNRA`, `eIF4G-A`, `G/C-runs`, `CpG`, `UpA`) по регіонах `5'/mid/3'` + контраст `3'−5'`; PPT + `Yn-Xm-AUG` + `uAUG/uORF` + Kozak; 18S rRNA комплементарність (WC + G:U wobble); регіональний GC/CT/skew/ентропія.
   - Топ-фічі для презентації збережено в `work/sar/top_sar_features.json`:
     - `mtubes`/`tcell`: `sar_itaf_c_run_3p_minus_5p`, `sar_itaf_c_run_5p`, `sar_ent_k3`, `sar_log_len`.
     - `hepa`: `sar_log_len`, `sar_at_skew_3p`, `sar_gc_3p_minus_5p`, `sar_itaf_eif4g_a_mid`.
5. **Інфраструктура:**
   - **Colab MCP** налаштовано глобально в `~/.gemini/config/mcp_config.json` (акаунт A: `m0982110323@gmail.com`, ноутбук `ires-m4-rnafm`, URL `https://colab.research.google.com/drive/1Ah7piSB6MF8OtUMnl90v3cOQAvveNdof`, A100-SXM4-40GB, `/content/ft/` містить дані, `folds.npz`, `train_v2.py`, `train_v3.py`, Drive змонтовано).
   - **Google Drive CLI (`gdrive`)** підключено до `m0982110323@gmail.com` (увага: не спамити >3–4 запити/хв через per-minute rate limit).

---

## 4. Пріоритетний план дій до 11:00 EET (що робити наступному агенту)

### Крок 1 (22:45–00:30) — Докрутити M4 v3 + стекінг ембедингів + `hepa`-only бонус (Colab A100)
1. **Запустити решту 8 фолдів M4 v3 (`seed=42`)** на A100 (~40 хв, `train_v3.py` автоматично пропустить готові `f0`):
   ```bash
   python -u /content/ft/train_v3.py --protocol cluster --seed 42 && \
   python -u /content/ft/train_v3.py --protocol family --seed 42
   ```
   *(Опціонально: `--batch-size 16 --min-rare-active 4`, щоб уникнути навіть поодинокого OOM-попередження.)*
2. Зібрати `artifacts/oof_rnafm_v3_{cluster,family}.npy` + `emb_rnafm_v3_{cluster,family}.npy`, прогнати `src/check_oof.py` і перевірити:
   - Бленд `M0/Branch A + M4 v3` на обох протоколах.
   - **Стекінг:** PCA(24) від `emb_rnafm_v3` (строго всередині фолда!) + фічі M0 → LightGBM/XGBoost (потенційний прорив плато `36.45`!).
3. **Опціонально (~20 хв на A100):** тренувати **single-cell `hepa`-only M4 v3** (суворо без `mtubes`/`tcell`!) і перевірити бленд із `M5 hepa` для 9-бального бонусу.
4. Якщо M4 v3 входить у фінальний ансамбль — прогнати ще `seed=43, 44` (або 5-fold inference ensemble) і вирішити з користувачем питання ліцензії `multimolecule` (**AGPL-3.0**).

### Крок 2 (00:30–03:00) — Інтерфейс ансамблю в `src/predict.py` (дедлайн 03:00!)
- Додати в `src/predict.py` підтримку бленду `M0 + M4 v3` (з чітким fallback на чистий M0, якщо немає GPU/torch, або з інференсом 5 фолдів `model.pt` із Drive/локальної теки) і перевірити побайтову відтворюваність (`--self-test` + `src/validate_submission.py --replay`).
- Перевірити останні коміти Heorhii в `origin/main` (`git fetch origin && git log HEAD..origin/main --oneline`) — можливо він влиє `M2` (1D-CNN) або `M3`.

### Крок 3 (04:00–05:30) — Freeze & фінальний вибір ансамблю
- Після **04:00** нових архітектур не починаємо.
- Фінальний ансамбль обирається **тільки по OOF** (обидва протоколи: `cluster` + `family`), злиття у шкалі `log2`, спільний масштаб калібровки **`s = 0.20`** (не перепідбирати сіткою!).

### Крок 4 (05:30–09:00) — Обов'язкові делівербли (ЗАРАЗ ГОЛОВНА ДІРА!)
1. **Презентація (5 хв) — зроблено 0%!**
   - Створити структуру та графіки в `harness/presentation/`:
     - Архітектура ансамблю (`GBDT + ViennaRNA + RNA-FM v2/v3`),
     - Чесна валідація на обох протоколах (`cluster` 36.5–38.3 vs `family` 19.1–20.8) і чому розрив не є багом,
     - Біологічні SAR-дескриптори (`sar_itaf_c_run_3p_minus_5p`, `sar_ent_k3`, `sar_at_skew_3p`, `sar_itaf_eif4g_a_mid`, тропність Picornaviridae vs Flaviviridae з `harness/biology/01-heorhii-ires-type-tropism.md`),
     - Чесні обмеження з `harness/presentation/limitations.md` (15 балів презентації!),
     - Бонусний спеціаліст `hepa` (`M5`, +3.65 / +2.96 з 9).
2. **`README.md` як документ відтворюваності:**
   - Зараз там ще шаблон організаторів! Замінити на інструкцію: середовище (`environment.yml`), фіксований сід, як запустити `src/predict.py` і `src/bonus.py --cell hepa` на довільному CSV, звідки беруться ваги + їх SHA-256, таблиця результатів на обох протоколах.
3. **Залогувати M4 v2/v3 і SAR-гілку в `harness/ml/02-experiment-log.md`.**

### Крок 5 (09:00–11:00) — Буфер, фінальний коміт до 11:00, інференс на бенчмарку
- Перевірити `git status` (не комітити `pyproject.toml`, не чіпати `Data/`, `Task/`, `Submission/`).
- Запушити фінальний код у `origin main` **до 11:00 EET**.
- Отримати бенчмарк CSV від організаторів → прогнати `src/predict.py` і `src/bonus.py predict --cell hepa` → перевірити `src/validate_submission.py --replay` → здати!
