# Codex, Colab MCP і перевірка CSV

Усі приклади в тесті вигадані. Скрипт перевіряє заголовки, кількість і порядок рядків,
збіг GUID і послідовностей, а також відхиляє нулі, від’ємні числа, нескінченність,
NaN, порожні й текстові значення.

## Локальний запуск

З кореня репозиторію запустіть команду нижче. Достатньо Python 3.10 або новішого.

```sh
PYTHONPATH=src python3 -m winomics.smoke --csv-smoke work/colab/result.json
```

Очікуваний звіт має `status: passed`, два коректні рядки й перелік відхилених
прикладів. У звіті також є версія Python і SHA-256 файлу скрипта.

## Запуск у Colab

1. Відкрийте [ноутбук](../../work/colab/smoke.ipynb) у Colab і виберіть CPU.
2. Запустіть першу комірку коду й завантажте [smoke.py](../../src/winomics/smoke.py) з того самого checkout.
3. Запустіть другу комірку коду й збережіть завантажений `result.json`.
4. Перевірте залишок у панелі ресурсів і після збереження звіту завершіть свою тестову сесію через меню середовища виконання.

19.12.2026 перевірку виконано на хмарному Colab CPU з Python 3.13.18. Звіт
підтвердив два коректні рядки й 12 відхилених прикладів. SHA-256 скрипта
збігся з локальною копією. Звіт цього запуску збережено в `work/colab/cloud-result.json`.

## Запуск через Colab MCP у Codex

Використовуємо [офіційний локальний Colab MCP від Google](https://github.com/googlecolab/colab-mcp).
Він під'єднується до Colab у браузері та використовує Google-акаунт, відкритий у цьому профілі.

1. На комп'ютері, де відкрито Colab, встановіть [uv](https://docs.astral.sh/uv/getting-started/installation/)
   і зареєструйте MCP в локальній конфігурації Codex. Якщо сервер `colab` вже налаштовано,
   перевірте його через `codex mcp get colab`.

   ```sh
   colab_mcp_ref='git+https://github.com/googlecolab/colab-mcp@b9ab3899e0f1fa493390b1fd6d54aa2e464ecdf1'
   codex mcp add colab -- "$(command -v uvx)" "$colab_mcp_ref"
   codex mcp get colab
   ```

2. Відкрийте новий сеанс Codex після реєстрації. Викличте `open_colab_browser_connection`.
   Сервер відкриє тимчасовий блокнот у браузері. Перевірте Google-акаунт і дозвольте
   Colab доступ до локального MCP, якщо Chrome покаже запит. Успішне підключення
   повертає `true`. Якщо список інструментів усе ще показує лише команду
   підключення, оновіть його в тому самому сеансі Codex.
3. Згенеруйте вміст комірки з файлу саме цього checkout. Код запускає той самий
   `--csv-smoke` на вигаданих даних і друкує JSON.

   ```sh
   python3 - <<'PY'
   import base64
   from pathlib import Path

   payload = base64.b64encode(Path("src/winomics/smoke.py").read_bytes()).decode()
   print(f"""import base64, subprocess, sys
   from pathlib import Path
   from tempfile import TemporaryDirectory

   with TemporaryDirectory(prefix="winomics-mcp-") as folder:
       script = Path(folder) / "smoke.py"
       script.write_bytes(base64.b64decode({payload!r}))
       result = subprocess.run(
           [sys.executable, str(script), "--csv-smoke", str(Path(folder) / "result.json")],
           capture_output=True,
           text=True,
           check=True,
       )
       print(result.stdout, end="")
   """)
   PY
   ```

4. Передайте згенерований код у `add_code_cell` із `language: python` та `cellIndex: 0`.
   Запустіть `run_code_cell` із `cellId`, яке повернулося як `newCellId`.
   Очікуваний результат — `status: passed`, два коректні рядки та 12 відхилених
   випадків. Збережіть JSON із виводу в `work/colab/mcp-result.json` і звірте
   `source_sha256` із локальним `shasum -a 256 src/winomics/smoke.py`.
5. Завершіть тестову CPU-сесію в меню Colab після збереження звіту.

19.12.2026 запуск через Colab MCP із Codex 0.179.0 повернув `passed` на Python
3.13.18. SHA-256 збігся з локальним файлом. Звіт збережено в `work/colab/mcp-result.json`.

## Який прискорювач брати під які задачі

Перевірка нижче робилась на **T4**, бо це найдешевший спосіб довести, що CUDA взагалі
працює. Це не рекомендація завжди брати T4 і не суперечність із планом щодо A100 — вибір
залежить від задачі:

| Задача | Прискорювач | Чому |
|---|---|---|
| Екстракція frozen-ембедингів (M-C) | **T4** | один forward pass, <5 GPU-хвилин на 1686 послідовностей |
| CNN з нуля на 1686 послідовностях (M-B) | **T4 або L4** | епоха ~2–5 хв на T4; A100 тут марнотратство |
| Претренування на ~21 тис. оліго (M-E) | **L4 або A100** | єдина задача, де більша карта реально скорочує годинник |

`[дослідження]` Burn rate за сторонніми даними: T4 ≈ 1.19 units/год, L4 ≈ 1.71,
A100-40GB ≈ 5.40. Google свої ставки офіційно не публікує — звіряйтеся з панеллю ресурсів.
Практичний наслідок: **A100 під M-C означає заплатити вп'ятеро за ту саму п'ятихвилинну
задачу**. Беріть A100 тільки під M-E, і тільки якщо M-C уже показала, що представлення
взагалі допомагає.

Окремо: T4 — це Turing, там є fp16 tensor cores, але **немає bf16 і немає FlashAttention-2**,
тож fp16 потребує loss scaler і схильніший до NaN, ніж bf16 на L4/A100. Якщо тренування на
T4 дає NaN — це перша підозра, а не баг моделі.

## Як вибрати й перевірити GPU через MCP

1. Викличте `open_colab_browser_connection`. У тимчасовому блокноті, який він відкрив, виберіть **Runtime → Change runtime type → Hardware accelerator** і прискорювач за таблицею вище (для цієї перевірки — **T4 GPU**). Підтвердьте зміну, якщо Colab попередить про завершення поточної сесії, і натисніть **Save**. Якщо T4 недоступна, оберіть доступну GPU. Перелік залежить від ресурсів Colab. [Обмеження ресурсів Colab](https://research.google.com/colaboratory/faq.html#resource-limits)
2. Додайте наведену нижче комірку через `add_code_cell` і запустіть її через `run_code_cell`. Вона виконує скалярний добуток на CUDA і друкує назву GPU та результат.

   ```python
   import json
   import sys
   import torch

   assert torch.cuda.is_available(), "Colab did not allocate a CUDA GPU"
   left = torch.tensor([1, 2, 3], device="cuda", dtype=torch.float32)
   right = torch.tensor([4, 5, 6], device="cuda", dtype=torch.float32)
   dot = torch.dot(left, right).item()
   assert dot == 32.0, dot
   print(json.dumps({
       "status": "passed",
       "device": str(left.device),
       "gpu": torch.cuda.get_device_name(left.device),
       "cuda": torch.version.cuda,
       "python": sys.version.split()[0],
       "torch": torch.__version__,
       "dot": dot,
   }))
   ```

3. Успішний запуск повертає `passed`, пристрій `cuda:0` і `dot: 32.0`. Збережіть звіт і завершіть тестову GPU-сесію через **Runtime → Disconnect and delete runtime**. Підтвердьте завершення в діалозі. Після цього Colab запропонує під'єднатися знову.

19.12.2026 код із цієї комірки пройшов перевірку через Codex і Colab MCP на
**Tesla T4** з CUDA 13.0. Локальна копія звіту цього запуску записана в
`work/colab/mcp-gpu-result.json`.

## Як доручити перевірку агенту

Відкрийте репозиторій у Codex на тому самому комп'ютері, де ви ввійшли в Colab.
Під час підключення перевірте профіль браузера, бо саме з його Google-акаунта
Colab бере доступні ресурси. У новому сеансі Codex можна дати агенту такий запит.

> Прочитай `harness/team/codex-colab.md` і запусти синтетичний CSV-тест через Colab
> MCP на CPU. Збережи JSON, звір SHA-256 скрипта з локальним файлом і повідом результат.

Якщо підключення повертає `false`, перевірте, чи відкрився тимчасовий блокнот у
потрібному профілі і чи Chrome очікує дозволу на локальне підключення. Після цього
повторіть `open_colab_browser_connection` у тому самому сеансі Codex.

## Передача роботи між агентами

1. Агент, який змінює перевірку, запускає її локально й передає команду, результат і Git commit. Якщо зміни ще не закомічені, версію скрипта ідентифікує `source_sha256` зі звіту.
2. Агент із доступом до Colab повторює перевірку з тим самим файлом, звіряє `source_sha256` і додає звіт до передачі роботи.
3. У передачі вкажіть середовище (`local`, `Colab CPU` або `Colab MCP CPU`), статус і місце, де лежить звіт. Якщо запуск упав, додайте текст помилки з комірки, термінала або відповіді MCP.

Звіти в `work/colab/*.json` залишаються локальними. Для передачі прикріпіть JSON
до повідомлення команді або збережіть його в погодженій спільній папці.

## Перевірка A100 та облік компʼюту

`torch.dot` вище доводить, що CUDA працює. Він не відповідає на питання, заради яких
ми взагалі обговорюємо компʼют: яку картку виділили, скільки памʼяті реально доступно,
чи не дросельований інстанс, чи збереться тут ViennaRNA і чи влізе енкодер на 1024
позиції. На це відповідає [`gpu_probe.py`](../../src/winomics/gpu_probe.py).

### Локальний запуск, щоб мати базу для порівняння

```sh
PYTHONPATH=src python3 -m winomics.gpu_probe --json work/colab/gpu-local.json
```

Без torch він коректно деградує: повідомляє `status: no_torch` і все одно міряє
ViennaRNA. 19.12.2026 локально на 8 ядрах: згортання при медіанній довжині 3.19 с,
проєкція повного проходу 11.2 хв проти реальних 14 хв виміряних раніше. Тобто
проєкція відкалібрована і їй можна вірити на чужій машині.

### Запуск через Colab MCP

1. Виберіть прискорювач **за таблицею «Який прискорювач брати під які задачі»** вище,
   а не A100 за замовчуванням. Сама перевірка триває 2–5 хвилин, тож за тамтешніми
   ставками коштує від 0.05 CU на T4 до 0.45 CU на A100 — її варто прогнати **окремо на
   кожному типі картки, яким ми збираємось користуватись**, і саме так підтвердити або
   виправити ті ставки, бо вони взяті зі сторонніх джерел.
   Якщо обраної картки не дають, візьміть доступну і **запишіть у звіт, що саме**.
2. **Перед запуском** відкрийте панель ресурсів і запишіть залишок компʼют-юнітів,
   а також який Google-акаунт відкритий у профілі браузера. Бюджет розділений на два
   акаунти, і з коду не видно, з якого списується.
3. Згенеруйте вміст комірки тим самим способом, що й для `smoke.py`:

   ```sh
   python3 - <<'PY'
   import base64
   from pathlib import Path

   payload = base64.b64encode(Path("src/winomics/gpu_probe.py").read_bytes()).decode()
   print(f"""import base64, subprocess, sys
   from pathlib import Path
   from tempfile import TemporaryDirectory

   with TemporaryDirectory(prefix="winomics-gpu-") as folder:
       script = Path(folder) / "gpu_probe.py"
       script.write_bytes(base64.b64decode({payload!r}))
       result = subprocess.run(
           [sys.executable, str(script), "--account", "ЗАПОВНІТЬ",
            "--cu-before", "ЗАПОВНІТЬ"],
           capture_output=True,
           text=True,
       )
       print(result.stdout, end="")
       print(result.stderr, end="", file=sys.stderr)
   """)
   PY
   ```

4. Запустіть комірку, **знову подивіться залишок** і допишіть `--cu-after` у звіт
   вручну або перезапустіть комірку з обома значеннями.
5. Збережіть JSON у `work/colab/gpu-a100-result.json`, звірте `source_sha256` з
   `shasum -a 256 src/winomics/gpu_probe.py` і завершіть сесію через
   **Runtime → Disconnect and delete runtime**.

### Як читати результат

| Поле | Що воно вирішує |
| --- | --- |
| `compute_capability` | 7.5 — це T4, 8.0 — A100, 8.9 — L4. Надійніше за назву. |
| `bf16_supported` | На T4 його немає. Без bf16 донавчання великого енкодера значно дорожче. |
| `throughput.bf16.tflops` | Різко нижче класу картки означає дросельований інстанс. Порівнюйте між запусками. |
| `memory.usable_gib` | Скільки памʼяті реально наше, а не номінал. Контекст CUDA і процеси Colab беруть свою частку. |
| `encoder_cost.projected_gib_full_depth_batch1` | Чи влізе RiNALMo-giga на 33 шари при 1024 позиціях. Це і є відповідь про найважчу гілку. |
| `encoder_cost.per_sample_gib` | Який розмір батча ми можемо собі дозволити. |
| `vienna.importable` | Colab має новіший Python, ніж ми закріпили. Якщо тут `false`, уся структурна частина ознак на Colab не поїде. |
| `vienna.projected_full_pass_minutes` | Близько 14 хв означає, що структурний прохід тут по кишені. |
| `budget.cu_spent` | Ставка CU за цю конфігурацію. Без неї планувати гілки неможливо. |

`budget.cu_spent` з цього запуску — єдиний спосіб перевірити ставки з таблиці вище,
які позначені як `[дослідження]` і офіційно Google не публікуються. Якщо виміряне
розійдеться зі сторонніми числами, виправляйте таблицю за виміряним: від неї залежить,
які гілки влазять у 1200 CU.
