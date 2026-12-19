# work/review — заміри з ревʼю 20.12 ~02:00

Скрипти лише читають `artifacts/oof_*.npy` і скорять їх `src/scoring.py`.
Нічого не тренують і нічого не перезаписують. Висновки:
[`harness/ml/08-bohdan-seed-ensemble-and-m2-blend.md`](../../harness/ml/08-bohdan-seed-ensemble-and-m2-blend.md).

```bash
python3 work/review/score_oof.py artifacts/oof_best.npy   # скоринг довільних матриць
python3 work/review/exp1.py   # усереднення по сідах (log2 проти рангів)
python3 work/review/exp2.py   # гепа-голова в mtubes/tcell; shared+residual
python3 work/review/exp4.py   # M2 окремо і бленд у всі три голови
python3 work/review/exp5.py   # M2 тільки в mtubes/tcell; тришляховий бленд із S4
python3 work/review/exp6.py   # парне порівняння по сідах + дрібна сітка w
python3 work/review/exp7.py   # гілки з NaN, підставлені з A
python3 work/review/exp8.py   # стикування з variantG
```
