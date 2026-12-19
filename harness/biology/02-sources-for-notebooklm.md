# Біологічні теми проєкту + джерела для NotebookLM

Дві частини:

1. **Карта тем** — що саме з біології ми використовуємо, де це в репо, навіщо.
2. **Джерела** — посилання на статті (повний текст на PMC там, де він є, інакше DOI),
   згруповані за тими самими темами. Внизу — плоский список URL, щоб закинути в
   NotebookLM одним заходом («Додати джерела → Інтернет / посилання»).

Метадані статей отримані з **PubMed**; кожне джерело подане з DOI-посиланням.
Усе нижче — літературний контекст, а не перевірені нами твердження: наші власні заміри
живуть у [`01-heorhii-ires-type-tropism.md`](01-heorhii-ires-type-tropism.md) та
[`../ml/02-experiment-log.md`](../ml/02-experiment-log.md).

---

## Частина 1. Карта тем

| # | Тема | Де в репо / для чого | Що з неї треба на слайд |
|---|------|----------------------|--------------------------|
| 1 | **Механізм IRES, кеп-незалежна ініціація** | `harness/common/01-case-brief.md` §«Що таке IRES» | Чому це не мотив, а структура; чому BLAST тут не працює |
| 2 | **Класи IRES (пікорнавірусні I–IV, HCV-подібні III, дицистровірусні IGR, клітинні)** | обґрунтування окремих «голів» на тип клітин; `01-heorhii-ires-type-tropism.md` §2 | Єдиної структурної моделі немає → один регресор на всі класи приречений |
| 3 | **ITAF (PCBP1/2, PTBP1, La/SSB, hnRNP A1, DAP5)** | мотиви в `src/features.py` (`ptb_*`, `pcbp_CCCrep`, `polyU_*`, `pyrimidine_tract_*`) | Механістичне пояснення, чому C/U-багаті k-mer’и — топ-ознаки |
| 4 | **Тканинна специфічність IRES і тропізм** | блок 4 (21 бал); `01-heorhii-ires-type-tropism.md` | Антикореляція hepa vs mtubes/tcell — це контраст класів IRES, а не «аномалія даних» |
| 5 | **HCV-подібні IRES і печінка, miR-122** | гіпотеза, чому Flaviviridae активні лише в гепатоцитах | Літературно підтверджений печінковий тропізм HCV-подібних елементів |
| 6 | **Поліовірусний IRES як референс (PV IRES)** | знаменник усіх `rel_*`; `Enterovirus C` = рід поліовірусу | Нормалізація на PV IRES + його власна сила по типах клітин = частина «антикореляції» |
| 7 | **circRNA і трансляція через IRES** | бізнес-контекст Yuria-Pharm; «лінійний репортер ≠ circRNA» в `limitations.md` | Чому задача взагалі має сенс: circRNA не має кепа |
| 8 | **MPRA: як міряли таргет** | `Data/WinOmicsHack_YP_IRES_train.tsv`, `R_lo = 0.1247` | Реплікаційна стеля; чому блок 3 майже недосяжний |
| 9 | **Артефакти біцистронних репортерів (криптичні промотори, сплайсинг)** | `01-case-brief.md`, таблиця питань до організаторів | «94% IRES-подібних елементів перекриваються з ними» — чесність на слайді |
| 10 | **Вторинна структура РНК, MFE, ансамбль, доступність** | `src/features.py` → `structure_features` (ViennaRNA: MFE, EFE, `punp_*`, `ensemble_defect`) | Чим ми намагаємося зловити структуру без 3D |
| 11 | **m6A і кеп-незалежна трансляція** | мотив `drach_m6a` у `MOTIFS` | Альтернативний механізм, який теж дає «IRES-подібну» активність |
| 12 | **Бази IRES / РНК-родин (IRESite, Rfam)** | warm-up, претренування `p_active`, `cmscan` у планах | Звідки брати позитиви й класові ознаки |
| 13 | **Обчислювальні предиктори IRES (IRESpy, DeepCIP, DeepIRES, IRESfinder)** | `harness/ml/01-architecture-research.md`, мотиви взяті з їхніх feature-аналізів | Наш бенчмарк проти стану галузі; звідки взялися poly-U / CU-мотиви |
| 14 | **Біологія трьох типів клітин (міотуби, CD8+ T, гепатоцити)** | `Extension datasets/extension_rnaseq/` | Опційний дескриптор типу клітин; чесне «три точки — це не датасет» |

**Що літературою не закривається** (говоримо це вголос): немає жодного опублікованого MPRA
саме для міотубів, CD8+ T-клітин і гепатоцитів; немає клітинно-специфічної моделі IRES;
калібрування блоку 4 брати нізвідки, окрім самих цих даних.

---

## Частина 2. Джерела за темами

### 1–2. Механізм і класи IRES

- Lozano et al., 2018, *Open Biol* — **Deconstructing internal ribosome entry site elements: an update of structural motifs and functional divergences** — [PMC6282068](https://pmc.ncbi.nlm.nih.gov/articles/PMC6282068/) · [DOI](https://doi.org/10.1098/rsob.180155)
  *Найкращий оглядовий вхід: IRES як набір коротких модулів, а не один мотив.*
- Marques et al., 2022, *Biomedicines* — **IRES-Mediated Translation and Its Potential for Novel mRNA-Based Therapy Development** — [PMC9405587](https://pmc.ncbi.nlm.nih.gov/articles/PMC9405587/) · [DOI](https://doi.org/10.3390/biomedicines10081865)
- Johnson et al., 2017, *Phil Trans R Soc B* — **Dynamics of IRES-mediated translation** — [PMC5311923](https://pmc.ncbi.nlm.nih.gov/articles/PMC5311923/) · [DOI](https://doi.org/10.1098/rstb.2016.0177)
  *CrPV IGR і HCV як два найпростіші класи; крио-ЕМ.*
- Abaeva et al., 2020, *Cell Rep* — **The Halastavi árva Virus IGR IRES Promotes Translation by the Simplest Possible Initiation Mechanism** — [PMC7934607](https://pmc.ncbi.nlm.nih.gov/articles/PMC7934607/) · [DOI](https://doi.org/10.1016/j.celrep.2020.108476)
- Khawaja et al., 2015, *WIREs RNA* — **Understanding the potential of HCV IRES domains to modulate translation initiation** — [PMC4361049](https://pmc.ncbi.nlm.nih.gov/articles/PMC4361049/) · [DOI](https://doi.org/10.1002/wrna.1268)
- Kieft et al., 2001, *RNA* — **Mechanism of ribosome recruitment by hepatitis C IRES RNA** — [PMC1370078](https://pmc.ncbi.nlm.nih.gov/articles/PMC1370078/) · [DOI](https://doi.org/10.1017/s1355838201001790)
- Fernandes et al., 2025, *Adv Exp Med Biol* — **The Internal Ribosome Entry Site in Circular RNAs** — [DOI](https://doi.org/10.1007/978-981-96-9428-0_9)

### 3. ITAF — білки-помічники

- Godet et al., 2019, *IJMS* — **IRES Trans-Acting Factors, Key Actors of the Stress Response** — [PMC6412753](https://pmc.ncbi.nlm.nih.gov/articles/PMC6412753/) · [DOI](https://doi.org/10.3390/ijms20040924)
  *Оглядова таблиця ITAF — найкорисніше одиничне джерело по темі.*
- Andreev et al., 2022, *IJMS* — **Elusive Trans-Acting Factors Which Operate with Type I (Poliovirus-like) IRES Elements** — [PMC9778869](https://pmc.ncbi.nlm.nih.gov/articles/PMC9778869/) · [DOI](https://doi.org/10.3390/ijms232415497)
  *Прямо про тип I, тобто про 42% нашого трену.*
- Bellucci et al., 2025, *PNAS* — **ITAF45 is a pervasive trans-acting factor for picornavirus Type II IRES elements** — [PMC12377779](https://pmc.ncbi.nlm.nih.gov/articles/PMC12377779/) · [DOI](https://doi.org/10.1073/pnas.2506281122)
- Beckham et al., 2020, *NAR* — **Structure of the PCBP2/stem-loop IV complex underlying translation initiation mediated by the poliovirus type I IRES** — [PMC7641305](https://pmc.ncbi.nlm.nih.gov/articles/PMC7641305/) · [DOI](https://doi.org/10.1093/nar/gkaa519)
  *Механізм під наші `pcbp_CCCrep` / poly-C ознаки.*
- Walter et al., 2002, *J Virol* — **Distinct poly(rC) binding protein KH domain determinants for poliovirus translation initiation and viral RNA replication** — [PMC136902](https://pmc.ncbi.nlm.nih.gov/articles/PMC136902/) · [DOI](https://doi.org/10.1128/jvi.76.23.12008-12022.2002)
- Dorn et al., 2023, *Nat Commun* — **Integrative solution structure of PTBP1–IRES complex** — [PMC10576089](https://pmc.ncbi.nlm.nih.gov/articles/PMC10576089/) · [DOI](https://doi.org/10.1038/s41467-023-42012-z)
  *Під мотиви `ptb_TCTT`, `ptb_CTCTCT`, `ptb_YTCTY`.*
- Clerte & Hall, 2009, *Biochemistry* — **The domains of polypyrimidine tract binding protein have distinct RNA structural preferences** — [PMC2766422](https://pmc.ncbi.nlm.nih.gov/articles/PMC2766422/) · [DOI](https://doi.org/10.1021/bi8016872)
- Abedeera et al., 2023, *Viruses* — **The Repurposing of Cellular Proteins during Enterovirus A71 Infection** — [PMC10821071](https://pmc.ncbi.nlm.nih.gov/articles/PMC10821071/) · [DOI](https://doi.org/10.3390/v16010075)
- Kung et al., 2017, *NAR* — **Control of the negative IRES trans-acting factor KHSRP by ubiquitination** — [PMC5224474](https://pmc.ncbi.nlm.nih.gov/articles/PMC5224474/) · [DOI](https://doi.org/10.1093/nar/gkw1042)
- Hantelys et al., 2019, *eLife* — **Vasohibin1, a new cardiomyocyte IRES trans-acting factor that regulates translation in early hypoxia** — [PMC6946400](https://pmc.ncbi.nlm.nih.gov/articles/PMC6946400/) · [DOI](https://doi.org/10.7554/eLife.50094)
  *Приклад тканинно-специфічного ITAF — найближче до нашого блоку 4.*

### 4–6. Тропізм, печінка, miR-122, PV-референс

- Niepmann & Gerresheim, 2020, *IJMS* — **Hepatitis C Virus Translation Regulation** — [PMC7178104](https://pmc.ncbi.nlm.nih.gov/articles/PMC7178104/) · [DOI](https://doi.org/10.3390/ijms21072328)
- Henke et al., 2008, *EMBO J* — **microRNA-122 stimulates translation of hepatitis C virus RNA** — [PMC2586803](https://pmc.ncbi.nlm.nih.gov/articles/PMC2586803/) · [DOI](https://doi.org/10.1038/emboj.2008.244)
  *Найпряміше джерело «чому HCV-подібне працює в гепатоцитах».*
- Kunden et al., 2020, *IJMS* — **The Role of the Liver-Specific microRNA miR-122 in the HCV Replication Cycle** — [PMC7460827](https://pmc.ncbi.nlm.nih.gov/articles/PMC7460827/) · [DOI](https://doi.org/10.3390/ijms21165677)
- Panigrahi et al., 2022, *Pathogens* — **MicroRNA-122 Regulation of HCV Infections: Insights from Studies of miR-122-Independent Replication** — [PMC9504723](https://pmc.ncbi.nlm.nih.gov/articles/PMC9504723/) · [DOI](https://doi.org/10.3390/pathogens11091005)
- Fukuhara & Matsuura, 2018, *Uirusu* — **Hepatic tropism of hepatitis C virus infection** — [DOI](https://doi.org/10.2222/jsv.68.63)
- Hellen & Pestova, 1999, *J Viral Hepat* — **Translation of hepatitis C virus RNA** — [DOI](https://doi.org/10.1046/j.1365-2893.1999.00150.x)

### 7. circRNA і трансляція

- Chen et al., 2021, *Mol Cell* — **Structured elements drive extensive circular RNA translation** — [PMC8567535](https://pmc.ncbi.nlm.nih.gov/articles/PMC8567535/) · [DOI](https://doi.org/10.1016/j.molcel.2021.07.042)
  *Ключова: «IRES-подібні» короткі структурні елементи в circRNA.*
- Fan et al., 2022, *Nat Commun* — **Pervasive translation of circular RNAs driven by short IRES-like elements** — [PMC9242994](https://pmc.ncbi.nlm.nih.gov/articles/PMC9242994/) · [DOI](https://doi.org/10.1038/s41467-022-31327-y)
- Wesselhoeft et al., 2018, *Nat Commun* — **Engineering circular RNA for potent and stable translation in eukaryotic cells** — [PMC6035260](https://pmc.ncbi.nlm.nih.gov/articles/PMC6035260/) · [DOI](https://doi.org/10.1038/s41467-018-05096-6)
  *Прикладна рамка: саме цього хоче Yuria-Pharm.*
- Chen et al., 2023, *Nat Biotechnol* — **Engineering circular RNA for enhanced protein production** — [PMC9931579](https://pmc.ncbi.nlm.nih.gov/articles/PMC9931579/) · [DOI](https://doi.org/10.1038/s41587-022-01393-0)
- Du et al., 2025, *Nat Biomed Eng* — **Efficient circular RNA synthesis for potent rolling circle translation** — [PMC12270912](https://pmc.ncbi.nlm.nih.gov/articles/PMC12270912/) · [DOI](https://doi.org/10.1038/s41551-024-01306-3)
- Margvelani et al., 2025, *NAR* — **Translation of circular RNAs** — [PMC11724312](https://pmc.ncbi.nlm.nih.gov/articles/PMC11724312/) · [DOI](https://doi.org/10.1093/nar/gkae1167)
- Prats et al., 2020, *IJMS* — **Circular RNA, the Key for Translation** — [PMC7697609](https://pmc.ncbi.nlm.nih.gov/articles/PMC7697609/) · [DOI](https://doi.org/10.3390/ijms21228591)
- Yu et al., 2025, *Theranostics* — **Optimized circular RNA vaccines for superior cancer immunotherapy** — [PMC11729565](https://pmc.ncbi.nlm.nih.gov/articles/PMC11729565/) · [DOI](https://doi.org/10.7150/thno.104698)

### 8–9. MPRA і артефакти біцистронних репортерів

- Weingarten-Gabbay et al., 2016, *Science* — **Systematic discovery of cap-independent translation sequences in human and viral genomes** — [DOI](https://doi.org/10.1126/science.aad4939)
  *Опорний MPRA по IRES: ~55 000 елементів, біцистронний репортер. Головне джерело для розділу «як міряли».*
- Weingarten-Gabbay & Segal, 2016, *RNA Biol* — **Toward a systematic understanding of translational regulatory elements in human and viruses** — [PMC5056782](https://pmc.ncbi.nlm.nih.gov/articles/PMC5056782/) · [DOI](https://doi.org/10.1080/15476286.2016.1212802)
- Unti & Kieft, 2024, *RNA* — **A circular split nanoluciferase reporter for validating and screening putative IRES elements** — [PMC11482608](https://pmc.ncbi.nlm.nih.gov/articles/PMC11482608/) · [DOI](https://doi.org/10.1261/rna.080008.124)
  *Прямо про те, як відсіювати криптичні промотори й сплайсинг.*
- Gordon et al., 2020, *Nat Protoc* — **lentiMPRA and MPRAflow for high-throughput functional characterization of gene regulatory elements** — [PMC7550205](https://pmc.ncbi.nlm.nih.gov/articles/PMC7550205/) · [DOI](https://doi.org/10.1038/s41596-020-0333-5)
  *Методологія MPRA: нормалізація, баркоди, реплікація — те, з чого випливає наша стеля.*

### 10. Вторинна структура РНК і ViennaRNA

- Bernhart & Hofacker, 2011, *Methods Mol Biol* — **RNA structure prediction** — [DOI](https://doi.org/10.1007/978-1-61779-176-5_19)
- Yao et al., 2023, *Algorithms Mol Biol* — **Mono-valent salt corrections for RNA secondary structures in the ViennaRNA package** — [PMC10386259](https://pmc.ncbi.nlm.nih.gov/articles/PMC10386259/) · [DOI](https://doi.org/10.1186/s13015-023-00236-0)
- Varenyk et al., 2024, *Methods Mol Biol* — **Modified Nucleotides and RNA Structure Prediction** — [DOI](https://doi.org/10.1007/978-1-0716-3519-3_8)
- Bernhart & Hofacker, 2025, *Adv Exp Med Biol* — **Prediction of Circular RNA Secondary Structures and Their Targets** — [DOI](https://doi.org/10.1007/978-981-96-9428-0_5)
  *Важливо: передбачення структури для кільцевої РНК ≠ для лінійної.*
- Документація ViennaRNA (не PubMed): <https://www.tbi.univie.ac.at/RNA/>

### 11. m6A і кеп-незалежна трансляція

- Meyer et al., 2015, *Cell* — **5′ UTR m6A Promotes Cap-Independent Translation** — [PMC4695625](https://pmc.ncbi.nlm.nih.gov/articles/PMC4695625/) · [DOI](https://doi.org/10.1016/j.cell.2015.10.012)
  *Обґрунтування мотиву `drach_m6a` у наших ознаках.*
- Chang et al., 2020, *Cancer Cell* — **YTHDF3 Induces the Translation of m6A-Enriched Gene Transcripts** — [PMC7738369](https://pmc.ncbi.nlm.nih.gov/articles/PMC7738369/) · [DOI](https://doi.org/10.1016/j.ccell.2020.10.004)

### 12. Бази даних

- Mokrejš et al., 2010, *NAR* — **IRESite — a tool for the examination of viral and cellular internal ribosome entry sites** — [PMC2808886](https://pmc.ncbi.nlm.nih.gov/articles/PMC2808886/) · [DOI](https://doi.org/10.1093/nar/gkp981)
- Ontiveros et al., 2024/2025 — **Rfam 15: RNA families database in 2025** — [DOI](https://doi.org/10.1101/2024.09.23.614430) (препринт) · журнальна версія: [DOI](https://doi.org/10.1093/nar/gkae1023)
- Сайти (не PubMed): <https://rfam.org> · <http://www.iresite.org>

### 13. Обчислювальні предиктори IRES

- Gritsenko et al., 2017, *PLoS Comput Biol* — **Sequence features of viral and human IRES predictive of their activity** — [PMC5630158](https://pmc.ncbi.nlm.nih.gov/articles/PMC5630158/) · [DOI](https://doi.org/10.1371/journal.pcbi.1005734)
  *Найближче до нашої постановки: ознаки послідовності → кількісна активність із MPRA.*
- Zhao et al., 2024, *Brief Bioinform* — **DeepIRES: a hybrid deep learning model for accurate identification of IRES in cellular and viral mRNAs** — [PMC11375421](https://pmc.ncbi.nlm.nih.gov/articles/PMC11375421/) · [DOI](https://doi.org/10.1093/bib/bbae439)
- Zhou et al., 2023, *Comput Biol Med* — **DeepCIP: a multimodal deep learning method for the prediction of IRES of circRNAs** — [DOI](https://doi.org/10.1016/j.compbiomed.2023.107288)
- Song et al., 2026, *BMC Bioinformatics* — **DB-IRES: a deep learning model based on ensemble learning for predicting IRES** — [PMC13670741](https://pmc.ncbi.nlm.nih.gov/articles/PMC13670741/) · [DOI](https://doi.org/10.1186/s12859-026-06551-8)
- Shen et al., 2026, *Comput Biol Chem* — **IRESGet: a transformer framework-based model to predict IRES** — [DOI](https://doi.org/10.1016/j.compbiolchem.2026.109232)
  *Бенчмаркується проти DeepCIP і IRESfinder; корисно для слайда «стан галузі».*

### 14. Контекст типів клітин

Прямих джерел «IRES у міотубах / CD8+ T / гепатоцитах» немає — це і є наш розрив.
Найближче, що є:

- Hantelys et al., 2019, *eLife* (див. тему 3) — тканинно-специфічний ITAF у кардіоміоцитах.
- Ozkurede et al., 2019, *J Mol Endocrinol* — **Cap-independent mRNA translation is upregulated in long-lived endocrine mutant mice** — [PMC6691957](https://pmc.ncbi.nlm.nih.gov/articles/PMC6691957/) · [DOI](https://doi.org/10.1530/JME-19-0021)
- Першоджерела наших RNA-seq-профілів (GEO, не PubMed):
  <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81965> (міотуби),
  <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE146023> (гепатоцити),
  <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE245739> (CD8+ T).

---

## Частина 3. Плоский список URL для NotebookLM

Копіювати блоком у «Додати джерела». Де є PMC — дано PMC (повний текст), інакше DOI.

```
https://pmc.ncbi.nlm.nih.gov/articles/PMC6282068/
https://pmc.ncbi.nlm.nih.gov/articles/PMC9405587/
https://pmc.ncbi.nlm.nih.gov/articles/PMC5311923/
https://pmc.ncbi.nlm.nih.gov/articles/PMC7934607/
https://pmc.ncbi.nlm.nih.gov/articles/PMC4361049/
https://pmc.ncbi.nlm.nih.gov/articles/PMC1370078/
https://doi.org/10.1007/978-981-96-9428-0_9
https://pmc.ncbi.nlm.nih.gov/articles/PMC6412753/
https://pmc.ncbi.nlm.nih.gov/articles/PMC9778869/
https://pmc.ncbi.nlm.nih.gov/articles/PMC12377779/
https://pmc.ncbi.nlm.nih.gov/articles/PMC7641305/
https://pmc.ncbi.nlm.nih.gov/articles/PMC136902/
https://pmc.ncbi.nlm.nih.gov/articles/PMC10576089/
https://pmc.ncbi.nlm.nih.gov/articles/PMC2766422/
https://pmc.ncbi.nlm.nih.gov/articles/PMC10821071/
https://pmc.ncbi.nlm.nih.gov/articles/PMC5224474/
https://pmc.ncbi.nlm.nih.gov/articles/PMC6946400/
https://pmc.ncbi.nlm.nih.gov/articles/PMC7178104/
https://pmc.ncbi.nlm.nih.gov/articles/PMC2586803/
https://pmc.ncbi.nlm.nih.gov/articles/PMC7460827/
https://pmc.ncbi.nlm.nih.gov/articles/PMC9504723/
https://doi.org/10.2222/jsv.68.63
https://doi.org/10.1046/j.1365-2893.1999.00150.x
https://pmc.ncbi.nlm.nih.gov/articles/PMC8567535/
https://pmc.ncbi.nlm.nih.gov/articles/PMC9242994/
https://pmc.ncbi.nlm.nih.gov/articles/PMC6035260/
https://pmc.ncbi.nlm.nih.gov/articles/PMC9931579/
https://pmc.ncbi.nlm.nih.gov/articles/PMC12270912/
https://pmc.ncbi.nlm.nih.gov/articles/PMC11724312/
https://pmc.ncbi.nlm.nih.gov/articles/PMC7697609/
https://pmc.ncbi.nlm.nih.gov/articles/PMC11729565/
https://doi.org/10.1126/science.aad4939
https://pmc.ncbi.nlm.nih.gov/articles/PMC5056782/
https://pmc.ncbi.nlm.nih.gov/articles/PMC11482608/
https://pmc.ncbi.nlm.nih.gov/articles/PMC7550205/
https://doi.org/10.1007/978-1-61779-176-5_19
https://pmc.ncbi.nlm.nih.gov/articles/PMC10386259/
https://doi.org/10.1007/978-1-0716-3519-3_8
https://doi.org/10.1007/978-981-96-9428-0_5
https://www.tbi.univie.ac.at/RNA/
https://pmc.ncbi.nlm.nih.gov/articles/PMC4695625/
https://pmc.ncbi.nlm.nih.gov/articles/PMC7738369/
https://pmc.ncbi.nlm.nih.gov/articles/PMC2808886/
https://doi.org/10.1093/nar/gkae1023
https://rfam.org
http://www.iresite.org
https://pmc.ncbi.nlm.nih.gov/articles/PMC5630158/
https://pmc.ncbi.nlm.nih.gov/articles/PMC11375421/
https://doi.org/10.1016/j.compbiomed.2023.107288
https://pmc.ncbi.nlm.nih.gov/articles/PMC13670741/
https://doi.org/10.1016/j.compbiolchem.2026.109232
https://pmc.ncbi.nlm.nih.gov/articles/PMC6691957/
https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81965
https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE146023
https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE245739
```

**Варто додати в той самий ноутбук як власні нотатки** (вони дають контекст, якого в
літературі немає): `harness/common/01-case-brief.md`,
`harness/biology/01-heorhii-ires-type-tropism.md`,
`harness/presentation/limitations.md`.

---

Метадані джерел — з **PubMed**. Переліки склав агент; змістовні твердження в анотаціях
кожного пункту — наше прочитання, а не цитата з роботи.
