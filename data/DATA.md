# Data

Data files are not committed to Git.

## CASI (medication annotations)

Re-annotated CASI clinical snippets from Agrawal et al. (2022), "Large Language Models are Few-Shot Clinical Information Extractors" (EMNLP). We use the medication status and medication attribute tasks.

Source: https://huggingface.co/datasets/mitclinicalml/clinical-ie

```bash
git clone https://huggingface.co/datasets/mitclinicalml/clinical-ie data/raw/casi
```

Keep `data/raw/casi/` unchanged; write any processed files to `data/processed/`.

## MACCROBAT (case reports, test only)

Caufield (2019/2020), CC BY 4.0. We use the MACCROBAT2020 release.

1. Download Version 2 from https://figshare.com/articles/dataset/MACCROBAT2018/9764942
2. Unzip into `data/raw/maccrobat/` (the loader finds the `MACCROBAT2020/` folder
   inside it and ignores `MACCROBAT2018/`).

Keep `data/raw/maccrobat/` unchanged.

## MACCROBAT (case reports, test only)

Caufield (2019/2020), CC BY 4.0. We use the MACCROBAT2020 release.

1. Download Version 2 from https://figshare.com/articles/dataset/MACCROBAT2018/9764942
2. Unzip into `data/raw/maccrobat/` (the loader finds the `MACCROBAT2020/` folder
   inside it and ignores `MACCROBAT2018/`).

Keep `data/raw/maccrobat/` unchanged.
