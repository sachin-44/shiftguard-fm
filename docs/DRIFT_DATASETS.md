# Open datasets with slow, real drift over many periods (checked 28 Dec 2026)

Asked for: datasets in any field with slow, real drift over many periods, preferably with label
delays; those with an open licence and no account, form or accepted terms can be used without asking;
those that need a sign-up are listed separately with the step that is the user's. Licences were read
on each dataset's own page on 28 Dec; nothing has been downloaded yet.

## Usable without a sign-up

| dataset | field | periods | size | licence and access | notes |
|---|---|---|---|---|---|
| CaMiT (Hugging Face `fredericlin/CaMiT`, `fredericlin/CaMiT-embeddings`) | photos of 190 car models | 2007-2023 by year (17) | 787K labelled; embeddings 17.8 GB | CC BY-NC-SA 4.0, non-commercial research; no gate shown | Precomputed embeddings per backbone and year (DINOv2 and CLIP indicated), so it fits the frozen-feature harness on free CPU runners. Drift is real but mixes design change with photos of older cars (its authors say so). No label delays. **Top pick.** |
| Yearbook (Wild-Time) | US high-school portraits | 1930-2013 by year (84) | 33,431 | MIT (per the Wild-Time repository) | Slow appearance drift over decades; binary task (gender as labelled in the source). Host to be confirmed from the Wild-Time download script before use. |
| HuffPost (Wild-Time) | news headlines, category | 2012-2018 by year | about 200K | CC0 (per Wild-Time) | Text; would need frozen text features as for arXiv. |
| CLEAR-100 | everyday photos | 2004-2014 by year | 100 classes | CC BY 4.0 | Same source as CLEAR-10, already used; more classes, same years. |
| arXiv metadata (already used) | paper categories | years | large | CC0 | Already a world (Amendment 40). |

## Needs something only the user can do

| dataset | what it would add | the user's step |
|---|---|---|
| MIMIC-IV (Wild-Time readmission and mortality) | 2008-2020 hospital records; outcomes such as 30-day readmission arrive weeks later, a natural label delay | A PhysioNet account, the credentialing course ("Data or Specimens Only Research"), and signing the MIMIC-IV data use agreement. |
| fMoW (Functional Map of the World) | satellite images 2002-2017, 141,696 in the Wild-Time version | Its own challenge public licence; our earlier download was cut off four times by the server (23 Dec), so a mirror would also be needed. |
| Card-fraud streams with chargeback delays (for example on Kaggle) | real label delays | A Kaggle account and accepting each dataset's terms. |

## Not suitable

CLOC (YFCC100M, 9 years, 39M images): too large for free runners. Datasets from the review's list that
are about learning methods, not data, are not repeated here.
