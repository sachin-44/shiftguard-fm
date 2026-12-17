# Real-IAD: how to get access (done by the author on 17 Dec 2026; the experiment is Amendment 5)

**Why it matters.** Real-IAD photographs every object from five camera positions. Training on some
positions and deploying on others is a real, recorded viewpoint shift, the kind of evidence a
reviewer asks for when the main shifts are simulated. It would be the third real-shift test after
MVTec AD 2 (lighting) and KSDD2 (transfer to a new product; not a shift in time or conditions).

**How access works (checked 17 Dec 2026 on the dataset's own pages).**

* The project page (realiad4ad.github.io/Real-IAD) points to a Hugging Face dataset,
  `Real-IAD/Real-IAD`.
* The Hugging Face page is gated: you must be signed in to Hugging Face and agree to share your
  contact details with the dataset authors. The page says the request is approved automatically.
* No licence was stated on either page when this note was first written. Update, 17 Dec 2026
  (after access was granted): the Hugging Face page now states CC BY-NC-SA 4.0 and "released for
  research purpose only"; this project uses it for research only and cites the CVPR 2024 paper.
* Size: 30 object categories, about 150,000 images; the full set is tens of GB. One or two
  categories (a few GB) are enough for a viewpoint-shift experiment.

**Steps (yours, because they use your account and accept the authors' terms).**

1. Sign in at huggingface.co, open the `Real-IAD/Real-IAD` dataset page, read the terms shown and,
   if you agree, accept them.
2. Create a read-only access token (Settings, Access Tokens, type "Read").
3. Add it to this repository as an Actions secret named `HF_TOKEN` (repository Settings, Secrets and
   variables, Actions). The token never goes in a file or a message.
4. Tell Claude that access is in place. The planned experiment is then declared in a new amendment
   before any run: train on camera positions 1 to 3, deploy on 4 and 5, fresh seeds, the frozen
   VisA thresholds, the same policies and tests.

No email is needed; the request form on Hugging Face is the request.

**If access is refused or the terms do not allow research use:** the next-best public real-shift
options are MVTec AD 2's other lighting conditions (already used) and the KSDD2 transfer test
(already run). A deployment stream recorded over time is still missing; that needs data from a
real line.
