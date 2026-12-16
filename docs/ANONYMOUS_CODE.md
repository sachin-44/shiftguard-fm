# Anonymous code for double-blind review (steps only; nothing has been created)

The repository is public under the owner's GitHub account, so its URL identifies the authors.
For a double-blind venue the reviewers need the code without that name. Nothing below has been
done: each step is the author's to take at submission time.

## What identifies the authors today

* The repository URL (`github.com/<owner>/shiftguard-fm`).
* The owner's account name in 7 tracked files: `params.yaml` (two lines), `dvc.lock`,
  `src/shiftguard/mvtec2.py` (download user agent), `.github/workflows/mvtec2-inspect.yml`,
  `docs/PREREGISTRATION.md`, and the two Colab notebooks.
  List them again with `git grep -l "<owner account>"`.
* Commit authors are already neutral (`ShiftGuard-FM <shiftguard-fm@users.noreply.github.com>`).
* The papers are already anonymous (no names, no repository URL).

## Option A (recommended): anonymised zip as supplementary material

ICLR 2027 and its workshops on OpenReview accept a zip of the code as supplementary material.

1. `git archive --format=tar HEAD | tar -x -C /tmp/sg-anon` (a clean copy without `.git`, so no
   history or remote URL goes along).
2. In the copy, replace the account name in the 7 files above with `ANONYMOUS`
   (`grep -rl "<owner account>" /tmp/sg-anon | xargs sed -i 's/<owner account>/ANONYMOUS/g'`),
   then check that `grep -ri "<owner account>\|<your name>" /tmp/sg-anon` prints nothing.
3. Remove `notebooks/colab_reproduction_executed.ipynb` (its outputs show download logs).
4. Zip it (`cd /tmp && zip -r shiftguard-fm-anon.zip sg-anon`) and upload the zip as
   supplementary material on the submission form yourself.

Reviewers can then run `make verify` (recomputes every analysis from the committed per-run results
and checks every number in the paper) without any download.

## Option B: anonymous mirror link

Services such as anonymous.4open.science make an anonymised, read-only mirror of a public GitHub
repository and can replace chosen words (the account name) in every file. The author signs in and
creates it; the service and its terms are the author's to accept. Put the mirror link in the paper
in place of a repository link, and check the mirror for the account name before submitting.

## Option C: link posted to reviewers during discussion

ICLR's author guide also allows an anonymous link posted as an OpenReview comment visible to
reviewers and area chairs only. Same anonymisation as above.

## After acceptance

Replace the anonymous link with the real repository URL in the camera-ready version.
