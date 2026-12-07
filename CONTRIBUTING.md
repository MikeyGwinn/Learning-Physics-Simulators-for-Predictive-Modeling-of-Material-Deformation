# Contributing

## 1. Development setup

Follow the [README quickstart](README.md#quickstart): Python 3.12, a virtual environment, and `pip install -r pore_generator/requirements-mesh.txt`. For HPC work (MOOSE runs, model training), see `validation/RUNBOOK.md` and `docs/Using the 3DPWM model.md`.

## 2. Local checks

Run the same checks CI runs before opening a pull request:

```bash
python -m unittest discover -s pore_generator/tests -v
python -m unittest discover -s pore_stats/tests -v    # needs pore_stats/requirements.txt
python -m unittest discover -s tests -v               # needs pip install .
git diff --check
```

There is no linter or formatter yet. When one is chosen, it gets its own CI job (`lint`) and a line here. Until then, match the style of the code around you.

## 3. Branches and commits

- `main` is the default branch. Never commit or force-push to it directly.
- Branch from the latest `main`, one branch per task: `feat/<short-name>`, `fix/<short-name>` or `docs/<short-name>`. Example: `feat/batch-split`.
- Commit subjects are short and imperative, and say what changed. Example: `Add train/test split to batch generator`.

## 4. Pull requests and review

- A pull request links its issue (or says why there is none) and says what changed, why, and which checks you ran.
- At least one teammate who did not write the change reviews and approves it. Review within two school days, or tell the author when you can.
- The reviewer says what they checked or ran, not only "lgtm".
- PRs are squash-merged into `main`.

**Changes that are hard to undo** need extra care:

- Physical parameters, MOOSE inputs (`validation/rve/*.i`), data formats (`validation/export/FORMAT.md`, `sample.json`) and dataset configs (`pore_generator/examples/`): get a review from the person who owns that stage, and state the change in the PR description.
- Before a full dataset run, run a small sample batch on the HPC first (`validation/RUNBOOK.md`).
- To undo a bad change, revert its merge with a new PR (see `docs/risks.md`, "Staging and rollback plan").

## 5. Definition of Done

A change is done when every check below passes and it is merged.

| Check | Enforced by |
|---|---|
| Pore generator tests pass | CI job `pore-generator` |
| Pore statistics tests pass | CI job `pore-stats` |
| sem2msh tests pass | CI job `sem2msh` |
| New behavior has a test, or the PR says why it can't (for example, HPC-only runs) | Review |
| One teammate approved | Review (required approval on `main`) |
| Docs updated if setup, interfaces, data fields or constraints changed | Review |
| No secrets, generated output or confidential data committed | Review, `.gitignore` |

## 6. Where other work lives

| Work | Where it lives | Accepted by |
|---|---|---|
| MOOSE runs and model training | `/nfs/hpc/share/<user>/` on the OSU HPC; the run and its log path recorded in a GitHub issue | Teammate who owns that stage |
| Datasets and large outputs | Box or the HPC shared folder, not Git | Teammate who owns that stage |
| Design decisions | `docs/rfcs/` | The team, recorded in the RFC |
| Team documents (charter, sprint notes, retrospectives, Definition of Shipped) | The team's shared drive | The team |

## 7. Getting help

Ask in the team Discord channel, or comment on the issue or PR so the answer stays visible. Expect a reply within two school days. For private or sensitive concerns, contact the project manager or the instructors.

## Data and secrets

Never commit credentials, tokens, HPC account details, or the partner company's SiC/SiC data. The full rules are in `AGENTS.md`.
