# RFC: Machine Learning Pipeline Architecture

| Field | Value |
| --- | --- |
| Author | Michael Gwinn |
| Date | 2026-10-25 (draft); revised 2026-11-22 |
| Status | Accepted |
| Decision Date | [11/05] |
| Deciders | Modeling Team (Ellie Ding, Michael Gwinn) |
| Superseded By | Not Applicable |

## Problem and Context

Our capstone trains a learned physics model to predict how a material deforms under stress and where it will fail. Our partner's lab records scanning electron microscope (SEM) video of graphite samples as they deform. The model's job is to predict how points on the sample surface move, and eventually to locate failure before it happens. It serves the materials researchers who run these experiments and want a faster predictor than full simulation. The undergraduate team has two groups. The simulation group generates synthetic deformation data. The modeling group trains models on real and synthetic data.

The modeling group's first milestone is a baseline: Chanho Kim's point-cloud particle-dynamics model (the gs-particle-dynamics repository, described in his CVPR 2026 paper [5]) trained on our data. Reaching it takes four kinds of work. First, SEM video is turned into 2D point tracks with a modified AllTracker [2]. Second, those tracks and the simulation group's output are formatted as training data. Third, the model is trained on Oregon State University's high-performance computing (HPC) cluster. Fourth, it is evaluated and run for inference. This RFC decides how that work is structured as a pipeline: where the stage boundaries fall, how stages pass data, and how runs are configured.

**Why now.** The code already has a shape. Preprocessing lives in `modeling/data-preprocessing/` in the team repository, with our AllTracker fork pinned as a git submodule on its `team-dev` branch (`.gitmodules`). The upstream gs-particle-dynamics training demo already runs on HPC. Every new baseline script will either follow a declared stage contract or quietly depend on whatever the previous script wrote.

**Why this is reversible, and what would make it not.** The architecture is only code, but reversal gets more expensive with every experiment. Once baseline results, the simulation group's export format, and saved point tracks all depend on the pipeline's data formats, changing the structure means rewriting stage code and rerunning experiments so their results stay comparable. In practice, the decision locks in once the simulation group starts delivering data against an agreed format.

**If the team does nothing,** the pipeline still gets built, as a growing set of scripts that each assume the last one's output. Nobody owns the data formats, so a change in one place (a new input source) shows up as breakage somewhere else, usually during the experiments the baseline exists to support.

## Options

### Option A: Lightweight component-based pipeline

Each stage (ingestion and point tracking, dataset building, training, evaluation and inference) is its own Python module with a command-line entry point and a general YAML configuration file. Stages exchange data only through declared files on HPC storage, such as point tracks saved as arrays with a metadata file giving shape, units, and source. Each stage runs as its own Slurm batch job, and every run logs its configuration, git commit, and input-file hashes to Weights & Biases (W&B).

**Costs:** The team must design three or four data contracts before the formats feel settled, write tests that check them, and update every user when one changes. If the project only ever trains one model on one data source, this is overhead with no payoff.

**Right choice when:** the team expects several data sources, several models, or repeated reruns of expensive stages, and someone will maintain the contracts.

### Option B: Monolithic pipeline

We extend the upstream training demo into a single script that loads tracks, preprocesses, trains, and evaluates in one process, configured by command-line flags.

**Costs:** Stages share in-memory state, so changing a data format or model setting can break code elsewhere. A stage cannot be tested or rerun on its own, so every hyperparameter change either reruns preprocessing or relies on ad hoc caches. Each new backend or data source adds more branching to the same file.

**Right choice when:** there is one model, one data source, and a one-off result needed on a short timeline.

### Option C: Workflow-orchestration framework

We define components as containerized steps in a managed pipeline framework such as Kubeflow Pipelines, which provides a DAG runner, caching, a web UI, and lineage tracking.

**Costs:** Kubeflow Pipelines is deployed onto a Kubernetes cluster and assumes familiarity with Kubernetes, kubectl, and kustomize [4]. Our compute is a Slurm-scheduled HPC cluster, so we would have to stand up and maintain separate infrastructure, learn the framework, and containerize stages, all before the baseline exists.

**Right choice when:** the project has a Kubernetes cluster or a cloud budget and runs pipelines continuously, as in production.

### Option D: Do nothing

We keep writing scripts as each need arises and decide on structure later.

**Costs:** A structure emerges anyway, an implicit one. Formats are defined by whichever script wrote them first, and the cost of untangling them shows up mid-project, when the simulation data arrives and model comparisons begin.

**Right choice when:** the project's direction is too uncertain for any structure to survive. That would be the case if the partner might drop the point-track approach, or if the deliverable were a single baseline number with no follow-on experiments. Doing nothing was viable in the first weeks of the term. It stopped being viable once `modeling/data-preprocessing/` existed and code began to depend on its output.

## Analysis

**Maintainability and complexity.** Sculley et al. describe how real-world ML systems pile up maintenance cost through glue code, "pipeline jungles" of ad hoc preprocessing, configuration debt, and entanglement, where changing one input changes everything downstream [1]. Options B and D are most exposed to all four. Our own code shows that a monolith does not avoid the interface work either. Our AllTracker fork already sits behind a submodule boundary (`.gitmodules`, `team-dev` branch) because it has its own history and license. The hand-off from AllTracker's output to gs-particle-dynamics' input therefore exists whichever option we pick. The real question is whether that hand-off is written down and tested (Option A) or implied by whatever the code does (Options B and D).

**Performance and compute cost.** Neither architecture changes model accuracy or training speed, but they change how often expensive work is repeated. AllTracker is a 16-million-parameter network that tracks frames of up to 768×1024 pixels and needs a 40 GB GPU to do so [2]. Preprocessing is therefore GPU work on the same contended cluster as training, not a cheap step. Under Option A, a training sweep reads cached tracks and never reruns the tracker. Slurm job arrays [3] also let a sweep run as a single array job over a directory of per-stage configs, which matches Option A's one-config-per-run layout.

**Complexity cost of Option A.** The overhead is real but bounded. The pipeline needs three contracts: point tracks, training dataset, and checkpoint plus metrics. Splitting it into finer components (separate normalization, augmentation, and logging stages) would cost more than it returns for a three-person group, so this RFC caps the pipeline at four stages.

**Option C.** Kubeflow's Kubernetes dependence [4] does not match our Slurm cluster. Option A keeps that door open, since a stage with a CLI and file inputs is easy to containerize later.

**Security.** All options share the same HPC storage and W&B logging, so the confidentiality risks below apply to each; Option A makes them easier to control because logging happens at one place per stage.

**Uncertainty.** We have no measured comparison of development time between Options A and B, and none is practical to produce, since that would mean building the pipeline twice. Option A's advantage rests on experiments we expect to run (simulation data as a second source, other model backends), and those may not all happen. The verification plan below is designed to catch that case.

## Recommendation and Verification Plan

I recommend **Option A, a lightweight component-based pipeline**, capped at four stages and orchestrated with plain Slurm scripts. The analysis supports it because the main hand-off already exists in our code, the tracking stage is too expensive to rerun casually, and the team plans experiments that would each touch a monolith in several places.

**What "done" means for the baseline milestone.** One command per stage takes an SEM video from raw input to evaluation metrics on HPC. Each stage has a README stating its inputs, outputs, and config fields, and every result in the baseline report links to a W&B run.

Acceptance checks run continuously or at the baseline milestone; failure triggers mean the architecture should be revisited.

| # | Acceptance check | How it runs | Fails if |
| --- | --- | --- | --- |
| 1 | Contract tests | A pytest test per stage runs that stage on a small synthetic fixture and validates the output against the declared contract (array shapes, dtypes, required metadata keys). Runs in CI on every pull request. | Any stage's output does not match its contract, or a PR changes a contract without updating its test. |
| 2 | Baseline fidelity | Run the componentized training stage and the upstream demo script on the same demo data and seed on HPC; compare the training loss at fixed checkpoints. | Losses differ at all from a fixed seed at any checkpoint, which would mean the refactor changed the model's behavior. |
| 3 | Stage isolation | Change one training hyperparameter and rerun. | The Slurm log shows the tracking stage ran again, or the cached track hashes changed. |
| 4 | Reproducibility | Rerun one baseline config with the same seed. Each W&B run must record its config, git commit, and input hashes. | Validation metrics differ, or any W&B run is missing one of the three fields. |
| 5 | Second data source | Add the simulation group's synthetic data. | Anything beyond a new ingestion adapter and a config change is needed, meaning training or evaluation code had to change. |

**Failure triggers (revisit the decision).** The first trigger fires if two of the next four feature PRs each need edits in more than one stage's code, counting only changes beyond contracts and configs (tracked by PR labels). The second fires if contract upkeep takes up more of the group's time than feature work during any two-week sprint. The third fires if the pipeline delays the baseline past week 10 (sprint 4). One trigger means the group meets; two mean a superseding RFC that merges stages or reconsiders Option B.

**Review.** The modeling group reviews checks 1 through 4 at the baseline milestone and check 5 when simulation data first arrives. Results go in this RFC's Decision section.

## Constraints

**Licensing of third-party code.** The AllTracker fork and gs-particle-dynamics are third-party code under their own licenses. This makes the component boundary a license boundary as well. Each stays a submodule or fork with its upstream LICENSE intact, and our stage modules call into them rather than copying their source. If either license restricts commercial use, that limits what the partner can do with the pipeline after the capstone, and the final handoff must say so.

## Delegation and Validation

**Handed to AI tools.** For the draft, I used AI to draft parts of the options' benefits and costs and part of the analysis, working from information already in this document, and to proofread grammar. For the final draft, I used an AI assistant to draft revisions in response to reviewer feedback: the concrete verification plan, the expanded do-nothing option, the constraints section, and the conversion to IEEE references. It also suggested sources. I did not hand off the choice of option or any project facts.

**Checks that made that reasonable.** The draft went through two peer reviews and an instructor review. For the final, I opened every reference and confirmed that the claim cited to it actually appears in the source. I also checked every project fact against the repository and removed anything I could not confirm. Once the pipeline is built, the CI contract tests (check 1) will cover the code the way review covered this document.

**Where I validated it myself, and why there.**
- *The stage data contracts.* These act as the pipeline's schema: both groups and every saved experiment depend on them, and a wrong contract makes cached tracks and earlier results unusable.
- *The baseline-fidelity check and its tolerance.* The baseline is what every later result is compared against. If the tolerance is too loose, the refactor could change the model without anyone noticing.

Per the course AI policy, AI may research, draft, and sharpen work, but the author answers for everything presented. Presenting unverified generated analysis as my own judgment, or inventing evidence, is not allowed.

## Decision

**Accepted (11/05):** Adopt Option A, a lightweight component-based pipeline of at most four stages, each with a CLI, a YAML config, and a declared file contract, run as Slurm jobs and tracked in W&B under the logging limits above. The decision will be revisited if a failure trigger fires. Verification results will be recorded here after the baseline milestone.

## References

[1] D. Sculley, G. Holt, D. Golovin, E. Davydov, T. Phillips, D. Ebner, V. Chaudhary, M. Young, J.-F. Crespo, and D. Dennison, "Hidden technical debt in machine learning systems," in *Advances in Neural Information Processing Systems 28 (NIPS 2015)*, 2015, pp. 2503–2511.

[2] A. W. Harley, Y. You, X. Sun, Y. Zheng, N. Raghuraman, Y. Gu, S. Liang, W.-H. Chu, A. Dave, P. Tokmakov, S. You, R. Ambrus, K. Fragkiadaki, and L. J. Guibas, "AllTracker: Efficient dense point tracking at high resolution," in *Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV)*, 2025. [Online]. Available: https://arxiv.org/abs/2506.07310

[3] SchedMD, "Job array support," *Slurm Workload Manager Documentation*. [Online]. Available: https://slurm.schedmd.com/job_array.html (accessed Nov. 22, 2026).

[4] Kubeflow, "Kubeflow Pipelines installation: Quickstart," *Kubeflow Documentation*. [Online]. Available: https://www.kubeflow.org/docs/components/pipelines/v2/installation/quickstart/ (accessed Nov. 22, 2026).

[5] C. Kim et al., Learning a Particle Dynamics Model with Real-world Videos, in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2026.

## Revision Log

| Source | Feedback | Decision | Where or why |
| --- | --- | --- | --- |
| Reviewer 1 | The verification plan does not say what defines failure or what would trigger it | Changed | Recommendation and Verification Plan: each acceptance check now has a "Fails if" condition, and a new Failure triggers paragraph names three conditions that reopen the decision |
| Reviewer 1 | The verification plan should be detailed enough that the team knows how to carry it out | Changed | Recommendation and Verification Plan: the plan is now a table of five checks, each saying how it runs (pytest in CI, HPC loss comparison, Slurm log inspection, W&B field check) |
| Reviewer 2 | "Do nothing" needs more on when it would be a viable choice | Changed | Options, Option D: added the conditions under which doing nothing would be right, and when it stopped being viable for this project |
| Reviewer 2 | The verification plan needs exact, measurable goals instead of deferring them to a later review | Changed | Recommendation and Verification Plan: added measurable thresholds (loss tolerance at fixed checkpoints, required W&B fields, PR-count trigger) and moved the review schedule after them |
| Reviewer 2 | Define what a finished product looks like so the team understands scope and when it is "done" | Changed | Recommendation and Verification Plan: new paragraph defining "done" for the baseline milestone |
| Instructor | Consider IEEE citation format | Changed | References and in-text citations converted to IEEE numbered style; weak web sources replaced with a peer-reviewed paper and primary documentation |
| Instructor | Remove the live link to the AI policy and restate it briefly | Changed | Delegation and Validation: link removed, replaced with a one-sentence restatement of the policy |
| Instructor | Incorporate the peer reviewers' comments in the final draft | Changed | See the five reviewer rows above |