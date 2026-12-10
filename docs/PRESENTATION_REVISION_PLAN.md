# Presentation feedback and revision guide

Prepared December 10, 2026, from the supplied presentation with speaker notes and the eight comments plus three questions. This is a revision guide and replacement narration, not an edited copy of the slide deck.

## Numbering and scope

Use the original slide numbers below. The PDF has 19 pages for 18 slides: PDF page 11 contains only overflow notes from slide 10. Thus **your slide 11, “Why does DPPO work?”, is PDF page 12**, and your slides 11–18 are PDF pages 12–19.

The comments are numbered F1–F8 in the order supplied. Questions are Q1–Q3. No recording was provided, so delivery judgments below distinguish reviewer observations from what can be seen in the written notes.

## Which feedback belongs to whom?

| Feedback | Main location | Relationship to your section |
| --- | --- | --- |
| F1: unclear discount direction and numerical credit; apparent conflict with DIA; choppy Transport/sample-efficiency narration | Method slide 6; your slide 16; experiment slides 8–9 | **Direct:** revise the DIA comparison. Coordinate its wording with the method presenter. The experiment-delivery complaint concerns the preceding section. |
| F2: unclear Transport-state versus Transport-pixel and what the task/graphs mean | Slides 7–8 | Preceding experiments section. |
| F3: unexplained discount; unreadable fine-tuning-by-denoising grid; choppy Transport narration | Slide 6; **your slide 14**; slide 8 | **Direct:** enlarge and walk through one row of the denoising grid. |
| F4: difficult connection from the two-layer MDP to PPO | Slides 5–6 | Methods section. Your later DIA explanation should reuse its terminology. |
| F5: unclear reward assignment; wants a two-step example | Slide 6 | Methods section. |
| F6: unclear benchmarks/visualization | Primarily slide 7, then 8–9 | Broad enough to motivate clearer Avoid setup in your slide 11, but it does not explicitly criticize your section. |
| F7: numerical reward/advantage/PPO example | Slide 6 | Methods section. |
| F8: unexplained DDIM and its suitability | Slide 6 | Methods section. |
| Q1: feasibility of direct hardware fine-tuning | Hardware slide 10; your slide 17 | Shared boundary-of-evidence question. |
| Q2: exploration versus implicit regularization; adequacy of tangent/normal test | Hardware slide 10; **your slides 12 and 18** | **Direct and substantive:** strengthen the proposed mechanism experiment. |
| Q3: optimal behavior outside demonstration coverage | **Your slides 11–12 and 17–18** | **Direct:** distinguish improvement within represented modes from discovering a missing mode. |

The highest-priority changes to your section are slide 14, slide 16, and slide 18. There is no reviewer evidence that your whole section was delivered choppily. The specific delivery complaint names Transport/the middle experiment section.

## Your slides: visual edits and replacement speaker notes

The scripts are intended to be read naturally. Pointing/pause instructions are separate from the spoken text. Timing suggestions are rehearsal targets, not measured recording durations.

### Slide 11 — Why does DPPO work? (PDF page 12)

**Slide changes**

- Keep the three policy families, but remove their small equations. Label them “one Gaussian per state,” “mixture of Gaussians,” and “iterative denoising.”
- Enlarge the obstacle-task diagram. Label the start, obstacles, goal line, and rewarded upper route. Use the same route colors on subsequent slides.
- Replace the generic task bullets with: **“Two demonstrated routes; reward selects the upper route.”**
- Explain that M1–M3 are three demonstration settings, each with two routes. They are not three individual modes. This also corrects the next slide's label. [DPPO, Section 6](https://arxiv.org/html/2409.00588v3#S6)

**Speaker notes, about 35 seconds**

“The benchmark results tell us that DPPO works well. This simpler obstacle task lets us look at how it behaves. The robot starts here and has to reach the green goal line while avoiding the red obstacles. The demonstrations include two routes, but fine-tuning rewards the upper one. So the question is whether the policy can favor a useful behavior it has already seen. Gaussian, mixture, and diffusion policies all receive PPO updates. The following figures compare their exploration and what happens during training.”

**Delivery:** point to the rewarded route before naming the policy families. Keep this setup on screen long enough to establish what success looks like.

### Slide 12 — Structured, on-manifold exploration (PDF page 13)

**Slide changes**

- Suggested title: **“DPPO explores broadly around demonstrated routes.”**
- Make the M2 row the main exhibit: demonstrations, DPPO, Gaussian, GMM. Keep M1/M3 as backup or reveal them only after the audience understands M2.
- Replace “three modes M1–M3” with “three demonstration settings.”
- Add short annotations to the actual trajectories: “broad, route-shaped,” “more scattered,” and “narrower.” Define “on-manifold” in plain language as “near the patterns represented by demonstrations.”
- Change the explanatory claim from a proved mechanism to a supported interpretation. A visible footer can say **“Useful structure is visible; its causal contribution is still being tested.”**

**Speaker notes, about 40 seconds**

“Start with the demonstration panel, which shows the routes the policies learned before reinforcement learning. Now compare the rollouts at the start of fine-tuning. DPPO spreads around those routes. Gaussian is more scattered here, while the mixture stays in a narrower region. That is the intuition behind structured exploration: variation that preserves useful behavior. These pictures support that interpretation, but they do not separate better exploration from simply staying close to a useful prior. And if the rewarded route were missing from the demonstrations, this same preference could make discovery harder.”

**Delivery:** explain one row from left to right. Avoid asking the audience to compare all twelve panels at once.

### Slide 13 — Training stability stress tests (PDF page 14)

**Slide changes**

- This is a readability improvement suggested by inspecting your slide, rather than a specific complaint naming it.
- Use the action-noise stress test as the main plot, with a title such as **“DPPO tolerates added action noise during training.”** Make its curves and noise-onset marker large.
- Put the long-action-chunk plot in backup if time is tight. If both must remain in the main talk, show them sequentially. Avoid narrating two legends at once.
- Retain the tested scope: the “at least four steps” observation is from this Avoid experiment. It is not a universal minimum or a statement that a distilled policy needs four inference steps.

**Speaker notes for the main plot, about 30 seconds**

“Here the authors make training harder by adding noise to the actions the robot executes. Watch what happens after that noise begins. The Gaussian and mixture policies lose performance, while DPPO with enough denoising steps continues learning. The result supports robustness during optimization in this task. It does not yet tell us which part of denoising causes that robustness. The longer-action-chunk experiment gives a related stress test, which I have kept in backup.”

### Slide 14 — Iterative-refinement grid (PDF page 15)

**Slide changes — highest priority**

- Suggested title: **“Fine-tuning preserves refinement across denoising steps.”**
- Replace the tiny full grid with an enlarged row, initially the row marked “Final.” Show three representative columns, clearly labeled **k = 9**, **k = 4**, and **k = 0**, with ellipses indicating omitted stages. Use actual crops of the original figure, not invented action samples.
- Add a prominent label: **“Across: denoising within one policy call.”** Reveal the fine-tuning-iteration direction only afterwards.
- A second build can show the earlier and final training rows together. Put the full grid and Gaussian/GMM columns in backup.
- Remove the claim that this visualization establishes the cause of stability. It shows that refinement persists; the stability explanation remains a hypothesis.

**Speaker notes, about 45 seconds**

“There are two different clocks in this figure. First, ignore the training iterations and follow just this highlighted row. Each little fan summarizes sampled two-dimensional actions near the branching point. Moving from left to right, the same trained policy goes through its denoising steps, from k equals nine toward k equals zero. The action samples become more concentrated as the chain progresses. Now compare an earlier training row with the final one. Reinforcement learning changes the preferred actions, but the policy still refines them over several steps. That is what this figure shows. It does not establish how much reward credit each step deserves.”

**Delivery:** pause after identifying the highlighted row; point across it before introducing the vertical direction. Keep this walkthrough distinct from advantage assignment.

### Slide 15 — Robustness after training (PDF page 16)

**Slide changes**

- Suggested title: **“The trained policy recovers from disturbances in Avoid.”**
- Keep one enlarged DPPO/Gaussian comparison for unfamiliar starts and one for action perturbations, revealed sequentially. The five-column contact sheet is unnecessary for the main talk.
- Label the green start region and perturbation location directly. Put **“After training; same task”** on the slide.
- Use “robustness” rather than broad “generalizability.” Unfamiliar initial states in the same task do not establish transfer to arbitrary tasks or unseen solution modes.

**Speaker notes, about 30 seconds**

“Now training has finished. The authors test unfamiliar starting regions and disturbances to executed actions. Compare the top and bottom trajectories: DPPO more often returns toward the successful route, while Gaussian deviates further. This is evidence of recovery within the same task. It is different from showing that the policy can discover a completely new route that its demonstrations never represented.”

### Slide 16 — Follow-up work and DIA (PDF page 17)

**Slide changes — highest priority**

- Replace **“essentially the same advantage”** with **“one task-level advantage, scaled by fixed depth weights.”**
- Contrast this with **“DIA adds credit that depends on the intermediate denoising state.”** DIA is not simply a learned version of the discount coefficient. [DIA, Figure 2 and Sections IV-C–E](https://arxiv.org/html/2609.12245v1)
- Reuse the method presenter's notation. If the earlier example has already been fixed, show only a compact reminder. Otherwise use the numerical reminder below.
- Move the broader list of research papers to backup if it distracts from this comparison. Keep full titles and links in notes. Remove the arrow between ReinFlow and pi_RL, which can imply a direct lineage not established by the slide.

**Numerical reminder for this slide or backup**

Take three transitions, a³ → a² → a¹ → a⁰. Assume the environment-level advantage has already been estimated as A_t = 2. Choose gamma_d = 0.8 only to make the weighting easy to see.

| Transition | DPPO step index | Weight | Coefficient on that step's PPO term |
| --- | ---: | ---: | ---: |
| a³ → a², earliest | 2 | 0.8² | 1.28 |
| a² → a¹ | 1 | 0.8 | 1.60 |
| a¹ → a⁰, last | 0 | 1 | 2.00 |

These are coefficients on three PPO objective terms, not a division of two units of reward. They need not sum to two. Each term still has its own likelihood ratio and gradient. The motivation is to emphasize less-noisy refinements closer to action execution. This is a design heuristic, not a consequence that the two-layer MDP requires, and it does not measure that the last decision caused more success. The final factor is one by convention. With gamma_d = 0.99, the same example gives 1.9602, 1.98, and 2.00. Values close to one explain the “essentially same” intuition, but “shared signal with fixed weights” is the accurate wording. [DPPO, Section 4.2 and Appendix C.2](https://arxiv.org/html/2409.00588v3#S4.SS2)

**Speaker notes, about 35 seconds**

“There is an important distinction in credit assignment. DPPO uses the same task-level advantage as the source of feedback, but weights it by denoising depth. So the numbers can differ. What the weights do not tell us is whether this particular intermediate decision improved the action. DIA learns values for partially denoised actions and adds an intermediate advantage to the environment-level signal. That makes its feedback depend on what happened inside the chain. Our own learned-correlation experiment changes the sampling distribution, so it addresses a different question.”

**Follow-up references to retain in backup notes**

- [OGPO: Sample Efficient Full-Finetuning of Generative Control Policies, ICML 2026](https://proceedings.mlr.press/v306/patil26a.html). Off-policy critics and generative-policy optimization.
- [DIA: Denoising Intermediate Advantage for Diffusion Policy Optimization, 2026](https://arxiv.org/abs/2609.12245).
- [CFG-Policy, 2026](https://arxiv.org/abs/2610.14936). Branch roles depend on the training setting; avoid presenting a universal freezing recipe.
- [ReinFlow, 2025](https://arxiv.org/abs/2505.22094) and [pi_RL, first released 2025](https://arxiv.org/abs/2510.25889). Examples beyond diffusion, not results from our project.

### Slide 17 — Critique and scope (PDF page 18)

**Slide changes**

- Keep the central assessment: **“Strong evidence for effective fine-tuning of pretrained robot policies.”**
- Replace the long bullet list with two compact groups: what was demonstrated, and what remains open.
- Include **“Simulation fine-tuning; zero-shot hardware evaluation”** and **“Dependence on demonstration coverage.”**
- Treat DDPO as prior work supporting the novelty assessment; do not reduce DPPO's contribution to merely applying a pre-existing equation.

**Speaker notes, about 35 seconds**

“My assessment is that the main contribution is making policy-gradient fine-tuning effective for pretrained robot policies. Earlier work already used denoising MDPs, but this paper develops the control setting and demonstrates useful behavior across demanding tasks. The hardware result is specifically simulation-to-real transfer. Direct hardware fine-tuning and reliable discovery of behaviors missing from the demonstrations remain open questions. Those boundaries help us judge the contribution without dismissing the results.”

### Slide 18 — Mechanism critique and proposed test (PDF page 19)

**Slide changes — highest priority**

- Suggested title: **“Exploration and prior preservation can both explain the gain.”**
- Replace the present causal-test claim with a small diagram of two explanations: useful task exploration, and preservation of demonstrated behavior. Show that both can produce good transfer.
- Add **“Tangent versus normal noise alone does not distinguish them.”** Equal perturbation length does not mean equal distance from demonstrations.
- The improved experiment is a proposal, not work we have run. Put its factorial design in backup, with the short answer below in the main slide.
- Acknowledge Appendix C.7 as a real intervention on noise placement; it does not identify the geometric explanation. [DPPO, Appendix C.7](https://arxiv.org/html/2409.00588v3#A3.SS7)

**Speaker notes, about 45 seconds**

“The question about regularization is a good alternative explanation. Staying close to demonstrated behavior may help transfer, while structured noise may also help discover useful variations. Both can happen together. Our original tangent-versus-normal proposal would not separate them, because tangent moves often stay closer to the demonstrations as well. A better study would vary the exploration geometry and the strength of an explicit demonstration anchor separately. We would measure useful new coverage and policy drift, alongside success. That would give more discriminating evidence, although it would still require careful controls on PPO updates.”

## Brief work estimate for the other two parts

No replacement slides or scripts are proposed for the teammates here, as requested.

| Section | Relevant feedback | Approximate scope of remaining work |
| --- | --- | --- |
| Background and methods, slides 3–6 | F1/F3/F4/F5/F7 converge on one issue: how outer advantage reaches inner PPO terms; F8 asks what DDIM is and why it appears | One substantive explanation/visual revision centered on slide 6, with a tighter transition from slide 5; one smaller DDIM clarification. Slides 3–4 did not receive a specific criticism. |
| Experiments, slides 7–10 | F1/F2/F3/F6: benchmark meaning, Transport state/pixel distinction, readable axes/legends, and smoother narration; Q1/Q2 use the hardware results | A concentrated revision of slides 7–9 and rehearsal of those notes. Slide 10 mainly needs alignment with the hardware/Q&A interpretation. This is more visual/delivery work than new scientific analysis. |

Inspection also found “offline fine-tuning” on slide 7, despite its notes correctly saying online interaction. That is a small factual label correction for its owner. The note-only overflow page in this PDF is an export issue, not an additional talk slide.

## Answers to the three reviewer questions

### Q1. Can DPPO realistically fine-tune on real hardware?

**Answer to say:** “The algorithm can take rollouts from a real robot. What this paper demonstrates is simulation fine-tuning followed by zero-shot hardware evaluation. Direct hardware adaptation would have to pay for fresh on-policy data, task resets, and controlled exploration. So sim-to-real is the demonstrated route here, rather than a mathematical requirement of DPPO.”

**Presentation action:** put the demonstrated training/deployment boundary on slide 17 and use this answer in Q&A. There is no need to promise a hardware experiment for this project. [DPPO, Sections 5.4 and 7](https://arxiv.org/html/2409.00588v3#S5.SS4)

### Q2. Could denoising act as implicit regularization, much like adding BC?

**Answer to say:** “Yes. The hardware comparison is compatible with that explanation, and it is compatible with a useful-exploration explanation. Adding BC improves Gaussian transfer but reduces its simulation score, so the methods are not matched on policy quality or strength of anchoring. The results show a difference in transfer; they do not identify its cause.”

The provided hardware table already contains the relevant comparison: Gaussian PPO is 88% in simulation and 0% on hardware; Gaussian PPO with BC is 53% and 50%; DPPO is 87% and 80%. Twenty hardware trials per policy give limited precision. No additional data are needed to acknowledge this alternative explanation.

**Why the original proposed experiment is insufficient:** tangent and normal perturbations can have equal norm but systematically different distances from the demonstration set. Both explanations can favor tangent perturbations. Direction also changes which task transitions become reachable. A positive result would show that direction matters under the test, not that exploration alone explains DPPO.

**Stronger proposed design, suitable for one backup slide:**

| Factor | Levels | Controls/measurements |
| --- | --- | --- |
| Exploration geometry | Tangent, normal, isotropic | Same starting policy and state bank; calibrate realized perturbation magnitude. Do not claim to match the entire covariance matrix while changing its orientation. |
| Explicit anchoring | No anchor and a sweep of BC/prior penalties | Same interaction budget; track actor update count and common-input update size. Keep the policy family fixed initially. |

First run frozen-policy branches to estimate immediate effects of sampling, without PPO. Then run learning comparisons and track task-relevant coverage, time to first success, recovery, and distance from prior behavior. Distances to demonstrations are proxies for a manifold, not proof of membership. If better coverage persists at comparable drift, that supports an exploration contribution. If stronger explicit anchoring closes the transfer gap and results track drift, prior preservation becomes a stronger explanation. These are discriminating predictions, not guaranteed causal identification: covariance affects PPO gradients, and drift is itself an outcome of training.

Our correlated-noise project informs this concern through strength controls, frozen sampling tests, and update diagnostics. It did not estimate tangent directions or directly separate implicit regularization from exploration. Present the connection as motivation, not as a completed answer.

### Q3. What if the optimum lies outside the demonstration modes?

**Answer to say:** “The prior can then be a limitation. Fine-tuning can change the policy, so the demonstrations are not a hard constraint. But a policy that rarely visits a missing successful mode may receive little signal to learn it. Our Avoid example rewards one of the demonstrated routes, which tests selecting and improving a represented behavior rather than discovering an entirely absent one.”

**Presentation action:** put the coverage boundary on slides 12 and 17. An optional backup sketch can compare identical tasks with the rewarded route present versus omitted from pretraining, then measure discovery time and final success. Keep reward and downstream budget fixed; reducing demonstration count alone would answer a different question. This is a proposed test, not a new project commitment.

The original authors also flag limitations when aggressive exploration beyond familiar modes is needed. [DPPO, Section 6](https://arxiv.org/html/2409.00588v3#S6)

## Two brief slides for our implementation

These should clearly say **“Our course project”** so the audience does not mix our experiments with the paper's. Put them after the original analysis/robustness discussion and before the final assessment. If the time budget is unchanged, move the extra stability plot and the broad follow-up catalogue to backup. Keep the DIA clarification as a short bridge or corrected backup slide.

Prepared chart assets: [noise comparison](../output/presentation-feedback/noise-study-success.svg) ([PNG](../output/presentation-feedback/noise-study-success.png)) and [distillation comparison](../output/presentation-feedback/distillation-success-and-latency.svg) ([PNG](../output/presentation-feedback/distillation-success-and-latency.png)). These are reusable chart assets, not edits to the original deck. [Captions](../output/presentation-feedback/captions.txt) and [numerical source data](../output/presentation-feedback/chart-data.json) travel with them.

### New slide A — Noise structure helped in some comparisons, but controls mattered

**Visual:** one dot plot, split into two clearly labeled study blocks. Show seed dots and mean ± sample SD. Do not connect or rank treatments across the blocks. Use the supplied noise-results chart asset as the starting point.

**Small setup line:** “Released DPPO + BC checkpoint; Square; 2.16M training interactions; 3 seeds per arm.”

**On-slide takeaways:**

- Fixed study: natural correlation 75.73%, stronger iid 75.67%.
- Late-stage study: learned per step 77.60%, fixed 77.67%, learned shared 72.33%.

Avoid putting the complete KL/crossover history on this slide. Keep the report as the record for those analyses. The two studies have different stage assignments and controls. The stronger-iid calibration is local to the frozen BC policy. Final scores use a common evaluation sampler.

**Speaker notes, about 55 seconds**

“For our project, we reused the official implementation and released behavior-cloning checkpoints. Our baseline curves roughly followed the paper over the budgets we checked. We then tested two different noise modifications on Square. In the first block, natural temporal correlation finished almost level with a stronger independent-noise control. Permuting the correlation did slightly better on average, so smooth temporal ordering was not a consistent advantage. In the second study, learning a separate correlation for each late denoising step beat sharing one coefficient, but a fixed choice was just as competitive. These are separate studies with separate controls. Together they show why a gain over ordinary iid noise alone does not establish which property of the noise helped.”

**Optional extra spoken sentence if time allows:** “The learned coefficients also showed a repeated weak negative correlation at the final denoising step; we have not isolated its causal effect.”

**Baseline detail stays in notes:** Square's logged curve endpoint is 72.83% versus about 73% read from the paper at 2.16M; the separate 500-episode baseline audit is 74.67%. These are different episode cohorts. Reproduction starts from released checkpoints and covers a prefix of Square training, rather than recreating all paper training. Do not put 72.83 and 74.67 on the slide without this distinction.

### New slide B — A one-step student greatly reduced inference time

**Visual:** a teacher/student latency comparison plus the paired fresh-test success values. The success display must not exaggerate 74.2% versus 75.0%. Keep **“about 115× lower median policy-call latency”** next to the latency comparison.

**Visible scope:** “One trained pair; 500 paired episodes; batch-one GPU timing.”

**Speaker notes, about 45 seconds**

“The other direction tackled deployment cost. We trained a stochastic student to imitate a frozen DPPO teacher and generate the action chunk in one pass. On the fresh evaluation set, teacher and student achieved 74.2 and 75 percent success. That is similar observed performance, with no reliable success improvement established. The clearer gain is latency: the median GPU policy call fell from 7.8 milliseconds to 0.068 milliseconds. This compares complete implementations, not the whole robot control loop. The student also required extra data collection. It shows that a policy trained through iterative denoising can be compressed for deployment.”

**Keep in notes/report:** one seed/teacher-student pair; 416k training-collection plus 8k validation-collection interactions; paired success-difference interval [-4.0, +5.6] percentage points as reported by the teammate; 20 reverse stages but 30 denoiser forwards in the released evaluator; data aggregation and student capacity changed together. The speedup includes architecture/sampling overhead and does not establish a training-speed improvement. The one-step results are transcribed from the teammate's report, not recomputed from raw episode files.

**Connection to your original section:** persistent multi-step refinement during PPO training is compatible with successful one-step distillation afterwards. These are different stages of the pipeline. Also, our learned correlation controls sampling covariance; it is not DIA's intermediate credit assignment.

## Delivery and completion checklist

- Start each figure with the question and a named visual target, then one comparison, then the conclusion. Avoid a tour of every label.
- For slide 14, explain horizontal denoising before vertical training time. Rehearse this particular transition aloud.
- Keep numerical precision in figures/notes, but say “about 76 percent” rather than reading every decimal during the talk.
- Reuse the same terms for environment advantage, denoising depth, and action chunks across presenters.
- Your section requires three substantive revisions, several smaller clarity edits, and rehearsal of the grid walkthrough and Q&A. It does not require new experiments.
- Add two project slides only after choosing where to recover their speaking time. The report carries implementation detail.

Source of original slides/notes: `/Users/yluo/Downloads/DPPO - T18 (2).pdf`. Source of project numbers: the combined report's `data/paper_results.json` and `SOURCE_NOTES.md` in the Overleaf checkout, plus the linked project reports. Only the external-paper corrections are newly checked literature claims; proposed layouts, narration, and experiments are recommendations.
