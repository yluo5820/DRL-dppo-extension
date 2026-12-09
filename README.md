<h1>One-step DPPO on Robomimic Square</h1>

<p><a href="docs/ONE_STEP_DPPO.html">Standalone HTML report</a></p>

<p>The distilled policy generated action chunks <strong>115× faster</strong> and solved <strong>75.0%</strong> of episodes on each of two paired test sets.</p>
<h2>Results</h2>
<table aria-label="Square success rates and policy inference latency">
  <thead>
    <tr><th scope="col">Measure</th><th scope="col">DPPO</th><th scope="col">One-step</th></tr>
  </thead>
  <tbody>
    <tr><th scope="row">Development set (500 episodes)</th><td>69.4%</td><td>75.0%</td></tr>
    <tr><th scope="row">Fresh test set (500 episodes)</th><td>74.2%</td><td>75.0%</td></tr>
    <tr><th scope="row">Median time per action chunk</th><td>7.80 ms</td><td>0.068 ms</td></tr>
  </tbody>
</table>
<p><small>Latency measures policy inference at batch size one on the same RTX PRO 6000 GPU.</small></p>
<h2>What changed</h2>
<p><strong>Original DPPO.</strong> We fine-tuned the released Square checkpoint with PPO for 2.16M simulator steps and froze it as the teacher. It uses 20 denoising steps to generate four actions, with the last 10 fine-tuned.</p>
<p><strong>One-step student.</strong> A similarly sized network takes the same robot state and a noise sample and produces all four actions in one pass. It matches 16 student chunks to 16 teacher chunks per state using a two-way nearest-neighbor loss (Chamfer loss). Rollouts become increasingly student-led so the teacher can label states the student actually visits. Later rounds scale the action dimensions in the loss, and the final round keeps states through first success.</p>
<h2>What the comparison shows</h2>
<p>Both policies used the same starts, observation inputs, normalization, action timing, episode limit, and success rule. The student collected about 416,000 extra simulator steps for distillation and used only teacher-generated action labels. This is a matched deployment comparison with different training budgets.</p>
<p>On the fresh set, the gain was 0.8 percentage points, with a paired 95% interval of −4.0 to +5.6 points. A success-rate improvement remains uncertain given this interval and the single trained teacher–student pair.</p>

<p><a href="https://arxiv.org/html/2603.09415v1">From Flow to One Step</a> · <a href="scripts/train_square_teacher.sh">Teacher recipe</a> · <a href="scripts/distill_square.py">Distillation code</a> · <a href="scripts/audit_checkpoints.py">Paired evaluator</a></p>

## Reproduce

Use Linux with an NVIDIA GPU and the [Robomimic environment](environment/README.md).
From the repository root, fetch the pinned DPPO source before setting up the environment.

```bash
python3 scripts/setup_upstream.py
```

With the environment active, run the seed-0 teacher and the student with the fresh evaluation set.

```bash
source scripts/paths.sh
bash scripts/train_square_teacher.sh "$DPPO_LOG_DIR/square-teacher"
python scripts/distill_square.py --teacher "$DPPO_LOG_DIR/square-teacher/checkpoint/state_30.pt" \
  --aggregate --env-seed 740000 --output "$DPPO_LOG_DIR/square-one-step"
```

The distillation run saves `student.pt`, paired episode results, and `summary.json`.
Use `--env-seed 700000` and a fresh output directory to reproduce the first set.
