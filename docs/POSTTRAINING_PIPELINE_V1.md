# UniAD takeover post-training

## Round directories and commands
The active B training data lives by student anchor in
data/posttraining/b/round-01/, round-02/, and so on. Each round contains:

- source.pth: the exact input student checkpoint for this round;
- pool.json: accepted episode identities, source-model SHA, Teacher/collector provenance, result and raw hashes;
- episodes/<episode_id>/: the actual immutable raw files admitted for this round;
- datasets/<dataset_id>/: prepared feature/target arrays, sample index and frozen manifest;
- checkpoints/<run_id>/: full native imitation/preference weights for this round.

Admission hardlinks the complete raw episode into the round directory after verifying
its training inputs and completed route. This adds no second payload on the
same filesystem. The original collector raw path remains for its immutable
experiment claim. Experiments keep the closed-loop logs and formal score;
pool.json binds the result by path and hash.

After each two-worker collection batch, admit each useful episode separately:

~~~bash
bash scripts/onsite.sh posttraining --mode pool-add --round-index 1 \\\n  --episode /data/onsite2026-track10-uniad/data/raw/posttraining_v1/batches/stage1/b/BATCH/SCENE/episodes/EPISODE
~~~

Prepare a frozen dataset and train it:

~~~bash
bash scripts/onsite.sh posttraining --mode prepare --round-index 1 --dataset-id DATASET_ID
bash scripts/onsite.sh posttraining --mode train --round-index 1 --dataset-id DATASET_ID --run-id RUN_ID
~~~

--mode full combines prepare and train. Round 1 defaults to official M0;
later rounds require an explicit --checkpoint for the previous selected student.
Preparation uses pools 1..N for imitation and only pool N for preference.
The prepared manifest freezes exact raw IDs, hashes, sample counts and pool
file hashes. Later pool appends do not change a prepared dataset.

## Data and scope
The online agent records planning_attn_256 immediately after planning_head.attn_module. The only trainable module is the original planning_head.reg_branch (Linear(256,256), ReLU, Linear(256,12)); cumulative XY increments produce six future points. Every other parameter stays identical. Online temporal perception has already been computed when the feature was captured. Epochs do not replay images, BEV, tracking, motion or occupancy.

Validate consumed raw file SHA-256, exact world frame/time, actual Teacher authority and the frozen producer checkpoint. A different checkpoint may supply cached features only if every tensor outside reg_branch is identical. Missing features fail explicitly; no hidden full-network fallback or estimated temporal input is used.

The target is the exact six-point Teacher command executed through the unchanged UniAD PID in the same frame. Teacher uses the Student's current speed, original navigation point and incoming PID history. Candidate previews and privileged self-collision forecasts use the same native PID on isolated controller state; forecasts regenerate the Teacher command at each predicted pose from its private route; only the chosen controller state is committed. Common forward/right coordinates are swapped to native right/forward coordinates, with samples at 0.5 through 3 seconds. Replay every recorded command against its input/history and require the recorded control to match.

All six commanded points exist even at the end of a two-second intervention. They do not require future Teacher-controlled frames. Actual-motion annotations remain physical supervision; they are not substituted for the planning command. Reject explicit failed Teacher clips with collision, offroad, terminal stuck or actual TRAFFIC_LIGHT_INFRACTION events inside that clip. A predicted red_light_violation takeover trigger is valid training context and is not an actual Teacher failure; actual Student events outside Teacher windows do not reject those windows. This temporal filter does not claim causal attribution across authority boundaries. The old actual-future target loader and constant-control projection are removed from this active path, and old prepared datasets fail the current schema/source contract.

## Training
1. Aggregate selected takeovers and optimize masked XY imitation MSE with true shuffled minibatches.
2. Continue on the explicitly selected current round with a continuous Gaussian preference objective. The losing trajectory is the latest model mean, detached at each update.

For each sample, E is mean squared XY error over valid points. With fixed sigma, current-mode NLL has zero distance and the preference loss is:
softplus(margin + beta * E / (2 sigma²)) - softplus(margin).

This adapts the expert/current-policy preference idea from [TakeAD](https://arxiv.org/html/2512.17370v1). For single-mode UniAD it is difficulty-weighted regression, not the paper's categorical SimPO or reactive control architecture. No original-demonstration corpus is silently added. Collect B routes two at a time with the existing two-worker collector. Round 1
is anchored to official M0 and may accept verified useful M0 takeover episodes
from different Teacher/takeover revisions. Repair generic failures and retry
rejected routes without discarding earlier accepted raw. Later rounds anchor
the previous selected student, collect new interventions in their own
directories, aggregate accepted rounds for imitation, and use only the current
round for preference. More epochs on unchanged data are not another DAgger
iteration.

Log phase-selection and full-dataset MSE and masked ADE every epoch, per-horizon coverage, minibatch loss, gradient norm and wall time. Preserve the best imitation and preference candidates only. Checkpoint selection uses training error for this explicitly requested overfit pilot; it is not held-out validation. Do not report generalization from these data.

## Artifacts and evaluation
Prepared arrays, sample identities and source hashes belong in data/posttraining/b/round-NN/datasets/DATASET_ID. The shared RunPaths owns training runtime/results/report/logs, and the checkpoint registry owns full original-format weights. Export/reload proves all non-regression tensors unchanged.

Pure-student evaluation uses the existing closed-loop workflow with drive-mode uniad, takeover-mode off and collection disabled. Original occupancy collision optimization and PID remain unchanged. Compare competition_v1 OnSite score, completion, collision, comfort and progress; b2d_proxy is diagnostic only. Teacher-assisted collection scores do not demonstrate trained-student improvement.

Use the user's preserved twenty-scene M0 competition_v1 results under data/external/onsite/b/m0-optimized-20260925, without rerunning M0. Keep score variance and any route-input differences explicit when interpreting the comparison. Checkpoints remain candidates; an overfit pilot does not automatically promote a submission or establish B-wide improvement.
