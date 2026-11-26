# Cluster runs

The full benchmark makes several long generations per two-stage question, so large models are best run on many nodes.
WellLogBench uses a **work queue on a shared filesystem**: every node runs a `worker` that serves the model locally and
claims work until the queue is empty. Nothing is tied to a particular scheduler.

```
            queue build                      worker (node 1)  ─┐
 run dir ─► queue/cells/*.json  ◄── claim ── worker (node 2)   ├─ each: start servers, claim cells, run, mark done, exit when drained
            queue/claims, done               worker (node N)  ─┘
                                             run --mode eval  ─► judges + scores
```

1. **Build the queue** once, anywhere (the selection, `--tokenizer`, `--max-model-len` and `--no-notes-union` are stored
   with the queue and used by every worker):

   ```bash
   welllogbench queue build --profile welllog-llm-grpo --run-dir /shared/runs/k2h7b --tokenizer /models/k2-horizon-7b-grpo
   ```

   One cell is one driver invocation; `--questions-per-cell 1` (default) balances load best.

2. **Start workers** on as many nodes as you like, at any time:

   ```bash
   # NVIDIA (vLLM >= 0.30): 8 servers, one GPU each, on an 8-GPU node
   welllogbench worker --run-dir /shared/runs/k2h7b --vllm-config nvidia/k2-horizon-7b-grpo \
       --model /models/k2-horizon-7b-grpo --replicas 8 --slots-per-server 4
   # AMD (ROCm), the paper's recipe: 4 servers x TP2 on an 8-GPU node
   welllogbench worker --run-dir /shared/runs/k2h7b --vllm-config configs/vllm/k2-horizon-7b-grpo.yaml \
       --model /models/k2-horizon-7b-grpo --replicas 4 --visible-devices-env HIP_VISIBLE_DEVICES
   # servers already running on the node (e.g. one data-parallel server per node)
   welllogbench worker --run-dir /shared/runs/k2h7b --endpoint http://localhost:8000/v1 --slots-per-server 32
   ```

   - `--vllm-config` builds each server's command from the config (GPUs per server = its `tensor_parallel_size`);
     `--serve-cmd "<template with {port} {gpus} {tp} {replica}>"` runs any other server; `--endpoint URL ...` uses
     servers that are already running.
   - Slurm: `scripts/cluster/slurm_workers.sbatch` (array job; edit the `#SBATCH` header):

     ```bash
     RUN=/shared/runs/k2h7b VLLM_CONFIG=configs/vllm/k2-horizon-7b-grpo.yaml MODEL=/models/k2-horizon-7b-grpo \
         sbatch --array=0-15 scripts/cluster/slurm_workers.sbatch
     ```

   - Other schedulers or plain machines: run the same `worker` command on each node (PBS job array, Kubernetes Job,
     an `ssh` loop).

3. **Watch**: `welllogbench queue status --run-dir /shared/runs/k2h7b` (cells done / failed / running / pending / exhausted,
   stage-2 finished).

4. **Retry**: `welllogbench queue requeue --run-dir R --failed` re-runs failed cells; for `welllog-llm-grpo`,
   `--stage1-rejects` regenerates the stage-1 of questions whose units failed the stage-2 gates (do this once). Then start
   workers again.

5. **Evaluate** from any machine with access to the run directory:

   ```bash
   welllogbench run --run-dir /shared/runs/k2h7b --mode eval --judge-mode batch --numerical-endpoint http://judge:8001/v1
   welllogbench run --run-dir /shared/runs/k2h7b --mode eval --judge-mode batch-collect --numerical-endpoint http://judge:8001/v1
   welllogbench submit-file --run-dir /shared/runs/k2h7b
   ```

## Fault tolerance

- Claims carry a heartbeat; a claim whose heartbeat is older than `--stale-minutes` (default 30) is taken over by another
  worker, so killed or pre-empted nodes lose no work. Each cell runs at most `--max-attempts` (default 3) times.
- A worker whose servers never answer exits with code **41**; resubmit it on another node.
- A worker exits when no cell is pending or running anywhere, so array tasks release their nodes as the queue drains.
- With an external stage-2 (`welllog-llm-grpo`), any worker runs the stage-2 of a question once its stage-1 units exist,
  under a per-question lock.
- Drivers resume from their own output files, so re-running a cell only fills in missing answers.

## Sizing

Serve with at least the profile's context length (262,144), or pass a smaller `--max-model-len` to `queue build`; the
drivers trim the context to fit `max_model_len` minus the reserved generation tokens. For small models use several
replicas per node (e.g. 4 × TP2 on 8 GPUs) and raise `--slots-per-server` (cells in flight per server, default 4). On
NVIDIA GPUs one K2-Horizon copy per GPU works well, either as `--replicas 8` or as one server with `data_parallel_size 8`
behind one port (then about 4 slots per GPU, e.g. `--slots-per-server 32`).

Your own wells (`welllogbench wells`) run the same way: pass their data root with `--data` to `queue build` and `worker`.
