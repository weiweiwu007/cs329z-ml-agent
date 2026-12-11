# Lab scripts

Every script used to run, monitor and analyze the reported studies on a shared 10-GPU server.
Paths are fixed to that server (`/local/weiwei/rsi`), so they are a record of what was done, not
a tool to run as is. To run the agent yourself, use the commands in the main README.
`curve_snap.py` and `only_snap.py` have no fixed paths and work anywhere.

| What | Scripts |
|---|---|
| Start a round of studies | `start_r4.sh` to `start_r10.sh`, `start_m.sh`, `start_short.sh`, `round.sh`, `round2.sh`, `round5.sh`, `round5lite.sh`, `full.sh`, `extend.sh`, `lora.sh`, `run.sh`, `env.sh` |
| Study, then exams, ablations and figures | `pipeline.sh` to `pipeline5.sh`, `pipeline5lite.sh`, `ablate_later.sh`, `cancel_abl.sh`, `redo.sh` |
| Extra exams | `catchup.sh` (baseline with three runs), `curve.sh` and `curve_snap.py` (exam after K practice rollouts), `only.sh` and `only_snap.py` (exam with a single note), `strip.sh` and `strip_snap.py` (playbook with its numbers removed) |
| One job per free GPU | `job5.sh`, `job.sh`, `job.v1.sh`, `pjob.sh`, `hold.sh`, `idle.sh`, `guard.sh`, `share_done.sh`, `stop_study.sh` |
| Checks while running | `health.sh`, `st.sh`, `foreign.sh` (other jobs on my GPUs), `speed.py` and `cutscan.py` (runs slowed or cut by the time limit), `dist.py`, `ablcheck.py`, `setcmp.py`, `look.py`, `pb.py` |
| Summaries | `sum.py`, `sum2.py`, `sum3.py`, `curvetab.py`, `striptab.py` |
| Probes without an LLM, to choose the limits | `probe.py`, `probes1.sh`, `probes2.sh`, `probes3.sh` |
| Result tables and figures | `rank.py`, `finalfig.py`, `curvefig.py`, `catchfig.py`, `ablfig.py`, `onlyfig.py`, `specfig.py`, `settab.py`, `numfig.py` |

`start_r10.sh` started the final version (`RSI_OPTS=explore=1`, 24 rollouts of 3 training runs);
the earlier `start_r*.sh` scripts are the versions tried before it.
