"""waitjobs.py MAX_SECONDS HF_JOB_ID... [--mn5 ID...]: block until every named job is finished or MAX_SECONDS pass;
print the final states. HF_TOKEN must be in the environment."""
import subprocess, sys, time
from huggingface_hub import HfApi
args = sys.argv[1:]; limit = float(args.pop(0))
mn5 = args[args.index("--mn5") + 1:] if "--mn5" in args else []
hf = args[: args.index("--mn5")] if "--mn5" in args else args
api = HfApi(); t0 = time.time()
while True:
    states = {j: api.inspect_job(job_id=j).status.stage for j in hf}
    if mn5:
        out = subprocess.run(["ssh", "-o", "BatchMode=yes", "marenostrum", "sacct -n -X -P -o jobid,state -j " + ",".join(mn5)],
                             capture_output=True, text=True, timeout=60).stdout
        states |= {l.split("|")[0]: l.split("|")[1] for l in out.split() if "|" in l}
    live = [j for j, s in states.items() if s in ("RUNNING", "SCHEDULING", "PENDING", "STARTING") or s.startswith("PENDING") or s == "RUNNING"]
    if not live or time.time() - t0 > limit:
        print(states, f"{time.time() - t0:.0f}s"); break
    time.sleep(30)
