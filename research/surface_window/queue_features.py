"""Run pending score tranches locally under a bounded process pool."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time
from data import OUT, POINTS, point_dir


def execute(idx, split, stage):
    module = "features" if stage=="features" else "alternatives"
    with (OUT/"logs"/f"{module}_{idx}_{split}").open("w") as log:
        subprocess.run([sys.executable,str(Path(__file__).with_name(module+".py")),str(idx),split],
                       stdout=log, stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":
    jobs={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending=[(idx,split,stage) for split in ("train","select","augment","cal","audit","confirm")
                 for idx in (0,3,6,1,4,7,2,5,8)
                 for stage in (("features","alt") if split in ("augment","confirm") else ("alt",))]
        while pending or jobs:
            for task,job in list(jobs.items()):
                if job.done():
                    job.result()
                    del jobs[task]
            for task in list(pending):
                idx, split, stage=task
                root=point_dir(*POINTS[idx])
                if (root/f"{split}_{stage}.npz").exists():
                    pending.remove(task)
                    continue
                if len(jobs)>=3:
                    break
                dependency = root/(f"{split}.npz" if stage=="features" else f"{split}_features.npz")
                if dependency.exists():
                    jobs[task]=pool.submit(execute,*task)
                    pending.remove(task)
            time.sleep(3)
