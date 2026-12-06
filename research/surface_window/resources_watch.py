"""Record local campaign RSS and machine-wide MemAvailable while the audit finishes."""
import csv
from datetime import datetime,timezone
from pathlib import Path
import time
from data import OUT

log=OUT/"resource_samples.csv"
with log.open("a",buffering=1) as f:
    w=csv.writer(f)
    if f.tell()==0:
        w.writerow(["utc","campaign_rss_sum_KiB","workers","system_available_KiB","system_swap_free_KiB"])
    while not (OUT/"completed.json").exists():
        rss=[]
        for path in Path("/proc").glob("[0-9]*/cmdline"):
            try:
                cmd=path.read_bytes().split(b"\0")
                if b"python" not in cmd[0] or len(cmd)<2 or b"surface_window/" not in cmd[1]:
                    continue
                status=(path.parent/"status").read_text().splitlines()
                rss.append(int(next(k for k in status if k.startswith("VmRSS:")).split()[1]))
            except (OSError,StopIteration):
                continue
        mem={line.split(":")[0]:int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()}
        w.writerow([datetime.now(timezone.utc).isoformat(),sum(rss),len(rss),mem["MemAvailable"],mem["SwapFree"]])
        time.sleep(15)
