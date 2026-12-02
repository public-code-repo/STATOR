import re
import sys
from collections import defaultdict

FIELDS = ("imp_attr_ms", "imp_obj_ms", "cuda_import_ms", "cuda_map_ms")
acc = defaultdict(lambda: defaultdict(list))
bad = defaultdict(int)
for line in open(sys.argv[1]):
    if "kind=rep" not in line or "role=exporter" not in line:
        continue
    kv = dict(re.findall(r"(\w+)=(\S+)", line))
    size = int(kv["size"]) >> 20
    if kv.get("map_err", "").startswith("cudaSuccess") and int(kv.get("verify_bad", "0")) == 0:
        rep = int(kv["rep"])
        acc[size][rep].append(sum(float(kv[f]) for f in FIELDS))
        acc[size]["objs"] = int(kv["objs"])
    else:
        bad[size] += 1
print("granule_mib,objects,runs,failed,attach_ms,attach_us_per_object,second_attach_ms")
for size in sorted(acc):
    first, second = acc[size][0], acc[size][1]
    objs = acc[size]["objs"]
    mean = sum(first) / len(first)
    print(f"{size},{objs},{len(first)},{bad[size]},{mean:.3f},{mean * 1000 / objs:.1f},"
          f"{sum(second) / len(second):.3f}")
