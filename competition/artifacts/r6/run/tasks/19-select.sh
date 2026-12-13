. /home/qzhou29/halo-cc-news/r4-training/r6/env.sh
. $R/r6/evals.sh
# Pre-registered: the lowest dev300 Brier of the four main candidates; the permuted arm trains to the same step.
python3 - "$E" > $E/best.tmp <<"PY"
import json, sys
names = ("main-63", "main-63-ema", "main-126", "main-126-ema")
scores = {n: json.load(open(f"{sys.argv[1]}/dev-{n}/{n}/metrics.json"))["brier"] for n in names}
name = min(scores, key=scores.get)
print(name, name.split("-")[1], "ema" if name.endswith("-ema") else "raw")
json.dump(scores, open(f"{sys.argv[1]}/dev-selection.json", "w"), indent=1)
PY
read name s kind < $E/best.tmp
echo $s > $R/r6/stop-train-permuted
mv $E/best.tmp $E/best.txt
cat $E/best.txt $E/dev-selection.json
