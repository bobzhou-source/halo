import json, sys
path, picks = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
rows = [json.loads(l) for l in open(path)]
for i in picks:
    r = rows[i]
    print(f"\n######## [{i}] id={r['id']} label={r['label']} p={r.get('probability')} stop={r.get('stop')} turns={r.get('turns')} calls={r.get('tool_calls')} ctx={r.get('context_tokens')}")
    q = r.get("question") or ""
    print("Q:", q[:300])
    for m in r["messages"]:
        if m["role"] == "assistant":
            rc = (m.get("reasoning_content") or "").replace("\n", " ")
            calls = [(c["function"]["name"], str(c["function"]["arguments"])[:90]) for c in m.get("tool_calls") or []]
            print(f"  A: think[{len(rc)}] {rc[:220]!r}" + (f" ... {rc[-160:]!r}" if len(rc) > 400 else ""))
            if calls: print("     calls:", calls)
            if m.get("content"): print("     content:", m["content"][-300:].replace("\n", " "))
        elif m["role"] == "tool":
            print(f"  T[{m['name']}] {m['content'][:150]!r}")
        else:
            print(f"  {m['role'].upper()}: {m['content'][:150]!r}")
