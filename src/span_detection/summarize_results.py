import json, glob
from pathlib import Path

for p in sorted(glob.glob("experiments/results/span_*_a*.json")):
    d = json.loads(Path(p).read_text(encoding="utf-8"))
    for ep in d.get("history", []):
        m0 = ep["val"]["default_05"]
        mt = ep["val"]["tuned_dev"]
        if d["dataset"] == "psiloqa":
            print(
                f"{d['dataset']:8s} {d['name']:20s} ep{ep['epoch']} "
                f"def05 IoU={m0['mean_iou']*100:5.2f} AP={m0['mean_ap']*100:5.2f} gap={m0['ap_minus_iou']*100:5.2f} w4={m0['weak4_iou']*100:5.2f} "
                f"|| tuned({mt['threshold']:.2f}) IoU={mt['mean_iou']*100:5.2f} w4={mt['weak4_iou']*100:5.2f} frag={mt['short_span_frag_rate']*100:5.2f}"
            )
        else:
            print(
                f"{d['dataset']:8s} {d['name']:20s} ep{ep['epoch']} "
                f"def05 F1={m0['span_f1']*100:5.2f} P={m0['span_precision']*100:5.2f} R={m0['span_recall']*100:5.2f} Ex={m0['example_f1']*100:5.2f} "
                f"|| tuned({mt['threshold']:.2f}) F1={mt['span_f1']*100:5.2f} P={mt['span_precision']*100:5.2f} R={mt['span_recall']*100:5.2f} "
                f"Summ={mt['per_task']['Summary']['span_f1']*100:5.2f} Q75={mt['long_ctx_span_f1']*100:5.2f} "
                f"C_R={mt['conflict_char_recall']*100:5.2f} B_R={mt['baseless_char_recall']*100:5.2f}"
            )
