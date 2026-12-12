# Copyright 2026 luksgrin
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Evaluation harness for the figure prompts (phase 8). Not part of the package.

Runs the plotting agent's per-figure loop (``process_single_figure``) on a
figure plan through a real backend, with a hard cap on model calls, and
records per figure: model calls, code calls, critic rounds, render failures,
wall time, the printed size and the smallest printed font (measured from the
PDF with ``utils.figure_metrics``), plus the final image, PDF and source.

    uv run python spikes/figure_eval/run_eval.py --label before \\
        --outline path/to/outline.json --raw path/to/raw_materials \\
        --out /path/to/paper_output_phase8_figures --budget 45 \\
        --jobs diagram:tikz diagram:matplotlib plot:fig_training_dynamics_accuracy_curves \\
               plot:fig_ablation_warmstart_length_k

``--src DIR`` runs the code of another checkout (e.g. a snapshot of the
code before a change) while this harness and its measurement stay the same.
"""

import argparse
import base64
import importlib.util
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def load_metrics():
    spec = importlib.util.spec_from_file_location(
        "figure_metrics_eval", os.path.join(REPO, "utils", "figure_metrics.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--outline", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", nargs="+", required=True)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--model", default="sonnet")
    ap.add_argument("--backend", default="claude-code")
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--printed-width-cm", type=float, default=13.97)
    ap.add_argument("--src", default=None, help="code checkout to import from")
    ap.add_argument(
        "--template",
        default=os.path.join(REPO, "templates", "iclr2025"),
        help="LaTeX template the figures are sized for (if the code supports it)",
    )
    args = ap.parse_args()

    if args.src:
        sys.path.insert(0, os.path.abspath(args.src))
    else:
        sys.path.insert(0, REPO)
    metrics_mod = load_metrics()

    from methods.agents.plotting_agent import process_single_figure
    from utils import llm
    from utils.config import OrchestraConfig, activate

    import inspect

    extra = {}
    if "page_geometry" in inspect.signature(process_single_figure).parameters:
        from utils.figure_geometry import probe_page_geometry

        extra["page_geometry"] = probe_page_geometry(args.template)
        print("page geometry:", extra["page_geometry"], flush=True)
    # (older code has no figure sizing: nothing to pass)

    out_dir = os.path.join(args.out, args.label)
    os.makedirs(out_dir, exist_ok=True)

    class Budget(Exception):
        pass

    local = threading.local()

    class Counting:
        def __init__(self, inner):
            self.inner = inner
            self.name = "counted"
            self.capabilities = inner.capabilities
            self.default_parser = inner.default_parser
            self.requires_model = False
            self.calls = 0
            self.per_job = {}
            self.lock = threading.Lock()

        def generate(self, request, model):
            job = getattr(local, "job", "?")
            last = ""
            texts = [p.text for p in request.parts if p.kind == "text" and p.text]
            if texts:
                last = texts[-1]
            is_code = last.rstrip().endswith(
                ("Code:", "Return exactly one fenced code block and nothing else.")
            )
            with self.lock:
                if self.calls >= args.budget:
                    raise Budget(f"live-call budget of {args.budget} reached")
                self.calls += 1
                stats = self.per_job.setdefault(job, {"calls": 0, "code_calls": 0})
                stats["calls"] += 1
                stats["code_calls"] += int(is_code)
            return self.inner.generate(request, model)

        def generate_image(self, request, model):
            raise llm.CapabilityError("no image generation in this harness")

    counter = Counting(llm.get_backend(args.backend))
    llm.register_backend("counted", counter)
    activate(OrchestraConfig(source="phase8-eval"))
    model = llm.ModelSpec(args.model, "counted")

    plan = json.load(open(args.outline))["plotting_plan"]
    by_id = {p["figure_id"]: p for p in plan}
    diagram = [p for p in plan if p["plot_type"] == "diagram"][0]

    def run_job(indexed):
        index, job = indexed
        kind, arg = job.split(":", 1)
        fig = diagram if kind == "diagram" else by_id[arg]
        renderer = arg if kind == "diagram" else "matplotlib"
        name = (
            f"{fig['figure_id']}__{renderer}" if kind == "diagram" else fig["figure_id"]
        )
        if args.jobs.count(job) > 1:
            name += f"__{index}"
        local.job = name
        started = time.monotonic()
        error = None
        try:
            res = process_single_figure(
                fig,
                args.raw,
                model_name=model,
                image_model_name=False,
                max_critic_rounds=args.rounds,
                diagram_renderer=renderer,
                **extra,
            )
        except Exception as e:
            res, error = None, f"{type(e).__name__}: {e}"
        entry = {
            "job": name,
            "kind": kind,
            "renderer": renderer,
            **counter.per_job.get(name, {"calls": 0, "code_calls": 0}),
            "critic_rounds": len(res["critic_history"]) if res else None,
            "render_failures": res["render_failures"] if res else None,
            "render_attempts": res.get("render_attempts") if res else None,
            "legibility_fixes": res.get("legibility_fixes") if res else None,
            "seconds": round(time.monotonic() - started, 1),
            "error": error,
        }
        if res and res.get("base64_img"):
            with open(os.path.join(out_dir, name + ".jpg"), "wb") as f:
                f.write(base64.b64decode(res["base64_img"]))
        if res and res.get("pdf_bytes"):
            with open(os.path.join(out_dir, name + ".pdf"), "wb") as f:
                f.write(res["pdf_bytes"])
            if res.get("printed_width_cm"):
                # Drawn at print size: included at natural size, capped.
                m = metrics_mod.measure_pdf(
                    res["pdf_bytes"], max_width_cm=res["printed_width_cm"]
                )
            else:
                # Older code: included scaled to the full text width.
                m = metrics_mod.measure_pdf(res["pdf_bytes"], args.printed_width_cm)
            width = m.printed_width_cm
            entry.update(
                printed_width_cm=round(width, 2),
                drawn_cm=f"{m.width_cm:.1f} x {m.height_cm:.1f}",
                printed_height_cm=round(m.printed_height_cm, 1),
                min_font_pt=m.min_font_pt,
                small_spans=f"{m.small_spans}/{m.total_spans}",
            )
        if res and res.get("source_code"):
            ext = ".tex" if renderer == "tikz" else ".py"
            with open(os.path.join(out_dir, name + "_source" + ext), "w") as f:
                f.write(res["source_code"])
        if res:
            entry["critic_history"] = [
                h["suggestions"][:400] for h in res["critic_history"]
            ]
            entry["has_image"] = bool(res.get("base64_img"))
        print(
            json.dumps({k: v for k, v in entry.items() if k != "critic_history"}),
            flush=True,
        )
        return entry

    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        report = list(pool.map(run_job, enumerate(args.jobs)))
    summary = {"label": args.label, "total_calls": counter.calls, "figures": report}
    json.dump(summary, open(os.path.join(out_dir, "report.json"), "w"), indent=1)
    print("TOTAL LIVE CALLS:", counter.calls, flush=True)


if __name__ == "__main__":
    main()
