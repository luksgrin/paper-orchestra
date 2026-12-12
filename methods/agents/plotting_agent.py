# Copyright 2026 Google LLC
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

import os
import json
import base64
import concurrent.futures

from utils.common_utils import load_md_file
from utils.config import active_config, model_for
from utils.figure_geometry import PageGeometry, figure_size
from utils.paper_banana_utils import (
    retrieve_few_shot_examples,
    predict_figure_content,
    style_figure_content,
    render_figure,
    critique_and_revise_figure,
    generate_figure_caption,
)


def process_single_figure(
    fig_plan,
    raw_materials_dir,
    model_name=None,
    image_model_name=None,
    max_critic_rounds=2,
    reference_dir=None,
    diagram_renderer=None,
    page_geometry=None,
):
    """Plans, renders, critiques and captions one figure.

    ``page_geometry``: the paper's text and column widths
    (``utils.figure_geometry``); the figure is designed for and measured at
    its printed size there.

    ``model_name`` None means the configured "plotting" role.
    ``image_model_name`` None means the configured [image] model, False
    means image generation is off. With it off, a figure planned as a
    diagram is drawn from model-written code by ``diagram_renderer``
    ("matplotlib" or "tikz"; None = [plotting] diagram_renderer).
    """
    model_name = model_for("plotting", model_name)
    image_model_name = resolve_image_model(image_model_name)
    diagram_renderer = diagram_renderer or active_config().diagram_renderer_name()
    print(f"Processing figure: {fig_plan.get('figure_id', 'Unknown')}")
    title = fig_plan.get("title", "")
    plot_type = fig_plan.get("plot_type", "").lower()
    data_source_str = fig_plan.get("data_source", "").lower()
    objective = fig_plan.get("objective", "")
    aspect_ratio = fig_plan.get("aspect_ratio", "16:9")

    if plot_type not in ["plot", "diagram"]:
        task_name = "plot" if "chart" in plot_type or "plot" in plot_type else "diagram"
    else:
        task_name = plot_type

    # A diagram without an image model is drawn from code.
    code_rendered = task_name == "diagram" and image_model_name is False
    # Printed size (from the template) that code-drawn figures are designed
    # for and measured at; an image model's raster output is not measured.
    page_geometry = page_geometry or PageGeometry()
    print_size = figure_size(page_geometry, task_name, aspect_ratio)
    measurable = task_name == "plot" or code_rendered
    if code_rendered:
        print(
            f"[{fig_plan.get('figure_id', 'Unknown')}] Diagram drawn from code "
            f"({diagram_renderer}); no image-generation model is configured."
        )

    # Gather raw material
    raw_content = ""
    for filename in os.listdir(raw_materials_dir):
        if not filename.endswith(".md"):
            continue

        match = False
        filename_lower = filename.lower()
        if "idea" in data_source_str and "idea" in filename_lower:
            match = True
        if "experiment" in data_source_str and "experiment" in filename_lower:
            match = True

        if match or filename_lower in data_source_str:
            filepath = os.path.join(raw_materials_dir, filename)
            raw_content += f"\n--- {filename} ---\n"
            raw_content += load_md_file(filepath)

    if not raw_content:
        for filename in ["experimental_log.md", "idea_sparse.md"]:
            filepath = os.path.join(raw_materials_dir, filename)
            if os.path.exists(filepath):
                raw_content += f"\n--- {filename} ---\n"
                raw_content += load_md_file(filepath)

    # 1. Retrieve few-shot examples
    print(f"[{fig_plan.get('figure_id', 'Unknown')}] Retrieving few-shot examples...")
    visual_intent = f"Title: {title}\nObjective: {objective}"
    examples = retrieve_few_shot_examples(
        task_name=task_name,
        raw_content=raw_content,
        description=visual_intent,
        model_name=model_name,
        reference_dir=reference_dir,
    )

    # 2. Plan/Predict Content
    print(f"[{fig_plan.get('figure_id', 'Unknown')}] Planning figure content...")
    figure_desc = predict_figure_content(
        task_name=task_name,
        raw_content=raw_content,
        description=visual_intent,
        examples=examples,
        model_name=model_name,
        reference_dir=reference_dir,
        code_rendered=code_rendered,
        print_size=print_size if measurable else None,
    )

    # 3. Stylist Refinement
    print(f"[{fig_plan.get('figure_id', 'Unknown')}] Styling figure content...")
    styled_figure_desc = style_figure_content(
        task_name=task_name,
        raw_content=raw_content,
        description=visual_intent,
        figure_desc=figure_desc,
        model_name=model_name,
        reference_dir=reference_dir,
        code_rendered=code_rendered,
        print_size=print_size if measurable else None,
    )

    # 4. Initial Generation
    fig_id = fig_plan.get("figure_id", "Unknown")
    print(
        f"[{fig_id}] Generating initial visual: {print_size.width_cm:.1f} x "
        f"{print_size.height_cm:.1f} cm at print size..."
    )
    render_failures = 0
    render_attempts = 0
    legibility_fixes = 0

    def render(description, previous=None):
        nonlocal render_failures, render_attempts
        render_attempts += 1
        result = render_figure(
            task_name=task_name,
            figure_description=description,
            model_name=model_name,
            image_model_name=image_model_name,
            aspect_ratio=aspect_ratio,
            diagram_renderer=diagram_renderer,
            previous=previous,
            print_size=print_size if measurable else None,
            geometry=page_geometry,
        )
        render_failures += 0 if result.ok else 1
        return result

    def render_and_fix(description, previous=None):
        """A rendering, plus one fix attempt when it failed or has measured
        defects (too-small text): the model gets its code and the problem.
        The better of the two is returned. At most two code calls."""
        nonlocal legibility_fixes
        result = render(description, previous)
        if result.problem and result.source:
            legibility_fixes += 0 if result.error else 1
            print(f"[{fig_id}] Fixing: {result.problem[:200]}")
            fixed = render(description, result)
            result = best(result, fixed)
        return result

    # ``good``: the best rendering so far and the description it was drawn
    # from. It is what the critic judges, what the caption describes and
    # what goes into the paper. A revision replaces it only if it is not
    # worse: a failed rendering, or one that is no longer legible at print
    # size when the previous one was, is discarded.
    first = render_and_fix(styled_figure_desc)
    good = first if first.ok else None
    good_description = styled_figure_desc if first.ok else None
    current_description = styled_figure_desc
    last = first  # the latest attempt (reported to the critic if discarded)

    # 5. Critic Iteration
    critic_history = []
    for round_idx in range(max_critic_rounds):
        print(f"[{fig_id}] Running critic round {round_idx + 1}/{max_critic_rounds}...")
        try:
            note = None
            if last is not good and last.problem:
                note = (
                    last.error
                    if last.error
                    else "The revision rendered but was discarded: "
                    + " ".join(last.defects)
                )
            revised_desc, suggestions = critique_and_revise_figure(
                task_name=task_name,
                raw_content=raw_content,
                description=visual_intent,
                figure_desc=good_description if good else current_description,
                base64_image=good.image_b64 if good else None,
                round_idx=round_idx,
                model_name=model_name,
                render_error=note,
                measurements=measurements_text(good, print_size) if good else None,
            )

            critic_history.append(
                {
                    "round": round_idx,
                    "suggestions": suggestions,
                    "revised_description": revised_desc,
                }
            )

            if suggestions.strip() == "No changes needed.":
                print(
                    f"[{fig_id}] Critic round {round_idx + 1}: No changes needed. Finishing refinement."
                )
                break

            print(
                f"[{fig_id}] Critic round {round_idx + 1}: Changes needed. Re-generating based on suggestions..."
            )
            current_description = revised_desc
            last = render_and_fix(current_description, previous=None)
            if good is None or tier(last) >= tier(good):
                if last.ok:
                    good, good_description = last, current_description
            else:
                print(
                    f"[{fig_id}] Keeping the previous version: the revision "
                    + ("failed to render." if not last.ok else "is less legible.")
                )
        except Exception as e:
            print(f"[ERROR in {fig_id} Critic Round {round_idx + 1}]: {e}")
            break

    if good is None:
        # Nothing ever rendered: no caption call; the figure is dropped by
        # PlottingAgent.run with a warning.
        caption = ""
        current_description = current_description or ""
    else:
        print(f"[{fig_id}] Generating caption...")
        caption = generate_figure_caption(
            task_name=task_name,
            raw_content=raw_content,
            description=visual_intent,
            figure_desc=good_description,
            base64_image=good.image_b64,
            model_name=model_name,
        )
        current_description = good_description

    clean_description = current_description
    if "Detailed Description:" in clean_description:
        clean_description = clean_description.replace(
            "Detailed Description:", ""
        ).strip()
    if "**Detailed Description:**" in clean_description:
        clean_description = clean_description.replace(
            "**Detailed Description:**", ""
        ).strip()

    print(f"[{fig_plan.get('figure_id', 'Unknown')}] Figure processing complete.")
    return {
        "figure_id": fig_plan.get("figure_id"),
        "title": title,
        "task_name": task_name,
        "description": clean_description,
        "caption": caption,
        "aspect_ratio": aspect_ratio,
        "critic_history": critic_history,
        "renderer": (
            diagram_renderer
            if code_rendered
            else ("image_model" if task_name == "diagram" else "matplotlib")
        ),
        "render_failures": render_failures,
        "render_attempts": render_attempts,
        "legibility_fixes": legibility_fixes,
        "printed_width_cm": print_size.width_cm if measurable else None,
        "placement": print_size.placement,
        "min_font_pt": (
            good.metrics.min_font_pt if good is not None and good.metrics else None
        ),
        "base64_img": good.image_b64 if good else None,
        # Not written to plotting_results.json (see PlottingAgent.run).
        "pdf_bytes": good.pdf_bytes if good else None,
        "source_code": good.source if good else None,
    }


def tier(result):
    """Rank of a rendering: failed < rendered with defects < clean."""
    if result is None or not result.ok:
        return 0
    return 1 if result.defects else 2


def best(a, b):
    """The better of two renderings (``b`` on a tie: it is the newer)."""
    key_a = (tier(a), getattr(a.metrics, "min_font_pt", None) or 0)
    key_b = (tier(b), getattr(b.metrics, "min_font_pt", None) or 0)
    return a if key_a > key_b else b


def measurements_text(result, print_size) -> str:
    m = result.metrics
    if m is None:
        return f"target {print_size.width_cm:.1f} x {print_size.height_cm:.1f} cm"
    smallest = "no text found" if m.min_font_pt is None else f"{m.min_font_pt:.1f} pt"
    return (
        f"printed {m.printed_width_cm:.1f} x {m.printed_height_cm:.1f} cm "
        f"(target {print_size.width_cm:.1f} x {print_size.height_cm:.1f} cm); "
        f"smallest text {smallest} (minimum {print_size.min_font_pt:.0f} pt)."
    )


def resolve_image_model(image_model_name):
    """None -> the configured image model, or False when image generation is
    off; anything else is returned as is (False = off)."""
    if image_model_name is None:
        spec = active_config().image_spec()
        return spec if spec is not None else False
    return image_model_name


class PlottingAgent:
    def __init__(
        self,
        model_name: str = None,
        image_model_name=None,
        max_critic_rounds: int = 2,
        reference_dir: str = None,
        diagram_renderer: str = None,
        page_geometry: PageGeometry = None,
    ):
        # page_geometry: the paper's text/column widths that figures are
        # sized for (None: a single-column default, 13.97 cm).
        # None: the configured "plotting" role, [image] model and diagram
        # renderer; image_model_name=False turns image generation off (and
        # diagrams are then drawn from code).
        self.model_name = model_for("plotting", model_name)
        self.image_model_name = resolve_image_model(image_model_name)
        self.max_critic_rounds = max_critic_rounds
        self.reference_dir = reference_dir
        self.diagram_renderer = (
            diagram_renderer or active_config().diagram_renderer_name()
        )
        self.page_geometry = page_geometry or PageGeometry()

    def run(
        self,
        outline_json_path: str,
        raw_materials_dir: str,
        output_filepath: str = None,
    ):
        with open(outline_json_path, "r", encoding="utf-8") as f:
            outline_data = json.load(f)

        plotting_plan = outline_data.get("plotting_plan", [])

        results_by_index = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = {
                executor.submit(
                    process_single_figure,
                    plan,
                    raw_materials_dir,
                    self.model_name,
                    self.image_model_name,
                    self.max_critic_rounds,
                    self.reference_dir,
                    self.diagram_renderer,
                    self.page_geometry,
                ): (idx, plan)
                for idx, plan in enumerate(plotting_plan)
            }
            for future in concurrent.futures.as_completed(futures):
                idx, plan = futures[future]
                try:
                    results_by_index[idx] = future.result()
                except Exception as e:
                    import traceback

                    print(f"[ERROR] Failed processing {plan.get('figure_id')}: {e}")
                    traceback.print_exc()
        # Keep the plan's order (not completion order) so downstream prompts
        # are identical on every run and a resumed run replays from the cache.
        # Skipped figures (None) are left out.
        results = [
            results_by_index[i]
            for i in sorted(results_by_index)
            if results_by_index[i] is not None
        ]

        if output_filepath:
            output_dir = os.path.dirname(output_filepath)
            os.makedirs(output_dir, exist_ok=True)
            figures_dir = os.path.join(output_dir, "figures")
            os.makedirs(figures_dir, exist_ok=True)

            for res in results:
                fig_id_clean = res["figure_id"].replace(" ", "_").lower()
                if res.get("base64_img"):
                    img_path = os.path.join(figures_dir, f"{fig_id_clean}.jpg")
                    try:
                        with open(img_path, "wb") as fh:
                            fh.write(base64.b64decode(res["base64_img"]))
                        print(f"Saved {img_path}")
                        res["image_path"] = f"figures/{fig_id_clean}.jpg"
                        if res.get("pdf_bytes"):
                            # Vector version for the paper; the JPEG stays as
                            # the preview that models look at.
                            pdf_path = os.path.join(figures_dir, f"{fig_id_clean}.pdf")
                            with open(pdf_path, "wb") as fh:
                                fh.write(res["pdf_bytes"])
                            res["preview_path"] = res["image_path"]
                            res["image_path"] = f"figures/{fig_id_clean}.pdf"
                    except Exception as e:
                        print(f"Failed to save image {fig_id_clean}: {e}")
                else:
                    print(
                        f"WARNING: figure '{res['figure_id']}' could not be "
                        "rendered; the paper is written without it."
                    )
                if res.get("source_code") and res.get("image_path"):
                    ext = ".tex" if res.get("renderer") == "tikz" else ".py"
                    src_path = os.path.join(figures_dir, f"{fig_id_clean}_source{ext}")
                    with open(src_path, "w", encoding="utf-8") as fh:
                        fh.write(res["source_code"])
                    res["source_path"] = f"figures/{fig_id_clean}_source{ext}"

                for key in ("base64_img", "pdf_bytes", "source_code"):
                    res.pop(key, None)

            with open(output_filepath, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=4)

        return results
