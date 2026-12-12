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
import traceback
import json
import shutil

from utils.config import model_for
from utils.latex_checks import (
    apply_edits,
    find_latex_problems,
    sized_figure_names,
    strip_figure_scaling,
    numbered,
    problem_lines,
    read_log_errors,
    template_macros_summary,
)
from utils.pdf_utils import compile_latex, load_paper, pdf_to_grid_images
from utils import llm
from utils.llm import (
    LLMRequest,
    Part,
    parse_gemini_json_latex_response,
    parse_gemini_json_results,
)

from autoraters.agent_review import (
    ReviewUnavailableError,
    perform_review_agentreview,
)

from methods.prompts.content_refinement_agent import (
    content_refinement_agent_system_prompt,
    format_fix_system_prompt,
    format_review_system_prompt,
    latex_repair_system_prompt,
)

# Outcomes that count as "no gain" for refinement_patience.
_NO_GAIN = ("ACCEPTED_NEUTRAL_IMPROVEMENT",)


class ContentRefinementAgent:
    def __init__(
        self,
        experimental_log_path: str,
        citation_map_path: str,
        guidelines_path: str,
        model_name: str = None,
        max_reflections: int = 3,
        work_dir: str = "./paper_workspace",
        refinement_patience: int = None,
    ):
        """
        Agent responsible for refining a paper by dynamically generating reviews
        and addressing feedback in a loop.

        ``refinement_patience`` (None: off, the original behavior) stops the
        loop early: after that many accepted iterations in a row whose
        overall score did not increase, or when the refiner reports that no
        review point could be addressed with the available material.
        """
        self.model_name = model_for("reflection", model_name)
        self.max_reflections = max_reflections
        self.refinement_patience = refinement_patience
        self.system_prompt = content_refinement_agent_system_prompt
        self.work_dir = work_dir

        os.makedirs(self.work_dir, exist_ok=True)
        os.makedirs(
            os.path.join(self.work_dir, "pdf_screenshots", "content_refinement"),
            exist_ok=True,
        )
        os.makedirs(
            os.path.join(self.work_dir, "pdf_screenshots", "format_refinement"),
            exist_ok=True,
        )
        os.makedirs(os.path.join(self.work_dir, "peer_reviews"), exist_ok=True)
        print(f" >> Work directory: {self.work_dir}")

        self.experimental_log_path = experimental_log_path
        self.guidelines_path = guidelines_path
        self.citation_map_path = citation_map_path

        self.worklogs = {}
        self.format_worklogs = {}
        self.current_tex = ""
        self.initial_score = 0
        self.current_score = 0

    def _read_file(self, path: str) -> str:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        except FileNotFoundError:
            print(f" >> Warning: File not found at {path}")
            return ""

    def _get_peer_review(self, pdf_path: str, iteration_label: str) -> dict:
        """Helper to call the external reviewer."""
        print(f" >> [AgentReview] Generating feedback for {iteration_label} paper...")
        try:
            paper_text = load_paper(pdf_path=pdf_path)

            review = perform_review_agentreview(
                text=paper_text,
                model_name=self.model_name,
            )

            score = review.get("Overall", 0)
            print(f" >> [Reviewer] Score for {iteration_label}: {score}/10")

            version_name = "v0" if iteration_label == "initial" else iteration_label
            review_path = os.path.join(
                self.work_dir, "peer_reviews", f"review_{version_name}.json"
            )
            with open(review_path, "w", encoding="utf-8") as f:
                json.dump(review, f, indent=4)

            return review, float(score)
        except ReviewUnavailableError:
            # No review at all: scoring the draft 0 and carrying on would
            # make every comparison meaningless. Fail the stage instead.
            print(f" >> [Reviewer] No review obtained for {iteration_label} paper.")
            raise
        except Exception as e:
            print(f" >> [Reviewer] Error generating review: {e}")
            traceback.print_exc()
            return {"Error": str(e), "Overall": 0}, 0.0

    def _get_formatting_review(self, pdf_path: str, iteration_label: str) -> dict:
        """Helper to call VLM for formatting feedback."""
        print(
            f" >> [VLM] Generating formatting feedback for {iteration_label} paper..."
        )
        try:
            v_num = iteration_label.split("_")[-1]
            screenshots_dir = os.path.join(
                self.work_dir, "pdf_screenshots", "format_refinement", f"v{v_num}"
            )
            image_paths = pdf_to_grid_images(pdf_path, screenshots_dir)

            guidelines = self._read_file(self.guidelines_path)

            prompt = (
                "=== FORMATTING GUIDELINES ===\n"
                + guidelines
                + "\n\n=== TASK ===\nThe page images of the compiled paper are "
                "attached after this message. Report the formatting problems as "
                "specified."
            )
            response_dict = llm.generate(
                LLMRequest(
                    parts=[Part.text_part(prompt)]
                    + [Part.image(path) for path in image_paths],
                    system=format_review_system_prompt,
                ),
                model=self.model_name,
            )

            formatting_review = response_dict["parsed_response"]

            return formatting_review
        except Exception as e:
            print(f" >> [VLM] Error generating formatting review: {e}")
            traceback.print_exc()
            return {"Error": str(e)}

    def _macros(self, tex: str) -> str:
        try:
            return template_macros_summary(tex, self.work_dir)
        except Exception as e:  # never block refinement on the summary
            print(f" >> Warning: could not summarize the template macros: {e}")
            return "(not available)"

    def _refinement_prompt(self, iteration, review, context_files) -> str:
        previous_log_str = (
            json.dumps(self.worklogs, indent=2) if self.worklogs else "None"
        )
        return f"""=== REFLECTION ITERATION ===
{iteration}

=== REVIEWER FEEDBACK (overall score {self.current_score}) ===
{json.dumps(review, indent=2)}

=== PREVIOUS ITERATION LOG ===
{previous_log_str}

=== CONFERENCE GUIDELINES ===
{context_files["guidelines"]}

=== EXPERIMENTAL LOG (ground truth) ===
{context_files["experimental_log"]}

=== CITATION MAP (allowed citation keys) ===
{context_files["citations"]}

=== TEMPLATE PACKAGES AND MACROS ===
{self._macros(self.current_tex)}

=== CURRENT LATEX SOURCE ===
{self.current_tex}

=== TASK ===
The compiled PDF of the current source is attached. Revise the paper to address the reviewer feedback (current overall score: {self.current_score}), then return the worklog and the complete revised LaTeX in the required format."""

    def _repair_latex(self, tex: str, problems: list, log_errors: str):
        """One repair call: sends the problems back and applies the returned
        find/replace edits. Returns the repaired source, or None."""
        report = "\n".join(problems)
        if log_errors:
            report += ("\n" if report else "") + "pdflatex log:\n" + log_errors
        excerpt = numbered(tex, problem_lines(report)) or "(no line numbers reported)"
        prompt = f"""=== PROBLEMS ===
{report}

=== EXCERPTS (with line numbers) ===
{excerpt}

=== LATEX SOURCE ===
{tex}

=== TASK ===
Return the edits that make this source compile, in the required format."""
        print(" >> Asking for a LaTeX repair...")
        try:
            response = llm.generate(
                LLMRequest(
                    parts=[Part.text_part(prompt)],
                    system=latex_repair_system_prompt,
                    parser=parse_gemini_json_results,
                ),
                model=self.model_name,
            )
        except llm.RunStopError:
            raise
        except Exception as e:
            print(f" >> LaTeX repair call failed: {e}")
            return None
        edits = (response["parsed_response"] or {}).get("edits")
        if not isinstance(edits, list) or not edits:
            print(" >> LaTeX repair returned no edits.")
            return None
        repaired, failures = apply_edits(tex, edits)
        for failure in failures:
            print(f" >> Repair edit skipped: {failure}")
        if repaired == tex:
            return None
        return repaired

    def _compile_checked(self, tex: str, name: str):
        """Checks, compiles and (once) repairs ``tex`` as ``<name>.tex``.

        Returns ``(tex, pdf_path, info)``: the source that compiled (possibly
        repaired) and its PDF, or ``(tex, None, info)`` if it still fails.
        ``info`` records what happened, for the worklog.
        """
        tex_path = os.path.join(self.work_dir, f"{name}.tex")
        pdf_path = os.path.join(self.work_dir, f"{name}.pdf")
        info = {"problems": [], "compile_errors": "", "repaired": False}
        tex, unscaled = strip_figure_scaling(
            tex,
            sized_figure_names(os.path.join(self.work_dir, "figures", "info.json")),
        )
        if unscaled:
            print(f" >> Removed width/scale options from: {', '.join(unscaled)}")
            info["unscaled_figures"] = unscaled

        def build(source):
            with open(tex_path, "w", encoding="utf-8") as f:
                f.write(source)
            compile_latex(self.work_dir, pdf_path, name)
            return os.path.exists(pdf_path)

        problems = find_latex_problems(tex)
        info["problems"] = problems
        if problems:
            print(f" >> LaTeX check found {len(problems)} problem(s): {problems[:3]}")
            log_errors = ""
        else:
            print(" >> Compiling new draft...")
            if build(tex):
                return tex, pdf_path, info
            log_errors = read_log_errors(self.work_dir, name)
            info["compile_errors"] = log_errors
            print(" >> Compilation failed.")

        repaired = self._repair_latex(tex, problems, log_errors)
        if repaired is None:
            return tex, None, info
        info["repaired"] = True
        remaining = find_latex_problems(repaired)
        if remaining:
            print(f" >> Still {len(remaining)} LaTeX problem(s) after the repair.")
            info["problems_after_repair"] = remaining
            return repaired, None, info
        print(" >> Compiling the repaired draft...")
        if build(repaired):
            print(" >> The repaired draft compiled.")
            return repaired, pdf_path, info
        info["compile_errors_after_repair"] = read_log_errors(self.work_dir, name)
        return repaired, None, info

    def _patience_exhausted(self) -> bool:
        if self.refinement_patience is None:
            return False
        outcomes = [
            entry.get("outcome")
            for entry in self.worklogs.values()
            if str(entry.get("outcome", "")).startswith("ACCEPTED")
        ]
        recent = outcomes[-self.refinement_patience :]
        return len(recent) >= self.refinement_patience and all(
            o in _NO_GAIN for o in recent
        )

    @staticmethod
    def _addressed_count(plan) -> int:
        """How many review points the refiner reports as addressed
        (addressed weaknesses plus integrated answers); -1 if its worklog
        does not say."""
        if not isinstance(plan, dict):
            return -1
        lists = [plan.get("addressed_weaknesses"), plan.get("integrated_answers")]
        if not any(isinstance(x, list) for x in lists):
            return -1
        return sum(len(x) for x in lists if isinstance(x, list))

    def _extract_scores(self, review: dict) -> dict:
        """Extracts numerical scores from the review dictionary for comparison."""
        axes = [
            "Originality",
            "Quality",
            "Clarity",
            "Significance",
            "Soundness",
            "Presentation",
            "Contribution",
            "Overall",
            "Confidence",
        ]
        scores = {}
        for axis in axes:
            val = review.get(axis, 0)
            try:
                scores[axis] = float(val)
            except ValueError:
                scores[axis] = 0.0
        return scores

    def run(self, texfile_path: str) -> str:
        """
        Main execution loop:
        1. Compile Initial Draft -> Review.
        2. Refine -> Compile -> Review.
        3. Repeat until score increases or max_reflections reached.
        """
        self.current_tex = self._read_file(texfile_path)
        worklog_save_path = os.path.join(
            self.work_dir, "content_refinement_worklog.json"
        )

        context_files = {
            "guidelines": self._read_file(self.guidelines_path),
            "experimental_log": self._read_file(self.experimental_log_path),
            "citations": self._read_file(self.citation_map_path),
        }

        # --- STEP 0: Initial Compilation & Baseline Review ---
        print("\n=== Initial Baseline Review ===")
        initial_pdf_path = os.path.join(self.work_dir, "initial_draft.pdf")

        with open(
            os.path.join(self.work_dir, "initial_draft.tex"), "w", encoding="utf-8"
        ) as f:
            f.write(self.current_tex)

        compile_latex(self.work_dir, initial_pdf_path, "initial_draft")
        print(f" >> Initial PDF saved to {initial_pdf_path}")

        if not os.path.exists(initial_pdf_path):
            print(" >> Error: Initial PDF failed to compile. Cannot review.")
            return f" >> Error: Initial PDF '{initial_pdf_path}' failed to compile. Cannot review."

        v0_screenshots_dir = os.path.join(
            self.work_dir, "pdf_screenshots", "content_refinement", "v0"
        )
        print(f" >> Generating snapshots for V0...")
        pdf_to_grid_images(initial_pdf_path, v0_screenshots_dir)

        current_peer_review, self.current_score = self._get_peer_review(
            initial_pdf_path, "initial"
        )
        self.initial_score = self.current_score

        final_valid_pdf_path = initial_pdf_path

        # --- Content Refinement Loop ---
        for i in range(self.max_reflections):
            print(f"\n=== Refinement Iteration {i + 1}/{self.max_reflections} ===")

            cur_filename = f"refined_paper_v{i + 1}"
            cur_pdf_path = os.path.join(self.work_dir, f"{cur_filename}.pdf")

            user_prompt_text = self._refinement_prompt(
                i + 1, current_peer_review, context_files
            )

            valid_pdf_for_context = final_valid_pdf_path

            print(" >> calling Refinement Agent...")
            try:
                response_dict = llm.generate(
                    LLMRequest(
                        parts=[
                            Part.pdf(valid_pdf_for_context),
                            Part.text_part(user_prompt_text),
                        ],
                        system=self.system_prompt,
                        parser=parse_gemini_json_latex_response,
                    ),
                    model=self.model_name,
                )

                parsed = json.loads(response_dict["parsed_response"])

                new_tex = parsed["latex"]
                if not new_tex:
                    print(" >> Error: No LaTeX generated.")
                    break

                addressed = self._addressed_count(parsed["json"])
                if self.refinement_patience is not None and addressed == 0:
                    print(
                        " >> STOP: the refiner reports no review point it could "
                        "address with the available material."
                    )
                    self.worklogs[f"v{i + 1}"] = {
                        "round": i + 1,
                        "agent_plan": parsed["json"],
                        "outcome": "STOPPED_NOTHING_ADDRESSABLE",
                    }
                    with open(worklog_save_path, "w", encoding="utf-8") as f:
                        json.dump(self.worklogs, f, indent=4)
                    break

                new_tex, compiled_pdf, check_info = self._compile_checked(
                    new_tex, cur_filename
                )
                if compiled_pdf is None:
                    print(" >> Compilation Failed. Retrying with previous version...")
                    self.worklogs[f"v{i + 1}"] = {
                        "round": i + 1,
                        "agent_plan": parsed["json"],
                        "latex_check": check_info,
                        "outcome": "REJECTED_COMPILE_FAILURE",
                    }
                    with open(worklog_save_path, "w", encoding="utf-8") as f:
                        json.dump(self.worklogs, f, indent=4)
                    continue

                print(f" >> New PDF saved to {cur_pdf_path}")

                screenshots_dir = os.path.join(
                    self.work_dir, "pdf_screenshots", "content_refinement", f"v{i + 1}"
                )
                print(f" >> Generating snapshots for v{i + 1}...")
                pdf_to_grid_images(cur_pdf_path, screenshots_dir)

                new_review, new_score = self._get_peer_review(cur_pdf_path, f"v{i + 1}")

                # --- COMPARISON LOGIC & METRICS EXTRACTION ---
                old_metrics = self._extract_scores(current_peer_review)
                new_metrics = self._extract_scores(new_review)

                excluded_axes = ["Overall", "Confidence"]
                comparison_axes = [
                    k for k in new_metrics.keys() if k not in excluded_axes
                ]

                total_gain = 0.0
                total_drop = 0.0
                deltas = {}

                for k in comparison_axes:
                    delta = new_metrics.get(k, 0) - old_metrics.get(k, 0)
                    deltas[k] = delta
                    if delta > 0:
                        total_gain += delta
                    elif delta < 0:
                        total_drop += abs(delta)

                current_log_entry = {
                    "round": i + 1,
                    "agent_plan": parsed["json"],
                    "scores_before": old_metrics,
                    "scores_after": new_metrics,
                    "deltas": deltas,
                    "total_gain": total_gain,
                    "total_drop": total_drop,
                    "outcome": "UNKNOWN",  # Will be updated below
                    "review_points_addressed": addressed,
                }
                if (
                    check_info["problems"]
                    or check_info["repaired"]
                    or check_info.get("unscaled_figures")
                ):
                    current_log_entry["latex_check"] = check_info

                print(f" >> Score Analysis v{i + 1}:")
                print(
                    f"    Overall: {old_metrics['Overall']} -> {new_metrics['Overall']}"
                )
                print(f"    Sub-axes Gain: +{total_gain} | Drop: -{total_drop}")
                print(f"    Sub-axes Deltas: {deltas}")

                # Case 1: Overall Increased -> SUCCESS -> ACCEPT & CONTINUE
                if new_metrics["Overall"] > old_metrics["Overall"]:
                    print(
                        " >> SUCCESS: Overall Score increased! Progressing to next iteration..."
                    )

                    current_log_entry["outcome"] = "ACCEPTED_SCORE_INCREASE"
                    self.worklogs[f"v{i + 1}"] = current_log_entry

                    self.current_tex = new_tex
                    self.current_score = new_score
                    current_peer_review = new_review
                    final_valid_pdf_path = cur_pdf_path

                    # Save Log and Continue loop
                    with open(worklog_save_path, "w", encoding="utf-8") as f:
                        json.dump(self.worklogs, f, indent=4)

                # Case 2: Overall Decreased -> FAIL -> BREAK & REVERT
                elif new_metrics["Overall"] < old_metrics["Overall"]:
                    print(
                        " >> STOP: Overall Score decreased. Reverting to previous iteration."
                    )

                    current_log_entry["outcome"] = "REJECTED_SCORE_DECREASE"
                    self.worklogs[f"v{i + 1}"] = current_log_entry

                    # Save Log and Break
                    with open(worklog_save_path, "w", encoding="utf-8") as f:
                        json.dump(self.worklogs, f, indent=4)
                    break

                # Case 3: Overall Same
                else:
                    if total_drop > total_gain:
                        # Case 3b: Too much internal degradation -> BREAK & REVERT
                        print(
                            " >> STOP: Overall same, but sub-axes degraded (Drop > Gain). Reverting."
                        )

                        current_log_entry["outcome"] = "REJECTED_DEGRADATION"
                        self.worklogs[f"v{i + 1}"] = current_log_entry

                        # Save Log and Break
                        with open(worklog_save_path, "w", encoding="utf-8") as f:
                            json.dump(self.worklogs, f, indent=4)
                        break
                    else:
                        # Case 3a: Gain >= Drop -> ACCEPT & CONTINUE
                        print(
                            " >> ACCEPT & CONTINUE: Overall same, internal metrics stable/improved. Progressing to next iteration..."
                        )

                        current_log_entry["outcome"] = "ACCEPTED_NEUTRAL_IMPROVEMENT"
                        self.worklogs[f"v{i + 1}"] = current_log_entry

                        self.current_tex = new_tex
                        self.current_score = new_score
                        current_peer_review = new_review
                        final_valid_pdf_path = cur_pdf_path

                        # Save Log and Continue loop
                        with open(worklog_save_path, "w", encoding="utf-8") as f:
                            json.dump(self.worklogs, f, indent=4)

                if self._patience_exhausted():
                    print(
                        f" >> STOP: no overall score gain in the last "
                        f"{self.refinement_patience} accepted iteration(s)."
                    )
                    break
            except ReviewUnavailableError:
                raise  # reaches the stage runner (see _get_peer_review)
            except Exception as e:
                print(f" >> Error during refinement loop: {e}")
                traceback.print_exc()
                break

        # End of Loop

        # Save format v0 (baseline for formatting)
        format_v0_tex_path = os.path.join(self.work_dir, "format_candidate_v0.tex")
        with open(format_v0_tex_path, "w", encoding="utf-8") as f:
            f.write(self.current_tex)

        format_v0_screenshots_dir = os.path.join(
            self.work_dir, "pdf_screenshots", "format_refinement", "v0"
        )
        print(f" >> Generating snapshots for format v0...")
        pdf_to_grid_images(final_valid_pdf_path, format_v0_screenshots_dir)

        # --- Formatting Loop ---
        print(" >> Starting dedicated formatting loop...")
        max_formatting_loops = 1
        for fmt_i in range(max_formatting_loops):
            print(f"\n=== Formatting Iteration {fmt_i + 1}/{max_formatting_loops} ===")

            formatting_review = self._get_formatting_review(
                final_valid_pdf_path, f"fmt_loop_{fmt_i + 1}"
            )

            has_issues = False

            fig_tabs = formatting_review.get("figure_and_tables", {})
            if isinstance(fig_tabs, dict):
                for item, details in fig_tabs.items():
                    if isinstance(details, dict):
                        issue = details.get("detected_issue", "")
                        if issue and issue.lower() != "none":
                            has_issues = True
                            break

            if not has_issues:
                other = formatting_review.get("other_issues", [])
                if isinstance(other, list):
                    for item in other:
                        if isinstance(item, dict):
                            issue = item.get("detected_issue", "")
                            if issue and issue.lower() != "none":
                                has_issues = True
                                break
                        elif isinstance(item, str) and item.lower() != "none":
                            has_issues = True
                            break
                elif isinstance(other, str) and other.lower() != "none":
                    has_issues = True

            if not has_issues:
                print(" >> No critical formatting issues found. Breaking loop.")
                break

            print(" >> [VLM] Found formatting issues. Asking for a fix...")

            prompt = f"""=== FORMATTING FEEDBACK ===
{json.dumps(formatting_review, indent=2)}

=== CONFERENCE GUIDELINES ===
{self._read_file(self.guidelines_path)}

=== TEMPLATE PACKAGES AND MACROS ===
{self._macros(self.current_tex)}

=== CURRENT LATEX SOURCE ===
{self.current_tex}

=== TASK ===
Fix the reported formatting problems and return the complete LaTeX source in the required format."""

            try:
                response_dict = llm.generate(
                    LLMRequest(
                        parts=[Part.text_part(prompt)],
                        system=format_fix_system_prompt,
                        parser=lambda x: {"raw_response": x},
                        check_parsed_response_not_none=False,
                    ),
                    model=self.model_name,
                )

                raw_response = response_dict["raw_response"]
                if "```latex" in raw_response:
                    new_tex = raw_response.split("```latex")[1].split("```")[0].strip()
                else:
                    new_tex = raw_response.strip()

                candidate_tex_name = f"formatted_candidate_v{fmt_i + 1}"
                new_tex, candidate_pdf_path, check_info = self._compile_checked(
                    new_tex, candidate_tex_name
                )

                if candidate_pdf_path is not None:
                    print(
                        f" >> Formatting iteration {fmt_i + 1} compiled successfully."
                    )
                    self.current_tex = new_tex
                    final_valid_pdf_path = candidate_pdf_path

                    log_entry = {
                        "outcome": "ACCEPTED_COMPILE_SUCCESS",
                        "formatting_feedback": formatting_review,
                    }
                    self.format_worklogs[f"v{fmt_i + 1}"] = log_entry
                else:
                    print(
                        f" >> Formatting iteration {fmt_i + 1} failed to compile. Skipping."
                    )
                    log_entry = {
                        "outcome": "REJECTED_COMPILE_FAILURE",
                        "formatting_feedback": formatting_review,
                    }
                    self.format_worklogs[f"v{fmt_i + 1}"] = log_entry
                if (
                    check_info["problems"]
                    or check_info["repaired"]
                    or check_info.get("unscaled_figures")
                ):
                    log_entry["latex_check"] = check_info

                format_worklog_save_path = os.path.join(
                    self.work_dir, "format_refinement_worklog.json"
                )
                with open(format_worklog_save_path, "w", encoding="utf-8") as f:
                    json.dump(self.format_worklogs, f, indent=4)

            except Exception as e:
                print(f" >> Error during formatting iteration: {e}")
                traceback.print_exc()

        # Save Final Output
        final_pdf_output_path = os.path.join(self.work_dir, "final_refined_paper.pdf")
        final_tex_path = os.path.join(self.work_dir, "final_refined_paper.tex")

        with open(final_tex_path, "w", encoding="utf-8") as f:
            f.write(self.current_tex)

        if os.path.exists(final_valid_pdf_path):
            shutil.copy(final_valid_pdf_path, final_pdf_output_path)
        else:
            compile_latex(self.work_dir, final_pdf_output_path, "final_refined_paper")

        print(
            f" >> Process Complete. Final Score: {self.current_score}, Final PDF at: {final_pdf_output_path}"
        )
        return final_pdf_output_path
