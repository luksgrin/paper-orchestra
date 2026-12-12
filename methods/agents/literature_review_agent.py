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

import json
import os
import re
import datetime
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional, Dict
from pydantic import BaseModel

from methods.prompts.literature_review_agent import (
    literature_review_agent_writter_prompt,
)
from utils.config import model_for
from utils.latex_checks import template_macros_summary
from utils import llm
from utils.llm import LLMRequest, Part, parse_gemini_latex_results
from utils import scholar_utils
from utils import literature_sources as sources
from utils.bibtex import bibtex_entry
from utils.venues import normalize_author, normalize_venue

# Why a discovery candidate did not end up in the paper list.
DROP_REASONS = {
    "duplicate": "duplicate of an earlier candidate",
    scholar_utils.RATE_LIMITED: "rate-limited after retries",
    sources.SKIPPED: "not looked up (sources kept rate-limiting)",
    scholar_utils.UNAVAILABLE: "source unavailable after retries",
    scholar_utils.NO_MATCH: "no result from any source",
    scholar_utils.BELOW_THRESHOLD: "below the title-similarity threshold",
    scholar_utils.AFTER_CUTOFF: "published after the cutoff date",
    sources.NO_ABSTRACT: "no abstract from any source",
    scholar_utils.ERROR: "error",
}
# Outcomes that the same (title, year, cutoff) would get again: not re-queried
# when a later candidate repeats the title (a repeat would spend searches,
# e.g. of OpenAlex's small keyless budget, for the same answer).
_FINAL_MISSES = {
    scholar_utils.NO_MATCH,
    scholar_utils.BELOW_THRESHOLD,
    scholar_utils.AFTER_CUTOFF,
    sources.NO_ABSTRACT,
}
# Consecutive lookups rate-limited after all retries before the run stops
# querying a source (see utils.literature_sources.SourceChain).
MAX_CONSECUTIVE_RATE_LIMITED = 5
# PaperData fields passed to the writer model (the provenance fields are not).
_WRITER_FIELDS = {
    "citation_key",
    "title",
    "authors",
    "venue",
    "year",
    "abstract",
    "citation_count",
    "found_in_section",
    "reason",
    "journal",
    "volume",
    "pages",
    "publication_date",
}


class CandidatePaper(BaseModel):
    title: str
    year: int
    reason: str


class DiscoveryResult(BaseModel):
    section_name: str
    candidates: List[CandidatePaper]


class PaperData(BaseModel):
    citation_key: str
    title: str
    authors: List[str]
    venue: str
    year: int
    abstract: str
    # None when the source has no count (never shown as zero citations).
    citation_count: Optional[int]
    found_in_section: str
    reason: str
    journal: Optional[str] = None
    volume: Optional[str] = None
    pages: Optional[str] = None
    publication_date: Optional[str] = None
    # Provenance and identifiers.
    source: str = sources.SEMANTIC_SCHOLAR
    citation_count_source: Optional[str] = None
    venue_type: Optional[str] = None  # "journal", "conference", "preprint"
    arxiv_id: Optional[str] = None
    doi: Optional[str] = None
    url: Optional[str] = None
    journal_ref: Optional[str] = None
    # How the published version was established (None: as found).
    published_via: Optional[str] = None


class WriterOutput(BaseModel):
    sections_written: List[str]
    latex_code: str


class HybridLiteratureAgent:
    def __init__(
        self,
        idea_path: str,
        experimental_log_path: str,
        latex_template_path: str,
        conference_guidelines_path: str,
        output_dir: str,
        model_name: str = None,
        max_workers: int = 5,
        discovery_model_name: str = None,
        literature_sources: Optional[List[str]] = None,
        resolve_venues: bool = True,
    ):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.model_name = model_for("writer", model_name)
        # Candidate discovery (web search): the "fast" role.
        self.discovery_model_name = model_for("fast", discovery_model_name)
        self.max_workers = max_workers
        self.context_paths = {
            "idea.md": idea_path,
            "experimental_log.md": experimental_log_path,
            "template.tex": latex_template_path,
            "conference_guidelines.md": conference_guidelines_path,
        }
        self.context_files = self._load_context_files()

        self.registry_lock = threading.Lock()
        self.print_lock = threading.Lock()
        # (title, year, cutoff) whose lookup found no acceptable match.
        self._s2_final_misses = set()
        self.enrichment_counts = {}
        # Metadata sources in order (None: the default chain, which depends
        # on whether SEMANTIC_SCHOLAR_API_KEY is set).
        self.source_chain = sources.SourceChain(
            literature_sources,
            MAX_CONSECUTIVE_RATE_LIMITED,
            resolve_venues=resolve_venues,
        )
        # arXiv ids and DOIs of registered papers -> registry key, so that a
        # preprint and its published version collapse into one entry.
        self._id_index: Dict[str, str] = {}
        self._notices_printed = 0

    def _safe_print(self, message: str):
        """Thread-safe printing to prevent garbled output."""
        with self.print_lock:
            print(message)

    def run(
        self,
        outline_path: str,
        cutoff_date: Optional[str] = None,
    ):
        if not cutoff_date:
            cutoff_date = datetime.datetime.now().strftime("%Y-%m")

        self._safe_print(
            f"🚀 Starting Fast Hybrid Literature Agent (Cutoff: {cutoff_date}, Threads: {self.max_workers})..."
        )

        with open(outline_path, "r") as f:
            outline = json.load(f)

        outline_output_path = f"{self.output_dir}/outline_v1.json"
        unique_papers_registry: Dict[str, PaperData] = {}
        processed_tasks = set()

        # --- PHASE 1: DISCOVERY & RETRIEVAL ---
        self._safe_print(f"📚 Phase 1: Analyzing Plan & Executing Search Tasks...")

        search_tasks = self._collect_search_tasks(outline)
        self._safe_print(
            f"    -> Identified {len(search_tasks)} distinct search tasks."
        )

        self._execute_tasks_in_parallel(
            search_tasks, outline, unique_papers_registry, processed_tasks, cutoff_date
        )

        self._safe_print(
            f"\n✨ Final Count: {len(unique_papers_registry)} unique enriched papers retrieved."
        )

        # --- PHASE 2: ASSET GENERATION ---
        final_papers_list = list(unique_papers_registry.values())
        bibtex_str = self._generate_bibtex(final_papers_list)
        citation_map = self._generate_citation_map(final_papers_list)

        self._safe_print("🔄 Injecting citations back into Outline...")
        updated_outline = self._inject_citations_into_outline(
            outline, unique_papers_registry
        )

        # --- PHASE 3: WRITING ---
        self._safe_print("✍️  Phase 3: Writing Introduction & Related Work...")
        latex_content = self._synthesize_content(
            updated_outline, final_papers_list, cutoff_date
        )

        # --- PHASE 4: SAVING ---
        self._save_outputs(
            latex_content,
            bibtex_str,
            citation_map,
            updated_outline,
            outline_output_path,
        )
        self._safe_print(
            f"✅ Done! Literature Review Outputs saved to {self.output_dir}/"
        )

    def _execute_tasks_in_parallel(
        self, tasks, outline, registry, processed_tasks_set, cutoff_date
    ):
        """Run a batch of search tasks concurrently."""
        active_tasks = []
        for task in tasks:
            task_id = f"{task['section']}:{task['focus']}"
            if task_id in processed_tasks_set:
                continue
            active_tasks.append(task)
            processed_tasks_set.add(task_id)

        if not active_tasks:
            return

        self._safe_print(f"   🔎 Phase 1a: Google Candidates Discovery (MaxPool=10)...")
        all_candidates_with_tasks = []
        candidates_by_task = {}

        with ThreadPoolExecutor(max_workers=10) as executor:  # Fast for Google Search!
            future_to_task = {
                executor.submit(
                    self._process_search_task_google, task, outline, cutoff_date
                ): (idx, task)
                for idx, task in enumerate(active_tasks)
            }
            for future in as_completed(future_to_task):
                idx, task = future_to_task[future]
                try:
                    candidates_by_task[idx] = future.result()
                except Exception as exc:
                    self._safe_print(
                        f"      ❌ Google Search failed for '{task['focus'][:20]}...': {exc}"
                    )

        # Enrich in task order, not completion order, so that the paper list,
        # citation keys and the writer's prompt are the same on every run
        # (a resumed run then replays the writer call from the cache).
        for idx, task in enumerate(active_tasks):
            for cand_item in candidates_by_task.get(idx) or []:
                all_candidates_with_tasks.append({"cand": cand_item, "task": task})

        chain = self.source_chain
        names = " -> ".join(sources.SOURCE_LABELS[s] for s in chain.order)
        self._safe_print(
            f"   📊 Phase 1b: Metadata enrichment ({names}; sequential, rate-limited)..."
        )
        # Requests are paced and retried per host in utils.scholar_utils;
        # cached lookups and duplicates cost no request and no wait.
        outcomes = []
        for item in all_candidates_with_tasks:
            reason = self._enrich_and_register_paper(
                item["cand"], item["task"], registry, cutoff_date
            )
            while len(chain.notices) > self._notices_printed:
                self._safe_print(f"   ⚠️ {chain.notices[self._notices_printed]}")
                self._notices_printed += 1
            outcomes.append((self._candidate_title(item["cand"]), reason))
        self._report_enrichment(outcomes)

    @staticmethod
    def _candidate_title(cand):
        return getattr(cand, "title", None) or cand.get("title")

    def _report_enrichment(self, outcomes):
        """Logs how many candidates were enriched and why the others were
        dropped; returns the per-reason counts."""
        counts = {}
        for _, reason in outcomes:
            counts[reason] = counts.get(reason, 0) + 1
        added = counts.get("added", 0)
        dropped = len(outcomes) - added
        parts = [
            f"{DROP_REASONS.get(r, r)}: {n}"
            for r, n in sorted(counts.items(), key=lambda kv: -kv[1])
            if r != "added"
        ]
        self._safe_print(
            f"   📊 Metadata enrichment: {len(outcomes)} candidates, "
            f"{added} added, {dropped} dropped"
            + (f" ({'; '.join(parts)})" if parts else "")
        )
        for line in self.source_chain.summary_lines():
            self._safe_print(f"      per source: {line}")
        for reason in DROP_REASONS:
            if reason == "duplicate":
                continue
            titles = [t for t, r in outcomes if r == reason]
            if titles:
                self._safe_print(f"      dropped [{reason}]: " + " | ".join(titles))
        limited = counts.get(scholar_utils.RATE_LIMITED, 0) + counts.get(
            sources.SKIPPED, 0
        )
        if limited:
            hint = (
                ""
                if scholar_utils._api_key()
                else "Setting SEMANTIC_SCHOLAR_API_KEY adds Semantic Scholar as "
                "the first source "
                "(https://www.semanticscholar.org/product/api#api-key-form). "
            )
            self._safe_print(
                f"   ⚠️ {limited} candidates are missing because the metadata "
                f"sources kept rate-limiting the lookups. {hint}Re-run with "
                "--restart-from literature later: successful lookups and model "
                "calls are replayed from the cache."
            )
        self.enrichment_counts = counts
        return counts

    def _collect_search_tasks(self, outline: Dict) -> List[Dict]:
        tasks = []
        plan = outline.get("intro_related_work_plan", {})

        # 1. Introduction Macro-Tasks
        intro_strat = plan.get("introduction_strategy", {})
        for direction in intro_strat.get("search_directions", []):
            tasks.append(
                {
                    "section": "Introduction",
                    "focus": direction,
                    "context": f"Hook: {intro_strat.get('hook_hypothesis', '')}. Gap: {intro_strat.get('problem_gap_hypothesis', '')}",
                    "search_type": "exploration",
                }
            )

        # 2. Related Work Micro-Tasks
        rw_strat = plan.get("related_work_strategy", {})
        for sub in rw_strat.get("subsections", []):
            queries = sub.get("limitation_search_queries", [])
            if not queries:
                queries = [
                    f"{sub.get('subsection_title', '')} {sub.get('methodology_cluster', '')}"
                ]

            for q in queries:
                tasks.append(
                    {
                        "section": f"Related Work: {sub.get('subsection_title', 'General')}",
                        "focus": q,
                        "context": f"Mission: {sub.get('sota_investigation_mission', '')}. Hypothesis: {sub.get('limitation_hypothesis', '')}",
                        "search_type": "exploration",
                    }
                )

        # 3. Targeted Tasks (Must-Haves from Section Plan)
        blueprint = outline.get("section_plan", [])
        for section in blueprint:
            section_title = section.get("section_title", "Unknown Section")
            for subsection in section.get("subsections", []):
                sub_title = subsection.get("subsection_title", "General")
                bullets = subsection.get("content_bullets", [])
                context_str = " ".join(bullets)

                hints = subsection.get("citation_hints", [])
                for hint in hints:
                    tasks.append(
                        {
                            "section": f"{section_title} - {sub_title}",
                            "focus": hint,
                            "context": f"Must-have citation for section covering: {context_str}",
                            "search_type": "targeted",
                        }
                    )

        return tasks

    def _inject_citations_into_outline(
        self, outline: Dict, registry: Dict[str, PaperData]
    ) -> Dict:
        # Group keys by section name
        section_to_keys = {}
        for p in registry.values():
            sec = p.found_in_section
            if sec not in section_to_keys:
                section_to_keys[sec] = []
            section_to_keys[sec].append(p.citation_key)

        plan = outline.get("intro_related_work_plan", {})

        # Introduction
        intro_strat = plan.get("introduction_strategy", {})
        intro_keys = section_to_keys.get("Introduction", [])
        # De-duplicate keeping first-seen order (a set's order varies between
        # processes, which would change the downstream prompts on resume).
        intro_strat["citation_candidates"] = list(dict.fromkeys(intro_keys))

        # Related Work
        rw_strat = plan.get("related_work_strategy", {})
        for sub in rw_strat.get("subsections", []):
            key = f"Related Work: {sub.get('subsection_title', 'General')}"
            sub["citation_candidates"] = section_to_keys.get(key, [])

        # Other Sections
        blueprint = outline.get("section_plan", [])
        for section in blueprint:
            section_title = section.get("section_title", "Unknown Section")
            for sub in section.get("subsections", []):
                sub_title = sub.get("subsection_title", "General")
                key = f"{section_title} - {sub_title}"
                sub["citation_candidates"] = section_to_keys.get(key, [])
                if "citation_hints" in sub:
                    del sub["citation_hints"]

        return outline

    def _process_search_task_google(self, task, outline, cutoff_date) -> list:
        if task.get("search_type") == "targeted":
            self._safe_print(
                f"   🎯 Targeted Search [{task['section']}]: '{task['focus']}'"
            )
        else:
            self._safe_print(
                f"   🔎 Exploration [{task['section']}]: '{task['focus']}'"
            )

        retry_count = 0
        while retry_count < 3:
            try:
                candidates = self._discover_candidates(task, outline, cutoff_date)
                if candidates:
                    return candidates
                retry_count += 1
            except Exception as e:
                retry_count += 1
        return []

    def _enrich_and_register_paper(self, cand, task, registry, cutoff_date) -> str:
        """Looks the candidate up in the metadata sources and registers it.
        Returns "added" or the reason it was dropped (see DROP_REASONS)."""
        cand_title = self._candidate_title(cand)
        cand_year = getattr(cand, "year", None) or cand.get("year")
        cand_reason = getattr(cand, "reason", None) or cand.get("reason", "")

        norm_title = self._normalize_title(cand_title)

        with self.registry_lock:
            if norm_title in registry:
                return "duplicate"
            miss_key = (norm_title, cand_year, cutoff_date)
            if miss_key in self._s2_final_misses:
                return "duplicate"

        def accept(record):
            if not self._is_paper_allowed(record, cutoff_date):
                return scholar_utils.AFTER_CUTOFF
            if not record.get("abstract"):
                return sources.NO_ABSTRACT
            return None

        try:
            # Successes are cached per source with the model calls (when
            # caching is on), so a resumed run sees the same records and
            # builds the same writer prompt. Misses are not cached, so a
            # resumed run retries only those.
            result = self.source_chain.find(cand_title, cand_year, cutoff_date, accept)
            data = result.paper
            if data is None:
                if result.reason in _FINAL_MISSES:
                    with self.registry_lock:
                        self._s2_final_misses.add(miss_key)
                return result.reason

            abstract_text = data.get("abstract") or ""
            if len(abstract_text) > 1500:
                abstract_text = abstract_text[:1500] + "... [Truncated]"
            j_info = data.get("journal") or {}
            ids = data.get("externalIds") or {}

            full_obj = PaperData(
                citation_key=self._generate_key(
                    data.get("authors", []), data.get("year"), data["title"]
                ),
                title=data["title"],
                authors=[
                    normalize_author(a["name"])
                    for a in data.get("authors", [])
                    if a.get("name")
                ],
                # (Semantic Scholar records without a venue have always been
                # labelled arXiv; other sources say so only with an arXiv id.)
                venue=normalize_venue(data.get("venue"))[0]
                or (
                    "arXiv"
                    if ids.get("ArXiv")
                    or data.get("source", sources.SEMANTIC_SCHOLAR)
                    == sources.SEMANTIC_SCHOLAR
                    else ""
                ),
                year=data.get("year") or cand_year,
                abstract=abstract_text,
                citation_count=data.get("citationCount"),
                found_in_section=task["section"],
                reason=cand_reason,
                journal=j_info.get("name"),
                volume=j_info.get("volume"),
                pages=j_info.get("pages"),
                publication_date=data.get("publicationDate"),
                source=data.get("source") or sources.SEMANTIC_SCHOLAR,
                citation_count_source=data.get("citationCountSource")
                or (
                    sources.SEMANTIC_SCHOLAR
                    if data.get("citationCount") is not None
                    and data.get("source", sources.SEMANTIC_SCHOLAR)
                    == sources.SEMANTIC_SCHOLAR
                    else None
                ),
                venue_type=data.get("venueType"),
                arxiv_id=ids.get("ArXiv"),
                doi=(ids.get("DOI") or "").lower() or None,
                url=data.get("url"),
                journal_ref=data.get("journalRef"),
                published_via=data.get("publishedVia"),
            )

            final_norm_title = self._normalize_title(full_obj.title)
            id_keys = [
                f"arxiv:{full_obj.arxiv_id}" if full_obj.arxiv_id else None,
                f"doi:{full_obj.doi}" if full_obj.doi else None,
            ]
            id_keys = [k for k in id_keys if k]

            with self.registry_lock:
                if final_norm_title in registry or any(
                    k in self._id_index for k in id_keys
                ):
                    return "duplicate"
                registry[final_norm_title] = full_obj
                for k in id_keys:
                    self._id_index[k] = final_norm_title
                self._safe_print(
                    f"      -> 📚 Added enriched paper "
                    f"[{sources.SOURCE_LABELS.get(full_obj.source, full_obj.source)}]: "
                    f"{full_obj.title}"
                )
            return "added"
        except Exception as e:
            self._safe_print(f"      ⚠️ Enrichment failed for '{cand_title}': {e}")
            return scholar_utils.ERROR

    def _is_paper_allowed(self, s2_data: Dict, cutoff_date_str: str) -> bool:
        if not cutoff_date_str:
            return True

        c_parts = [int(x) for x in cutoff_date_str.split("-")]
        c_y = c_parts[0]
        c_m = c_parts[1] if len(c_parts) > 1 else 12
        c_d = c_parts[2] if len(c_parts) > 2 else 1

        p_y, p_m, p_d = None, None, None
        if s2_data.get("publicationDate"):
            try:
                p_parts = [int(x) for x in str(s2_data["publicationDate"]).split("-")]
                p_y = p_parts[0]
                p_m = p_parts[1] if len(p_parts) > 1 else None
                p_d = p_parts[2] if len(p_parts) > 2 else None
            except:
                pass

        if p_y is None and s2_data.get("year"):
            p_y = int(s2_data["year"])

        if p_y is None:
            return True
        if p_y > c_y:
            return False
        if p_y < c_y:
            return True
        if p_m is None:
            return True
        if p_m > c_m:
            return False
        if p_m < c_m:
            return True
        if p_d is None:
            return True
        if p_d > c_d:
            return False

        return True

    def _discover_candidates(self, task, outline, cutoff_date) -> List[CandidatePaper]:
        intro_plan = outline.get("intro_related_work_plan", {}).get(
            "introduction_strategy", {}
        )
        core_problem = intro_plan.get("problem_gap_hypothesis", "N/A")

        schema = json.dumps(DiscoveryResult.model_json_schema())
        if task.get("search_type") == "targeted":
            prompt = f"""=== HINT ===
{task["focus"]}

=== CONTEXT ===
{task["context"]}

=== CUTOFF ===
Published before {cutoff_date}

=== TASK ===
Identify the specific academic paper this hint describes. Search the web to find its exact title and year. If the hint names a dataset, model architecture, metric or baseline (e.g., "research paper introducing ..."), find the primary, original paper that introduced it. Return exactly 1 candidate: the best match."""
        else:
            prompt = f"""=== SEARCH TASK ===
{task["focus"]}

=== CONTEXT FOR THE TASK ===
{task["context"]}

=== BROADER PROJECT PROBLEM ===
{core_problem}

=== CUTOFF ===
Published before {cutoff_date}

=== TASK ===
Search the web for 10-15 highly relevant, influential academic papers that match the search task (arXiv, CVPR, NeurIPS, ICML, ICLR, journals, ...). Return only papers that really exist and are strictly relevant: top-tier conference or journal papers, highly cited works, or the exact state of the art for the task. Do not pad the list."""
        system = f"""You are a research librarian helping to write the related-work part of a paper. You find real, published academic papers with your web search tool and report them. Never invent a paper, title or year; report only what your searches confirm. Only papers published before the cutoff date given in the request qualify.

Output format: exactly one ```json block and nothing else, with a JSON object that follows this JSON Schema:
{schema}
"section_name" is a short label for the search task; each candidate has "title" (exact title), "year" (integer) and "reason" (one sentence on why it fits)."""

        # Discovery uses the "fast" role (by default the Gemini flash model
        # with Google Search), whatever the writer model.
        response_dict = llm.generate(
            LLMRequest(
                parts=[Part.text_part(prompt)],
                system=system,
                web_search=True,
                temperature=0.1 if task.get("search_type") == "targeted" else 0.4,
            ),
            model=self.discovery_model_name,
        )

        if response_dict["parsed_response"]:
            return response_dict["parsed_response"].get("candidates", [])
        return []

    def _synthesize_content(self, outline, papers: List[PaperData], cutoff_date: str):
        paper_keys = [p.citation_key for p in papers]
        papers_payload = [p.model_dump(include=_WRITER_FIELDS) for p in papers]

        context_payload = {
            "template.tex": self.context_files.get("template.tex", ""),
            "intro_related_work_plan": outline.get("intro_related_work_plan", {}),
            "project_idea": self.context_files.get("idea.md", ""),
            "project_experimental_log": self.context_files.get(
                "experimental_log.md", ""
            ),
            "citation_checklist": paper_keys,
            "collected_papers": papers_payload,
        }

        writer_system_prompt = literature_review_agent_writter_prompt.format(
            paper_count=len(papers),
            min_cite_paper_count=int(len(papers) * 0.9),
            cutoff_date=cutoff_date,
        )

        template = context_payload["template.tex"]
        try:
            macros = template_macros_summary(
                template, os.path.dirname(self.context_paths["template.tex"])
            )
        except Exception as e:  # never block writing on the summary
            print(f"Warning: could not summarize the template macros: {e}")
            macros = "(not available)"
        user_prompt = "Generate the LaTeX for Introduction and Related Work sections."
        sections = "\n\n".join(
            f"=== {name} ===\n{value}"
            for name, value in [
                (
                    "intro_related_work_plan",
                    json.dumps(context_payload["intro_related_work_plan"], indent=1),
                ),
                ("project_idea", context_payload["project_idea"]),
                (
                    "project_experimental_log",
                    context_payload["project_experimental_log"],
                ),
                ("citation_checklist", json.dumps(paper_keys)),
                ("collected_papers", json.dumps(papers_payload, indent=1)),
                ("TEMPLATE PACKAGES AND MACROS", macros),
                ("template.tex", template),
            ]
        )
        response_dict = llm.generate(
            LLMRequest(
                parts=[
                    Part.text_part(user_prompt),
                    Part.text_part(sections),
                ],
                system=writer_system_prompt,
                parser=parse_gemini_latex_results,
            ),
            model=self.model_name,
        )
        return response_dict["parsed_response"]

    def _generate_key(self, authors_raw, year, title):
        if not authors_raw:
            first_author = "Unknown"
        elif isinstance(authors_raw[0], dict):
            first_author = authors_raw[0]["name"].split()[-1]
        else:
            first_author = str(authors_raw[0]).split()[-1]

        clean_author = re.sub(r"[^a-zA-Z]", "", first_author).capitalize()
        year_str = str(year) if year else "2024"
        clean_title_str = re.sub(r"[^a-zA-Z0-9\s]", "", title.lower())
        words = clean_title_str.split()
        stopwords = {
            "the",
            "a",
            "an",
            "in",
            "on",
            "at",
            "for",
            "to",
            "of",
            "and",
            "is",
            "are",
            "with",
            "by",
            "study",
        }
        meaningful = [w.capitalize() for w in words if w not in stopwords]
        title_part = "".join(meaningful[:2]) if meaningful else "Paper"
        return f"{clean_author}{year_str}{title_part}"

    def _generate_bibtex(self, papers: List[PaperData]) -> str:
        entries = []
        seen_keys = set()
        for p in papers:
            base_key = p.citation_key
            unique_key = base_key
            suffix = "a"
            while unique_key in seen_keys:
                unique_key = f"{base_key}{suffix}"
                suffix = chr(ord(suffix) + 1)
            p.citation_key = unique_key
            seen_keys.add(unique_key)
            entries.append(bibtex_entry(p))
        return "\n\n".join(entries)

    def _generate_citation_map(self, papers: List[PaperData]) -> Dict[str, Dict]:
        return {
            p.citation_key: {
                "citation_key": p.citation_key,
                "title": p.title,
                "authors": p.authors,
                "venue": p.venue,
                "year": p.year,
                "abstract": p.abstract.strip(),
            }
            for p in papers
            if p.abstract
        }

    def _save_outputs(self, latex, bibtex, citation_map, outline, outline_path):
        with open(
            f"{self.output_dir}/updated_template.tex", "w", encoding="utf-8"
        ) as f:
            f.write(latex)
        with open(f"{self.output_dir}/references.bib", "w", encoding="utf-8") as f:
            f.write(bibtex)
        with open(f"{self.output_dir}/citation_map.json", "w", encoding="utf-8") as f:
            json.dump(citation_map, f, indent=4)
        with open(outline_path, "w", encoding="utf-8") as f:
            json.dump(outline, f, indent=4)

    def _load_context_files(self) -> Dict[str, str]:
        loaded = {}
        for name, path in self.context_paths.items():
            if os.path.exists(path):
                with open(path, "r") as f:
                    loaded[name] = f.read()
            else:
                loaded[name] = ""
        return loaded

    def _normalize_title(self, title):
        return re.sub(r"[^a-z0-9]", "", title.lower())
