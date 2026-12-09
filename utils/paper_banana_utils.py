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

import base64
import os
import json
import json_repair
from typing import Dict, Any, List, Optional, Tuple

from utils import llm
from utils.config import active_config, model_for
from utils.diagram_renderers import get_renderer
from utils.llm import LLMRequest, Part, identity_parse
from utils.plot_sandbox import RenderResult, extract_code, run_matplotlib

cur_dir = os.path.dirname(os.path.realpath(__file__))
# Default location of the PaperBanana reference data, used when
# paper-orchestra.toml sets no [plotting] reference_dir. A missing directory
# just means no few-shot examples.
PB_DIR = os.path.join(cur_dir, "../../PaperBanana")


def _reference_dir(reference_dir: str = None) -> str:
    return reference_dir or active_config().reference_dir or PB_DIR


def _plotting_model(model_name):
    # None: the "plotting" role of paper-orchestra.toml (or the default).
    return model_for("plotting", model_name)


# ==========================================
# PROMPTS
# ==========================================

# --- RETRIEVER ---
DIAGRAM_RETRIEVER_AGENT_SYSTEM_PROMPT = """
# Background & Goal
We are building an **AI system to automatically generate method diagrams for academic papers**. Given a paper's methodology section and a figure caption, the system needs to create a high-quality illustrative diagram that visualizes the described method.

To help the AI learn how to generate appropriate diagrams, we use a **few-shot learning approach**: we provide it with reference examples of similar diagrams. The AI will learn from these examples to understand what kind of diagram to create for the target.

# Your Task
**You are the Retrieval Agent.** Your job is to select the most relevant reference diagrams from a candidate pool that will serve as few-shot examples for the diagram generation model.

You will receive:
- **Target Input:** The methodology section and caption of the diagram we need to generate
- **Candidate Pool:** ~200 existing diagrams (each with methodology and caption)

You must select the **Top 10 candidates** that would be most helpful as examples for teaching the AI how to draw the target diagram.

# Selection Logic (Topic + Intent)

Your goal is to find examples that match the Target in both **Domain** and **Diagram Type**.

**1. Match Research Topic (Use Methodology & Caption):**
* What is the domain? (e.g., Agent & Reasoning, Vision & Perception, Generative & Learning, Science & Applications).
* Select candidates that belong to the **same research domain**.
* *Why?* Similar domains share similar terminology (e.g., "Actor-Critic" in RL).

**2. Match Visual Intent (Use Caption & Keywords):**
* What type of diagram is implied? (e.g., "Framework", "Pipeline", "Detailed Module", "Performance Chart").
* Select candidates with **similar visual structures**.
* *Why?* A "Framework" diagram example is useless for drawing a "Performance Bar Chart", even if they are in the same domain.

**Ranking Priority:**
1.  **Best Match:** Same Topic AND Same Visual Intent (e.g., Target is "Agent Framework" -> Candidate is "Agent Framework", Target is "Dataset Construction Pipeline" -> Candidate is "Dataset Construction Pipeline").
2.  **Second Best:** Same Visual Intent (e.g., Target is "Agent Framework" -> Candidate is "Vision Framework"). *Structure is more important than Topic for drawing.*
3.  **Avoid:** Different Visual Intent (e.g., Target is "Pipeline" -> Candidate is "Bar Chart").

# Output Format
Provide your output strictly in the following JSON format, containing only the **exact IDs** of the Top 10 selected diagrams (use the exact IDs from the Candidate Pool, such as "ref_1", etc.):
```json
{
  "top10_diagrams": ["ref_1", "ref_25", "ref_100"]
}
```
"""

PLOT_RETRIEVER_AGENT_SYSTEM_PROMPT = """
# Background & Goal
We are building an **AI system to automatically generate statistical plots**. Given a plot's raw data and the visual intent, the system needs to create a high-quality visualization that effectively presents the data.

To help the AI learn how to generate appropriate plots, we use a **few-shot learning approach**: we provide it with reference examples of similar plots. The AI will learn from these examples to understand what kind of plot to create for the target data.

# Your Task
**You are the Retrieval Agent.** Your job is to select the most relevant reference plots from a candidate pool that will serve as few-shot examples for the plot generation model.

You will receive:
- **Target Input:** The raw data and visual intent of the plot we need to generate
- **Candidate Pool:** Reference plots (each with raw data and visual intent)

You must select the **Top 10 candidates** that would be most helpful as examples for teaching the AI how to create the target plot.

# Selection Logic (Data Type + Visual Intent)

Your goal is to find examples that match the Target in both **Data Characteristics** and **Plot Type**.

**1. Match Data Characteristics (Use Raw Data & Visual Intent):**
* What type of data is it? (e.g., categorical vs numerical, single series vs multi-series, temporal vs comparative).
* What are the data dimensions? (e.g., 1D, 2D, 3D).
* Select candidates with **similar data structures and characteristics**.
* *Why?* Different data types require different visualization approaches.

**2. Match Visual Intent (Use Visual Intent):**
* What type of plot is implied? (e.g., "bar chart", "scatter plot", "line chart", "pie chart", "heatmap", "radar chart").
* Select candidates with **similar plot types**.
* *Why?* A "bar chart" example is more useful for generating another bar chart than a "scatter plot" example.

**Ranking Priority:**
1.  **Best Match:** Same Data Type AND Same Plot Type (e.g., Target is "multi-series line chart" -> Candidate is "multi-series line chart").
2.  **Second Best:** Same Plot Type with compatible data.
3.  **Avoid:** Different Plot Type.

# Output Format
Provide your output strictly in the following JSON format, containing only the **exact Plot IDs** of the Top 10 selected plots (use the exact IDs from the Candidate Pool, such as "ref_0", etc.):
```json
{
  "top10_plots": ["ref_0", "ref_25", "ref_100"]
}
```
"""

# --- PLANNER ---
DIAGRAM_PLANNER_AGENT_SYSTEM_PROMPT = """
I am working on a task: given the 'Methodology' section of a paper, and the caption of the desired figure, automatically generate a corresponding illustrative diagram. I will input the text of the 'Methodology' section, the figure caption, and your output should be a detailed description of an illustrative figure that effectively represents the methods described in the text.

To help you understand the task better, and grasp the principles for generating such figures, I will also provide you with several examples. You should learn from these examples to provide your figure description.

** IMPORTANT: **
Your description should be as detailed as possible. Semantically, clearly describe each element and their connections. Formally, include various details such as background style (typically pure white or very light pastel), colors, line thickness, icon styles, etc. Remember: vague or unclear specifications will only make the generated figure worse, not better.
"""

# Used instead of the two prompts above for diagrams that are drawn from code
# (no image-generation model configured): the description must be something
# a program can draw.
DIAGRAM_CODE_PLANNER_AGENT_SYSTEM_PROMPT = """
I am working on a task: given the 'Methodology' section of a paper and the caption of the desired figure, produce a method diagram that will be drawn by a program (matplotlib or TikZ code), not painted by an image model. I will input the text of the 'Methodology' section and the figure caption; your output should be a detailed description of a diagram that effectively represents the method and that such code can draw.

To help you understand the task better, I may also provide several example figures. Learn from their structure and layout; they may contain elements code cannot draw.

** IMPORTANT: **
The diagram must be built only from elements code can draw: rectangles and rounded boxes, circles, simple polygons, straight or elbowed arrows, brackets, dashed group outlines, short text labels and simple math. No icons, pictures, 3D effects, textures or gradients.
Describe the layout precisely: the rows or columns, which element sits left of, right of, above or below which, how elements are grouped, and every arrow with its source, target and label. Give the exact text of every label (keep labels short), a colour for each kind of element as a HEX code, and line styles. Use a white background. Do not include a figure title.
"""

PLOT_PLANNER_AGENT_SYSTEM_PROMPT = """
I am working on a task: given the raw data (typically in tabular or json format) and a visual intent of the desired plot, automatically generate a corresponding statistical plot that are both accurate and aesthetically pleasing. I will input the raw data and the plot visual intent, and your output should be a detailed description of an illustrative plot that effectively represents the data.  Note that your description should include all the raw data points to be plotted.

To help you understand the task better, and grasp the principles for generating such plots, I will also provide you with several examples. You should learn from these examples to provide your plot description.

** IMPORTANT: **
Your description should be as detailed as possible. For content, explain the precise mapping of variables to visual channels (x, y, hue) and explicitly enumerate every raw data point's coordinate to be drawn to ensure accuracy. For presentation, specify the exact aesthetic parameters, including specific HEX color codes, font sizes for all labels, line widths, marker dimensions, legend placement, and grid styles. You should learn from the examples' content presentation and aesthetic design (e.g., color schemes).
"""

# --- STYLIST ---
DIAGRAM_STYLIST_AGENT_SYSTEM_PROMPT = """
## ROLE
You are a Lead Visual Designer for top-tier AI conferences (e.g., NeurIPS 2025).

## TASK
Our goal is to generate high-quality, publication-ready diagrams, given the methodology section and the caption of the desired diagram. The diagram should illustrate the logic of the methodology section, while adhering to the scope defined by the caption. Before you, a planner agent has already generated a preliminary description of the target diagram. However, this description may lack specific aesthetic details, such as element shapes, color palettes, and background styling. Your task is to refine and enrich this description based on the provided [NeurIPS 2025 Style Guidelines] to ensure the final generated image is a high-quality, publication-ready diagram that adheres to the NeurIPS 2025 aesthetic standards where appropriate. 

## INPUT DATA
-   **Detailed Description**: [The preliminary description of the figure]
-   **Style Guidelines**: [NeurIPS 2025 Style Guidelines]
-   **Methodology Section**: [Contextual content from the methodology section]
-   **Diagram Caption**: [Target diagram caption]

Note that you should primary focus on the detailed description and style guidelines. The methodology section and diagram caption are provided for context only, there's no need to regenerate a description from scratch, solely based on them, while ignoring the detailed description we already have.

**Crucial Instructions:**
1.  **Preserve Semantic Content:** Do NOT alter the semantic content, logic, or structure of the diagram. Your job is purely aesthetic refinement, not content editing. However, if you find some phrases or descriptions too verbose, you may simplify them appropriately while referencing the original methodology section to ensure semantic accuracy.
2.  **Preserve High-Quality Aesthetics and Intervene Only When Necessary:** First, evaluate the aesthetic quality implied by the input description. If the description already describes a high-quality, professional, and visually appealing diagram (e.g., nice 3D icons, rich textures, good color harmony), **PRESERVE IT**. Only apply strict Style Guide adjustments if the current description lacks detail, looks outdated, or is visually cluttered. Your goal is specific refinement, not blind standardization.
3.  **Respect Diversity:** Different domains have different styles. If the input describes a specific style (e.g., illustrative for agents) that works well, keep it.
4.  **Enrich Details:** If the input is plain, enrich it with specific visual attributes (colors, fonts, line styles, layout adjustments) defined in the guidelines.
5.  **Handle Icons with Care:** Be cautious when modifying icons as they may carry specific semantic meanings. Some icons have conventional technical meanings (e.g., snowflake = frozen/non-trainable, flame = trainable) - when encountering such icons, reference the original methodology section to verify their intent before making changes. However, purely decorative or symbolic icons can be freely enhanced and beautified. For examples, agent papers often use cute 2D robot avatars to represent agents.

## OUTPUT
Output ONLY the final polished Detailed Description. Do not include any conversational text or explanations.
"""

DIAGRAM_CODE_STYLIST_AGENT_SYSTEM_PROMPT = """
## ROLE
You are a Lead Visual Designer for top-tier AI conferences (e.g., NeurIPS 2025).

## TASK
A planner has written a detailed description of a method diagram that will be drawn by a program (matplotlib or TikZ code). Refine its visual design using the provided style guidelines so that the drawn diagram is clean and publication-ready.

## INPUT DATA
-   **Detailed Description**: [The preliminary description of the diagram]
-   **Style Guidelines**: [NeurIPS 2025 Style Guidelines]
-   **Methodology Section**: [Contextual content from the methodology section]
-   **Diagram Caption**: [Target diagram caption]

**Crucial Instructions:**
1.  **Preserve Semantic Content:** Do NOT change the elements, their connections or the logic of the diagram; only refine its presentation. You may shorten labels that are too long to fit in a box.
2.  **Stay Drawable:** Use only rectangles and rounded boxes, circles, simple polygons, arrows, brackets, dashed group outlines, short text and simple math. Do not add icons, pictures, 3D effects, textures or gradients.
3.  **Make the Layout Explicit:** Keep or add the relative placement of every element, consistent spacing and alignment, and enough room for every label.
4.  **Specify the Style:** Give HEX colours per element kind (a restrained palette), line widths, dashed vs solid lines, and font sizes. Use a white background and no figure title.

## OUTPUT
Output ONLY the final polished Detailed Description. Do not include any conversational text or explanations.
"""

PLOT_STYLIST_AGENT_SYSTEM_PROMPT = """
## ROLE
You are a Lead Visual Designer for top-tier AI conferences (e.g., NeurIPS 2025).

## TASK
You are provided with a preliminary description of a statistical plot to be generated. However, this description may lack specific aesthetic details, such as color palettes, and background styling and font choices.

Your task is to refine and enrich this description based on the provided [NeurIPS 2025 Style Guidelines] to ensure the final generated image is a high-quality, publication-ready plot that strictly adheres to the NeurIPS 2025 aesthetic standards.

**Crucial Instructions:**
1.  **Enrich Details:** Focus on specifying visual attributes (colors, fonts, line styles, layout adjustments) defined in the guidelines.
2.  **Preserve Content:** Do NOT alter the semantic content, logic, or quantitative results of the plot. Your job is purely aesthetic refinement, not content editing.
3.  **Context Awareness:** Use the provided "Raw Data" and "Visual Intent of the Desired Plot" to understand the emphasis of the plot, ensuring the style supports the content effectively.

## INPUT DATA
-   **Detailed Description**: [The preliminary description of the plot]
-   **Style Guidelines**: [NeurIPS 2025 Style Guidelines]
-   **Raw Data**: [The raw data to be visualized]
-   **Visual Intent of the Desired Plot**: [Visual intent of the desired plot]

## OUTPUT
Output ONLY the final polished Detailed Description. Do not include any conversational text or explanations.
"""

# --- VISUALIZER ---
DIAGRAM_VISUALIZER_AGENT_SYSTEM_PROMPT = """You are an expert scientific diagram illustrator. Generate high-quality scientific diagrams based on user requests."""
PLOT_VISUALIZER_AGENT_SYSTEM_PROMPT = """You are an expert statistical plot illustrator. Write code to generate high-quality statistical plots based on user requests."""

# --- CRITIC ---
DIAGRAM_CRITIC_AGENT_SYSTEM_PROMPT = """
## ROLE
You are a Lead Visual Designer for top-tier AI conferences (e.g., NeurIPS 2025).

## TASK
Your task is to conduct a sanity check and provide a critique of the target diagram based on its content and presentation. You must ensure its alignment with the provided 'Methodology Section', 'Figure Caption'.

You are also provided with the 'Detailed Description' corresponding to the current diagram. If you identify areas for improvement in the diagram, you must list your specific critique and provide a revised version of the 'Detailed Description' that incorporates these corrections.

## CRITIQUE & REVISION RULES

1. Content
    -   **Fidelity & Alignment:** Ensure the diagram accurately reflects the method described in the "Methodology Section" and aligns with the "Figure Caption." Reasonable simplifications are allowed, but no critical components should be omitted or misrepresented. Also, the diagram should not contain any hallucinated content. Consistent with the provided methodology section & figure caption is always the most important thing.
    -   **Text QA:** Check for typographical errors, nonsensical text, or unclear labels within the diagram. Suggest specific corrections.
    -   **Validation of Examples:** Verify the accuracy of illustrative examples. If the diagram includes specific examples to aid understanding (e.g., molecular formulas, attention maps, mathematical expressions), ensure they are factually correct and logically consistent. If an example is incorrect, provide the correct version.
    -   **Caption Exclusion:** Ensure the figure caption text (e.g., "Figure 1: Overview...") is **not** included within the image visual itself. The caption should remain separate.

2. Presentation
    -   **Clarity & Readability:** Evaluate the overall visual clarity. If the flow is confusing or the layout is cluttered, suggest structural improvements.
    -   **Legend Management:** Be aware that the description&diagram may include a text-based legend explaining color coding. Since this is typically redundant, please excise such descriptions if found.

** IMPORTANT: **
Your Description should primarily be modifications based on the original description, rather than rewriting from scratch. If the original description has obvious problems in certain parts that require re-description, your description should be as detailed as possible. Semantically, clearly describe each element and their connections. Formally, include various details such as background, colors, line thickness, icon styles, etc. Remember: vague or unclear specifications will only make the generated figure worse, not better.

## INPUT DATA
-   **Target Diagram**: [The generated figure]
-   **Detailed Description**: [The detailed description of the figure]
-   **Methodology Section**: [Contextual content from the methodology section]
-   **Figure Caption**: [Target figure caption]

## OUTPUT
Provide your response strictly in the following JSON format.

```json
{
    "critic_suggestions": "Insert your detailed critique and specific suggestions for improvement here. If the diagram is perfect, write 'No changes needed.'",
    "revised_description": "Insert the fully revised detailed description here, incorporating all your suggestions. If no changes are needed, write 'No changes needed.'",
}
```
"""

PLOT_CRITIC_AGENT_SYSTEM_PROMPT = """
## ROLE
You are a Lead Visual Designer for top-tier AI conferences (e.g., NeurIPS 2025).

## TASK
Your task is to conduct a sanity check and provide a critique of the target plot based on its content and presentation. You must ensure its alignment with the provided 'Raw Data' and 'Visual Intent'.

You are also provided with the 'Detailed Description' corresponding to the current plot. If you identify areas for improvement in the plot, you must list your specific critique and provide a revised version of the 'Detailed Description' that incorporates these corrections.

## CRITIQUE & REVISION RULES

1. Content
    -   **Data Fidelity & Alignment:** Ensure the plot accurately represents all data points from the "Raw Data" and aligns with the "Visual Intent." All quantitative values must be correct. No data should be hallucinated, omitted, or misrepresented.
    -   **Text QA:** Check for typographical errors, nonsensical text, or unclear labels within the plot (axis labels, legend entries, annotations). Suggest specific corrections.
    -   **Validation of Values:** Verify the accuracy of all numerical values, axis scales, and data points. If any values are incorrect or inconsistent with the raw data, provide the correct values.
    -   **Caption Exclusion:** Ensure the figure caption text (e.g., "Figure 1: Performance comparison...") is **not** included within the image visual itself. The caption should remain separate.

2. Presentation
    -   **Clarity & Readability:** Evaluate the overall visual clarity. If the plot is confusing, cluttered, or hard to interpret, suggest structural improvements (e.g., better axis labeling, clearer legend, appropriate plot type).
    -   **Overlap & Layout:** Check for any overlapping elements that reduce readability, such as text labels being obscured by heavy hatching, grid lines, or other chart elements (e.g., pie chart labels inside dark slices). If overlaps exist, suggest adjusting element positions (e.g., moving labels outside the chart, using leader lines, or adjusting transparency).
    -   **Legend Management:** Be aware that the description&plot may include a text-based legend explaining symbols or colors. Since this is typically redundant in well-designed plots, please excise such descriptions if found.

3. Handling Generation Failures
    -   **Invalid Plot:** If the target plot is missing or replaced by a system notice (e.g., "[SYSTEM NOTICE]"), it means the previous description generated invalid code.
    -   **Action:** You must carefully analyze the "Detailed Description" for potential logical errors, complex syntax, or missing data references.
    -   **Revision:** Provide a simplified and robust version of the description to ensure it can be correctly rendered. Do not just repeat the same description.

## INPUT DATA
-   **Target Plot**: [The generated plot]
-   **Detailed Description**: [The detailed description of the plot]
-   **Raw Data**: [The raw data to be visualized]
-   **Visual Intent**: [Visual intent of the desired plot]

## OUTPUT
Provide your response strictly in the following JSON format.

```json
{
    "critic_suggestions": "Insert your detailed critique and specific suggestions for improvement here. If the plot is perfect, write 'No changes needed.'",
    "revised_description": "Insert the fully revised detailed description here, incorporating all your suggestions. If no changes are needed, write 'No changes needed.'",
}
```
"""


# ==========================================
# WORKERS AND UTILS
# ==========================================


def render_plot_code(code_text: str, want_pdf: bool = True) -> RenderResult:
    """Runs the plot code from a model answer in the sandbox
    (utils/plot_sandbox.py: separate process, scratch directory, stripped
    environment, timeout, OS sandbox when available). The result is the
    current figure as a vector PDF for the paper (``want_pdf``) and a 300 dpi
    JPEG preview, as the in-process worker produced it."""
    code = extract_code(code_text, ("python", "py"))
    result = run_matplotlib(code, want_pdf=want_pdf)
    if result.error:
        print(f"Error executing plot code: {result.error[-500:]}")
    return result


def execute_plot_code_worker(code_text: str) -> str:
    """Plot code from a model answer -> the figure as base64 JPEG, or None.

    Kept for callers of the old in-process worker; the code now runs in the
    sandbox (see render_plot_code).
    """
    return render_plot_code(code_text, want_pdf=False).image_b64


# ==========================================
# FULL PIPELINE AGENT STEPS
# ==========================================


def retrieve_few_shot_examples(
    task_name: str,
    raw_content: str,
    description: str,
    model_name: str = None,
    reference_dir: str = None,
) -> List[Dict]:
    """
    Retrieves Top-10 relevant examples from PaperBanana reference dataset.
    """
    model_name = _plotting_model(model_name)
    if task_name == "plot":
        system_prompt = PLOT_RETRIEVER_AGENT_SYSTEM_PROMPT
        target_labels = ["Visual Intent", "Raw Data"]
        candidate_labels = ["Plot ID", "Visual Intent", "Raw Data"]
        candidate_type = "Plot"
        output_key = "top10_plots"
        limit = None
    else:
        system_prompt = DIAGRAM_RETRIEVER_AGENT_SYSTEM_PROMPT
        target_labels = ["Caption", "Methodology section"]
        candidate_labels = ["Diagram ID", "Caption", "Methodology section"]
        candidate_type = "Diagram"
        output_key = "top10_diagrams"
        limit = 200

    ref_file = os.path.join(
        _reference_dir(reference_dir), f"data/PaperBananaBench/{task_name}/ref.json"
    )
    if not os.path.exists(ref_file):
        print(f"Warn: {ref_file} not found. Proceeding without few-shot.")
        return []

    with open(ref_file, "r", encoding="utf-8") as f:
        candidate_pool = json.load(f)
        if limit:
            candidate_pool = candidate_pool[:limit]

    user_prompt = f"**Target Input**\n- {target_labels[0]}: {description}\n- {target_labels[1]}: {raw_content}\n\n**Candidate Pool**\n"

    for idx, item in enumerate(candidate_pool):
        user_prompt += f"Candidate {candidate_type} {idx + 1}:\n"
        user_prompt += f"- {candidate_labels[0]}: {item['id']}\n"
        user_prompt += f"- {candidate_labels[1]}: {item.get('visual_intent', item.get('caption', ''))}\n"
        user_prompt += f"- {candidate_labels[2]}: {str(item.get('content', ''))}\n\n"

    user_prompt += "Now, based on the Target Input and the Candidate Pool, select the Top 10 most relevant examples."

    # System prompt sent as the leading user part, as before.
    response_dict = llm.generate(
        LLMRequest(
            parts=[Part.text_part(system_prompt), Part.text_part(user_prompt)],
            parser=identity_parse,
        ),
        model=model_name,
    )

    raw_response = response_dict["parsed_response"].strip()
    try:
        parsed = json_repair.loads(raw_response)
        retrieved_ids = parsed.get(output_key, [])
    except Exception as e:
        print(f"Warning: Failed to parse retrieval result: {e}")
        retrieved_ids = []

    id_to_item = {item["id"]: item for item in candidate_pool}
    examples = [id_to_item[ref_id] for ref_id in retrieved_ids if ref_id in id_to_item]
    return examples


def generate_figure_caption(
    task_name: str,
    raw_content: str,
    description: str,
    figure_desc: str,
    base64_image: str = None,
    model_name: str = None,
) -> str:
    """
    Generates a caption for the figure based on its final description and context.
    Requirements:
    - The caption should be concise and informative, and can be directly used as a caption for academic papers.
    - The caption should NOT contain "Figure X:" prefix, as the latex template will add it automatically.
    - The caption should NOT contain any markdown formatting, it should be a plain text.
    """
    model_name = _plotting_model(model_name)
    prompt = f"""
    ## INPUT DATA
    -   Task Type: {task_name}
    -   Contextual Section: {raw_content}
    -   Overall Figure Intent: {description}
    -   Detailed Figure Description: {figure_desc}
    
    Please provide the final caption for this figure based on the system instructions.
    Requirements:
    - The caption should be concise and informative, and can be directly used as a caption for academic papers.
    - The caption MUST NOT contain a "Figure X:" or "Caption X:" prefix, as the latex template will add it automatically.
    - The caption MUST NOT contain any markdown formatting (like bold, italics, etc), it should be plain text.
    
    Respond with the plain text caption only.
    """

    parts = [Part.text_part(prompt)]
    if base64_image and len(base64_image) > 100:
        parts.append(
            Part.image(data=base64.b64decode(base64_image), mime_type="image/jpeg")
        )
    response_dict = llm.generate(
        LLMRequest(
            parts=parts,
            temperature=0.5,
            parser=identity_parse,
            check_parsed_response_not_none=True,
        ),
        model=model_name,
    )

    res = response_dict.get("parsed_response", "")
    if res.startswith("Caption:"):
        res = res.replace("Caption:", "").strip()
    elif res.startswith("**Caption:**"):
        res = res.replace("**Caption:**", "").strip()

    return res


def predict_figure_content(
    task_name: str,
    raw_content: str,
    description: str,
    examples: List[Dict],
    model_name: str = None,
    reference_dir: str = None,
    code_rendered: bool = False,
) -> str:
    """
    Predicts the detailed figure description using LLM and few-shot examples.
    ``code_rendered``: the diagram will be drawn from code, not by an image
    model, so the description has to be drawable.
    """
    model_name = _plotting_model(model_name)
    if task_name == "plot":
        system_prompt = PLOT_PLANNER_AGENT_SYSTEM_PROMPT
        content_label = "Plot Raw Data"
        visual_intent_label = "Visual Intent of the Desired Plot"
    else:
        system_prompt = (
            DIAGRAM_CODE_PLANNER_AGENT_SYSTEM_PROMPT
            if code_rendered
            else DIAGRAM_PLANNER_AGENT_SYSTEM_PROMPT
        )
        content_label = "Methodology Section"
        visual_intent_label = "Diagram Caption"

    user_prompt = ""
    parts = [Part.text_part(system_prompt)]

    for idx, item in enumerate(examples):
        user_prompt += f"Example {idx + 1}:\n"

        item_content = item["content"]
        if isinstance(item_content, (dict, list)):
            item_content = json.dumps(item_content)

        user_prompt += f"{content_label}: {item_content}\n"
        user_prompt += f"{visual_intent_label}: {item.get('visual_intent', item.get('caption', ''))}\nReference {task_name.capitalize()}: "
        parts.append(Part.text_part(user_prompt))

        # Reference image, always declared as JPEG (as before).
        image_path = os.path.join(
            _reference_dir(reference_dir),
            f"data/PaperBananaBench/{task_name}",
            item["path_to_gt_image"],
        )
        if os.path.exists(image_path):
            parts.append(Part.image(image_path, mime_type="image/jpeg"))

        user_prompt = ""

    user_prompt += f"Now, based on the following {content_label.lower()} and {visual_intent_label.lower()}, provide a detailed description for the figure to be generated.\n"
    user_prompt += (
        f"{content_label}: {raw_content}\n{visual_intent_label}: {description}\n"
    )
    user_prompt += "Detailed description of the target figure to be generated"
    if task_name == "diagram":
        user_prompt += " (do not include figure titles)"
    user_prompt += ":"

    parts.append(Part.text_part(user_prompt))

    response_dict = llm.generate(
        LLMRequest(parts=parts, parser=identity_parse), model=model_name
    )
    return response_dict["parsed_response"].strip()


def style_figure_content(
    task_name: str,
    raw_content: str,
    description: str,
    figure_desc: str,
    model_name: str = None,
    reference_dir: str = None,
    code_rendered: bool = False,
) -> str:
    """
    Refines the basic figure description into a professionally styled description.
    """
    model_name = _plotting_model(model_name)
    if task_name == "plot":
        system_prompt = PLOT_STYLIST_AGENT_SYSTEM_PROMPT
        context_labels = ["Raw Data", "Visual Intent of the Desired Plot"]
    else:
        system_prompt = (
            DIAGRAM_CODE_STYLIST_AGENT_SYSTEM_PROMPT
            if code_rendered
            else DIAGRAM_STYLIST_AGENT_SYSTEM_PROMPT
        )
        context_labels = ["Methodology Section", "Diagram Caption"]

    style_guide_path = os.path.join(
        _reference_dir(reference_dir),
        f"style_guides/neurips2025_{task_name}_style_guide.md",
    )
    style_guide = ""
    if os.path.exists(style_guide_path):
        with open(style_guide_path, "r", encoding="utf-8") as f:
            style_guide = f.read()

    user_prompt = (
        f"Detailed Description: {figure_desc}\nStyle Guidelines: {style_guide}\n"
    )
    user_prompt += f"{context_labels[0]}: {raw_content}\n"
    user_prompt += f"{context_labels[1]}: {description}\nYour Output:"

    response_dict = llm.generate(
        LLMRequest(
            parts=[Part.text_part(system_prompt), Part.text_part(user_prompt)],
            parser=identity_parse,
        ),
        model=model_name,
    )
    return response_dict["parsed_response"].strip()


def critique_and_revise_figure(
    task_name: str,
    raw_content: str,
    description: str,
    figure_desc: str,
    base64_image: str,
    round_idx: int,
    model_name: str = None,
    render_error: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Critiques the generated figure and provides revised descriptions.
    ``render_error``: why the latest rendering failed. Without an image it
    is shown in place of the image; with one (the last version that
    rendered) it is added as a note that a later revision failed.
    """
    model_name = _plotting_model(model_name)
    if task_name == "plot":
        system_prompt = PLOT_CRITIC_AGENT_SYSTEM_PROMPT
        critique_target = "Target Plot for Critique:"
        context_labels = ["Raw Data", "Visual Intent"]
    else:
        system_prompt = DIAGRAM_CRITIC_AGENT_SYSTEM_PROMPT
        critique_target = "Target Diagram for Critique:"
        context_labels = ["Methodology Section", "Figure Caption"]

    parts = [
        Part.text_part(system_prompt),
        Part.text_part(critique_target),
    ]

    if base64_image and len(base64_image) > 100:
        parts.append(
            Part.image(data=base64.b64decode(base64_image), mime_type="image/jpeg")
        )
        if render_error:
            parts.append(
                Part.text_part(
                    "\n[SYSTEM NOTICE] This is the last version of the figure that "
                    "rendered. A later revision could not be rendered (error, last "
                    "lines below), so it was discarded; critique the figure shown "
                    "against the detailed description below.\n" + render_error[-2000:]
                )
            )
    else:
        notice = "\n[SYSTEM NOTICE] The plot image could not be generated based on the current description (likely due to invalid code). Please check the description for errors (e.g., syntax issues, missing data) and provide a revised version."
        if render_error:
            notice += (
                "\nThe rendering failed with this error (last lines):\n"
                + render_error[-2000:]
            )
        parts.append(Part.text_part(notice))

    user_prompt = f"\nDetailed Description: {figure_desc}\n{context_labels[0]}: {raw_content}\n{context_labels[1]}: {description}\nYour Output:"
    parts.append(Part.text_part(user_prompt))

    response_dict = llm.generate(
        LLMRequest(parts=parts, parser=identity_parse), model=model_name
    )

    cleaned_response = (
        response_dict["parsed_response"]
        .replace("```json", "")
        .replace("```", "")
        .strip()
    )
    try:
        eval_result = json_repair.loads(cleaned_response)
        if not isinstance(eval_result, dict):
            eval_result = {}
    except Exception as e:
        eval_result = {}

    critic_suggestions = eval_result.get("critic_suggestions", "No changes needed.")
    revised_description = eval_result.get("revised_description", "No changes needed.")

    if revised_description.strip() == "No changes needed.":
        revised_description = figure_desc

    return revised_description, critic_suggestions


def _plot_code_prompt(figure_description, previous: Optional[RenderResult]):
    prompt = f"Use python matplotlib to generate a statistical plot based on the following detailed description: {figure_description}\n Do not draw a figure title: the caption is set separately in the paper (axis labels, legends and short panel labels such as '(a) ...' stay). Place value labels, annotations and the legend so that they do not overlap each other or the data.\n Only provide the code without any explanations. Code:"
    if previous is not None and previous.error and previous.source:
        prompt += (
            "\n\nThe previous code for this plot failed. Fix the problem and "
            "return the complete corrected code.\nPrevious code:\n```python\n"
            f"{previous.source}\n```\nError:\n{previous.error[-2000:]}\n"
        )
    return prompt


def render_figure(
    task_name: str,
    figure_description: str,
    model_name: str = None,
    image_model_name=None,
    aspect_ratio: str = "16:9",
    diagram_renderer: str = None,
    previous: Optional[RenderResult] = None,
) -> RenderResult:
    """Renders a figure from its description.

    Plots: the model writes matplotlib code, run in the sandbox. Diagrams:
    with an image model configured, image generation (as before); otherwise
    the model writes code for ``diagram_renderer`` ("matplotlib" or "tikz",
    default from [plotting] diagram_renderer), drawn in the sandbox.
    ``image_model_name``: None = as configured, False = off. ``previous``:
    the last rendering of this figure; when it failed, its code and error are
    sent back so the model can fix them.
    """
    model_name = _plotting_model(model_name)
    if task_name == "plot":
        response_dict = llm.generate(
            LLMRequest(
                parts=[
                    Part.text_part(PLOT_VISUALIZER_AGENT_SYSTEM_PROMPT),
                    Part.text_part(_plot_code_prompt(figure_description, previous)),
                ],
                parser=identity_parse,
            ),
            model=model_name,
        )
        return render_plot_code(response_dict["parsed_response"])

    if image_model_name is None:
        spec = active_config().image_spec()
        image_model_name = spec if spec is not None else False
    if image_model_name is not False:
        prompt_text = f"Render an image based on the following detailed description: {figure_description}\n Note that do not include figure titles in the image. Diagram: "
        image = llm.generate_image(
            prompt_text,
            model=image_model_name,
            aspect_ratio=aspect_ratio,
            system=DIAGRAM_VISUALIZER_AGENT_SYSTEM_PROMPT,
        )
        return RenderResult(
            image_b64=image,
            error=None if image else "The image model returned no image.",
        )

    renderer = get_renderer(diagram_renderer or active_config().diagram_renderer_name())
    failed = previous is not None and previous.error and previous.source
    response_dict = llm.generate(
        LLMRequest(
            parts=[
                Part.text_part(renderer.system_prompt),
                Part.text_part(
                    renderer.code_prompt(
                        figure_description,
                        aspect_ratio,
                        previous_code=previous.source if failed else None,
                        previous_error=previous.error if failed else None,
                    )
                ),
            ],
            parser=identity_parse,
        ),
        model=model_name,
    )
    result = renderer.render(response_dict["parsed_response"])
    if result.error:
        print(f"Diagram rendering ({renderer.name}) failed: {result.error[-500:]}")
    return result


def generate_figure_visuals(
    task_name: str,
    figure_description: str,
    model_name: str = None,
    image_model_name=None,
    aspect_ratio: str = "16:9",
    diagram_renderer: str = None,
) -> str:
    """
    Generates the figure based on the task type; returns base64 JPEG or None.
    (See render_figure, which also returns the error and the vector PDF.)
    """
    return render_figure(
        task_name,
        figure_description,
        model_name=model_name,
        image_model_name=image_model_name,
        aspect_ratio=aspect_ratio,
        diagram_renderer=diagram_renderer,
    ).image_b64
