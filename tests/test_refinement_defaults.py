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

"""One refinement iteration by default, honest scoping in the writing
prompts, and resuming a run recorded with the old default of 3."""

import inspect
import os

from tests.test_pipeline import (  # noqa: F401  (env and fake_latex are fixtures)
    Script as PipelineScript,
    _base_dir,
    _install,
    _state,
    _write,
    env,
    fake_latex,
)
from tests.test_text_prompts import (  # noqa: F401  (cra is a fixture)
    DRAFT,
    Script,
    _doc,
    _refined,
    _run,
    cra,
)


def test_one_iteration_is_the_default_everywhere():
    import paper_writing_cli
    from methods.agents.content_refinement_agent import ContentRefinementAgent
    from methods.paper_writer import write_single_paper as plain
    from methods.paper_writer_with_plotting import write_single_paper as plotting
    from methods.pipeline import PaperConfig

    for fn in (ContentRefinementAgent.__init__, plain, plotting):
        assert inspect.signature(fn).parameters["max_reflections"].default == 1
    assert PaperConfig(base_dir="b", latex_template_dir="t").max_reflections == 1
    source = inspect.getsource(paper_writing_cli.main)
    assert '"--max_reflections",\n        type=int,\n        default=1,' in source


def test_default_flow_review_rewrite_review_decide_format(cra, fake, tmp_path):
    script = Script(
        refines=[_refined(_doc("better"))],
        score=lambda text: 5 if "better" in text else 4,
    )
    _, worklog, final = _run(cra, fake, tmp_path, script)  # no max_reflections
    reviews = ["review"] * 3 + ["meta"]
    assert script.kinds == reviews + ["refine"] + reviews + ["format_review"]
    assert list(worklog) == ["v1"]
    assert worklog["v1"]["outcome"] == "ACCEPTED_SCORE_INCREASE"
    assert final == _doc("better")


def test_default_flow_reverts_a_worse_rewrite(cra, fake, tmp_path):
    script = Script(
        refines=[_refined(_doc("worse"))],
        score=lambda text: 3 if "worse" in text else 4,
    )
    _, worklog, final = _run(cra, fake, tmp_path, script)
    assert worklog["v1"]["outcome"] == "REJECTED_SCORE_DECREASE"
    assert final == DRAFT
    assert script.kinds[-1] == "format_review"


def test_resuming_a_run_recorded_with_three_iterations(tmp_path, env, fake_latex):
    """The refinement inputs change (3 -> 1), so refinement and compile rerun;
    every earlier stage is skipped, and the calls of iteration 1 (same
    requests as before) are replayed from the call cache."""
    first = PipelineScript()
    _install(first)
    base = _base_dir(tmp_path)
    assert _write(base, False, max_reflections=3)
    assert first.answered["refine"] == 3

    second = PipelineScript()
    _install(second)
    assert _write(base, False)  # the new default, 1
    stages = _state(base)["stages"]
    assert stages["outline"]["attempts"] == 1
    assert stages["section_writing"]["attempts"] == 1
    assert stages["refinement"]["attempts"] == 2
    assert stages["refinement"]["inputs"]["max_reflections"] == 1
    assert sum(second.answered.values()) == 0  # everything replayed
    assert os.path.exists(os.path.join(base, "final_paper.pdf"))


def test_no_prompt_tells_the_model_to_hide_limitations():
    from methods.prompts.content_refinement_agent import (
        content_refinement_agent_system_prompt,
        format_fix_system_prompt,
    )
    from methods.prompts.literature_review_agent import (
        literature_review_agent_writter_prompt,
    )
    from methods.prompts.outline_agent import outline_agent_system_prompt
    from methods.prompts.section_writing_agent import section_writing_agent_prompt

    lit = literature_review_agent_writter_prompt.format(
        paper_count=2, min_cite_paper_count=1, cutoff_date="2024-11"
    )
    writers = [
        content_refinement_agent_system_prompt,
        section_writing_agent_prompt,
        lit,
    ]
    for prompt in writers + [format_fix_system_prompt, outline_agent_system_prompt]:
        assert "Never explicitly state a limitation" not in prompt
        assert "never state a limitation" not in prompt.lower()
    for prompt in writers:
        assert "Honest scoping" in prompt
        assert "State limitations plainly" in prompt
