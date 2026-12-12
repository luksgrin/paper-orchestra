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

"""Side-by-side judgments (autoraters.sxs_paper_quality, judge role = opus)
of old-prompt vs new-prompt PDFs, in both orders (phase 8).

    python spikes/prompt_eval/sxs_pairs.py <out.json> <old.pdf> <new.pdf> [...]
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from spikes.prompt_eval.stage_eval import activate_config  # noqa: E402


def main():
    out, pdfs = sys.argv[1], sys.argv[2:]
    os.environ["PAPER_ORCHESTRA_CACHE_DIR"] = out + ".cache"
    activate_config()
    from autoraters.sxs_paper_quality import rate_sxs_paper_quality

    results = []
    for old, new in zip(pdfs[0::2], pdfs[1::2]):
        a = rate_sxs_paper_quality(old, new).get("winner")  # paper_1 = old
        b = rate_sxs_paper_quality(new, old).get("winner")  # paper_1 = new
        flip = {"paper_1": "paper_2", "paper_2": "paper_1"}.get(b, b)
        votes = [{"paper_1": "old", "paper_2": "new"}.get(w, "tie") for w in (a, flip)]
        results.append({"old": old, "new": new, "votes": votes})
        print(results[-1], flush=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
