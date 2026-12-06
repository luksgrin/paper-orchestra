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

"""Regenerates the pre-rendered figure for the synthetic test paper.

The numbers are the fabricated values from Table 2 of experimental_log.md.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EPOCHS = [10, 30, 60, 100, 150, 200, 250, 300]
CURVES = {
    "Scratch": [14.2, 38.6, 54.3, 62.8, 67.5, 70.1, 71.8, 72.4],
    "Logit KD": [16.8, 43.1, 60.2, 68.4, 72.9, 75.6, 77.2, 77.8],
    "WarmStart-KD (ours)": [24.5, 55.7, 67.9, 72.6, 75.4, 77.5, 78.9, 79.4],
}
STYLES = {
    "Scratch": {"color": "#7a7a7a", "marker": "o"},
    "Logit KD": {"color": "#2f6fb0", "marker": "s"},
    "WarmStart-KD (ours)": {"color": "#c8553d", "marker": "^"},
}

out = Path(__file__).parent / "raw_materials" / "figures" / "accuracy_vs_epochs.png"

fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.axvspan(0, 30, color="#c8553d", alpha=0.08, lw=0)
ax.text(34, 3, "warm-start phase", ha="left", va="bottom", fontsize=8, color="#c8553d")
for name, values in CURVES.items():
    ax.plot(EPOCHS, values, label=name, lw=1.8, ms=4.5, **STYLES[name])
ax.set_xlabel("Epoch")
ax.set_ylabel("Test top-1 accuracy (%)")
ax.set_xlim(0, 305)
ax.set_ylim(0, 85)
ax.grid(alpha=0.25, lw=0.6)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(out, dpi=200)
print(f"wrote {out}")
