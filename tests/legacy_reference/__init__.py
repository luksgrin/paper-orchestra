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

"""Pre-refactor copies of gemini_utils.py, openai_utils.py and
llm_backend_utils.py (commit 290527d), kept only so tests/test_parity.py can
check that the new backends send the SDK exactly what the old code sent.
The only edit is llm_backend_utils.py importing its siblings from here.
They import the SDKs at module level, so the parity tests skip when an SDK
is not installed. Delete this package once the parity checks are no longer
wanted.
"""
