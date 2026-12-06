"""Pre-refactor copies of gemini_utils.py, openai_utils.py and
llm_backend_utils.py (commit 290527d), kept only so tests/test_parity.py can
check that the new backends send the SDK exactly what the old code sent.
The only edit is llm_backend_utils.py importing its siblings from here.
They import the SDKs at module level, so the parity tests skip when an SDK
is not installed. Delete this package once the parity checks are no longer
wanted.
"""
