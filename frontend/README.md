# Paper Orchestra Frontend

> **Status in this fork:** this is the original project's Streamlit demo, and it is not maintained here. It offers only two Gemini models (used as both the writer and the reflection model), has no backend choice or other settings of this fork, and starts every run in a new directory, so interrupted runs are never resumed. The supported interface is the `paper-orchestra` CLI (see the [main README](../README.md)).

This directory contains the Streamlit frontend for Paper Orchestra.

## How to Launch the Demo Locally

1. Install the dependencies, including the `frontend` extra (Streamlit) and the LLM SDKs the pipeline needs. From the project root:
   ```bash
   cd paper-orchestra
   uv sync --extra frontend --extra gemini
   ```
   Without uv, `pip install -e ".[frontend,gemini]"` installs the same packages.
2. Run the Streamlit application from the project root:
   ```bash
   uv run streamlit run frontend/app.py
   ```
   (or `streamlit run frontend/app.py` in the environment you installed into with pip).
3. Open the URL provided in the terminal (usually `http://localhost:8501` or similar) in your browser.

## How to Kill Unfinished Writing Processes

The frontend launches a background process (`paper_writing_cli.py`) to handle the paper generation. 

### Automatic Cleanup
On Linux, the application is configured to automatically kill the background process if the Streamlit server process is stopped. Simply pressing **Ctrl+C** in the terminal where you ran `streamlit run` should clean up the running pipeline.

### Manual Cleanup
If you disconnect from the frontend or the server stops unexpectedly without cleaning up, you may have orphan processes running in the background. You can kill them manually using:

```bash
pkill -f paper_writing_cli.py
```

Or to find the process ID (PID) first:
```bash
pgrep -f paper_writing_cli.py
```
And then kill it:
```bash
kill <PID>
```
