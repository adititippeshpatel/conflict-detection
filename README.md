\# Scientific Conflict Detection (Assignment 1: Prompting)



This repository contains the paper pairs, gold-standard reference labels, prompting script, and model outputs for Assignment 1: Detecting Scientific Conflicts with Prompting (Engineering with Generative AI, Winter 2026/27). The same three paper pairs and repository will be reused across Assignments 2 and 3.



\## Project Structure



\- `data/pairs\_input.json`: Input abstracts and metadata for the three conflicting paper pairs (`pair-1-ltsf`, `pair-2-attention`, `pair-3-emergence`).

\- `gold\_labels/`: Reference annotation JSON files (`pair1.json`, `pair2.json`, `pair3.json`) for each pair.

\- `run\_prompts.py`: Runs `zero\_shot` and `structured\_comparison` prompting strategies across all pairs and saves JSON outputs to `results/`.

\- `results/`: Generated model outputs (`all\_runs.json` and individual pair-strategy JSON files).



\## How to Run



1\. Set your Gemini API key in PowerShell (do not save your API key in the repository):

&#x20;  ```powershell

&#x20;  $env:GEMINI\_API\_KEY="your\_api\_key\_here"

