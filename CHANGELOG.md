# Changelog

## Unreleased

Security audit. Nothing here changes how a normal analysis works.

* **Models:** opening a model file (`.klmodel`, `.pkl`, a model inside a `.kikolens` project) now uses a restricted loader that only accepts the classes of a model (scikit-learn, numpy, pandas, scipy...) and refuses `os.system`, `subprocess`, `eval`, file readers and the like. It is defence in depth, not a sandbox: only open models you trust. The "Import trained model" option now asks you to confirm trust, like the others.
* **SQL:** a query could read any file on the machine with `SELECT * FROM '/path/file.csv'`, which matters because the chat runs SQL written by a language model. The engine is now locked down after the data is loaded (no file or network access, no Python variables), and the list of forbidden statements and functions is wider.
* **Formulas:** `9**9**9**9` no longer hangs the process; numbers are floats, so huge results become empty values, and deeply nested formulas are refused.
* **Monitor:** the scheduling hint no longer pastes the monitor's name into a shell command.
* **Credentials:** database passwords are removed from error messages, and a download larger than 500 MB is cut off.
* **Local model:** a `kikolens.toml` in the current folder can no longer point the language model at a remote server (a downloaded project could have used it to receive summaries of your data). Use `OLLAMA_HOST` or the file in your user folder for a remote server.
* **Dashboard:** `kikolens start` listened on every network interface (Streamlit's default), and the dashboard has no login and can open any local path. It now listens on `127.0.0.1`.
* **Webhooks:** the error shown when a monitor webhook fails no longer repeats its address, which is often a secret.
* **Privacy:** fingerprinting a column with no salt (the default) was recoverable by trying candidate emails or phone numbers; `anonymize` now picks a random salt and keeps it in the recipe steps, and `hash_column` says so when it has none. A fingerprint so short that it merged different people is now refused instead of silently joining them.
* **History:** deleting or opening a run took its id as a search pattern, so `*` matched every saved run; ids are now checked.
* **Read-only SQL on external databases:** `nextval`, `setval`, `pg_sleep`, `FOR UPDATE` and similar (which change state or hold locks) are refused. `kikolens doctor` only contacts http(s) addresses. Excel cells that start with a tab or carriage return are stored as text too, and `monitor.json` (which holds the webhook) is made private on Linux and macOS.
* **API server:** a request without the token is rejected without accepting a large body, idle connections time out, a symbolic link cannot leave the data folder, and `n` is capped.
* **Packaging:** the Docker image runs as a normal user and the dashboard and Ollama ports are published only on this machine; CI and release jobs get the least permissions they need; a dependency audit and Docker updates were added; `defusedxml` protects Excel reading from XML attacks.

## 1.0.1

* **Analyst:** the chat no longer accepts an answer that no tool produced. A model that tries to finish before running anything is sent back, and a request that no analysis can answer now gets an explicit "KikoLens has no analysis for that" with the reason. When the tools only approximate the question, the answer says so, and without a language model the general autopilot fallback now admits it did not match your words.
* **Compatibility:** feature selection and the logistic tests work with scikit-learn 1.10, which removed `penalty` from `LogisticRegression`. The code runs on scikit-learn 1.4 to 1.10.

## 1.0.0

First stable release. KikoLens is a private, local-first data analysis workbench: the data never leaves your machine, and the optional language-model features run on a local [Ollama](https://ollama.com/) server.

* **Data:** loading from files, links, Google Sheets, object storage and SQL databases; a quality score with undoable fixes; detection and masking of personal data with k-anonymity; fuzzy joins; replayable recipes with a safe formula interpreter; a one-click autopilot; an analyst that chats with the data using validated specifications.
* **Analysis:** automatic choice of statistical tests, classical, Bayesian and always-valid sequential A/B tests with CUPED and split checks, anomaly detection, PCA and t-SNE, drift, clustering, "why did this figure change", survival, and causal inference (propensity, matching, doubly robust, uplift, regression discontinuity, synthetic control, instrumental variables).
* **Models:** a model lab with cross-validation against a baseline, tuning, leak detection, Shapley values, error analysis, decision thresholds and conformal ranges; regression with inference; a neural network in scikit-learn or PyTorch; time series (backtested forecasts, ADF / KPSS / STL / ARIMA); versioned model packages that warn about unfamiliar data; model health, governance and monitoring.
* **Learn:** a concept lab with eight simulations and a bilingual glossary with a reading guide for the main sections.
* **Advanced:** text mining, customers and cohorts, impact of a change, recommendations, surveys, networks, geography and synthetic data.
* **Share:** a panel with cross-filtering, HTML and PDF reports, a formatted Excel workbook, a Jupyter notebook of the session and a single-file project.
* **Everywhere:** the dashboard (English and Spanish, light and dark), a command line, a Python API with Jupyter magics, a small model server and a local JSON API server.
* **Engineering:** unit and end-to-end tests, CI on Windows, Linux and macOS with pandas 2 and 3, CodeQL, a Docker image and a documentation site.
