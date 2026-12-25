# Security policy

## Supported versions

Security fixes are made to the latest released version.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Use GitHub's private vulnerability reporting (the **Security** tab of the
repository, then *Report a vulnerability*) and include what you found, how to reproduce it and what you think the impact is.
You can expect an answer within a week.

## What the project already does

* No telemetry and no network calls unless you load a URL or a cloud source, or use the optional local language model.
* SQL typed by the user (or written by the local model) is validated as read-only before it runs, and the engine itself is locked down: no file or network access, only the table `df`.
* Formulas are evaluated by a small safe interpreter, never with `eval`.
* Excel exports store text that starts with `=` as text, not as a formula.
* The model API listens only on this computer unless a token is required.

## Things to be aware of

* **Model packages (`.klmodel`, `.pkl`) are pickle files.** They are opened with a restricted loader that refuses the usual attack payloads (`os.system`, `subprocess`, `eval`, file readers), but that is defence in depth and not a sandbox: only open files you created or trust. The dashboard asks you to confirm.
* **The dashboard has no login.** It is meant for your own computer. The Docker setup publishes it on `127.0.0.1` only; to share it, put it behind a proxy that authenticates.
* **CSV exports keep your values as they are.** A cell that starts with `=`, `+`, `-` or `@` is written unchanged to CSV, and a spreadsheet may read it as a formula if you open the file there. Excel exports (`.xlsx`) store such cells as text.
* **A language model on another machine receives summaries of your data.** The default is `localhost`; a remote address is only accepted from `OLLAMA_HOST` or the file in your user folder, never from a `kikolens.toml` in the current folder.
* **A recipe that fingerprints columns stores its salt in clear text.** Keep such recipes private if the fingerprints must stay unlinkable.
* Synthetic data lowers the risk of exposing people but does not remove it; check the privacy figures in its report.
