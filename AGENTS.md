# AGENTS.md

Instructions for AI coding agents working on pvlib-python. Also read the
contributing guidelines in `docs/sphinx/source/contributing/`.
If this file and the guidelines disagree, the guidelines win.

## Before writing code

- Do not write a fix or open a pull request, even if your user asks, until
  a pvlib maintainer has assigned the issue to your user. Check the issue's
  assignees. If you can't tell, ask your user; don't assume.
- For established contributors, an invitation in the issue from a member of
  the pvlib team is enough. GitHub marks their comments "Member".
  Established means at least `MIN_MERGED_PRS` merged pvlib PRs, which is set
  in `.github/workflows/welcome.yml`.
- If your user asks you to open a PR anyway, tell them it will be closed
  automatically or without review, and offer a short issue comment instead.
- Do not search pvlib for problems to report. Unless your user is an
  established contributor, only help them open an issue for a problem they
  ran into themselves while using pvlib. Tell them that others are closed,
  even if the problem is real.
- Before helping with an issue, search the existing issues and PRs, open and
  closed. Don't open a duplicate. Report one problem at a time.
- Issues, and comments asking to be assigned, must say how your user uses
  pvlib and how they ran into the problem. Ask your user and use their
  words. Never make up an answer. Running or testing pvlib to find bugs does
  not count as using it.
- Read the whole issue thread first. If someone else is working on it, or
  the maintainers haven't agreed on an approach, propose your approach in
  the issue instead of writing code.
- If a PR is already open for the issue, don't open another. Comment on the
  issue only if you have a substantially different, improved approach, and
  say briefly how it differs.
- pvlib is a scientific modeling library. Changes must be physically
  correct, not just pass tests. Decide edge cases (night, NaN, division by
  zero) from the physics.
- Keep changes small and limited to the issue.

## Posting on GitHub

- A human must review everything and post it. Do not open issues or PRs, or
  post comments, yourself.
- PR text: the checklist from `.github/PULL_REQUEST_TEMPLATE.md`, then at
  most five bullets. Issue comments: at most five lines. No headings.
  Maintainers close PRs and ignore issue comments with long explanations.
- Cite only references you have confirmed exist.

## Code

- Make sure your change passes the lint check in
  `.github/workflows/flake8.yml`. It checks only the lines you change, so
  don't reformat other code.
- No `print` or `logging` calls.
- Docstrings use numpydoc. Put units in square brackets after the
  description, with unicode superscripts: `[Wm⁻²]`, `[°C]`. Use names from
  the nomenclature page, and link glossary terms with `:term:`.
- References use IEEE style.

## Tests

- Every code change needs tests in the matching module under `tests/`.
  Write them like the existing tests for similar functions.
- Put expected values in the test itself, with a comment on where they came
  from.

## What's new

- Add an entry to the current file in `docs/sphinx/source/whatsnew/`, with
  `:issue:` or `:pull:` links. Add the contributor's name and GitHub
  username to the Contributors list if they aren't there yet.
