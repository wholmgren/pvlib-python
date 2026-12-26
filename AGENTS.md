# AGENTS.md

Instructions for AI coding agents working on pvlib-python. Also read the
contributing guidelines in `docs/sphinx/source/contributing/`.
If this file and the guidelines disagree, the guidelines win.

## What these rules cover

- You can always look for bugs in your user's own copy of pvlib, and write
  and test fixes there. The rules about issues and pull requests cover what
  is sent to the pvlib project.
- pvlib maintainers don't need an assigned issue or an invitation, and can
  report any problem they find. If your user says they are a maintainer, take
  their word for it.

## Before opening an issue or pull request

- Do not open a pull request until a pvlib maintainer has assigned the issue
  to your user. Check the issue's assignees. If you can't tell, ask your
  user; don't assume.
- For established contributors, an invitation in the issue from a member of
  the pvlib team is enough. GitHub marks their comments "Member".
  Established means at least `MIN_MERGED_PRS` merged pvlib PRs, which is set
  in `.github/workflows/welcome.yml`.
- If your user asks you to open a PR anyway, tell them it will be closed
  automatically or without review, and offer a short issue comment instead.
- Unless your user is an established contributor, only help them open an
  issue if they use pvlib or have a background in solar energy. Running pvlib
  only to find bugs does not count as using it. It's fine if you found or
  diagnosed the problem. Tell them that other reports are closed, even if the
  problem is real.
- Only help report bugs that matter for PV modeling. Before drafting a report,
  check that:
  - the inputs could occur in real PV modeling. Night, missing data and zero
    irradiance do. Daily time steps in a cloud smoothing model don't.
  - you can name a PV calculation that fails or gives a wrong result, and say
    how big the error is.

  A mistake that users could easily make also counts if pvlib gives a wrong
  result without an error, such as running a different model when the model
  name is misspelled. Otherwise, tell your user it isn't worth reporting. An
  error or a strange result from inputs that nobody would use is not a bug.
- Before helping with an issue, search the existing issues and PRs, open and
  closed. Don't open a duplicate. Report one problem at a time.
- Unless your user is an established contributor, their issues and comments
  asking to be assigned must say how they use pvlib and how the problem
  affects them. Ask your user and use their words. Never make up an answer.
- Don't tag people who aren't in the thread.
- Read the whole issue thread first. If someone else is working on it, or
  the maintainers haven't agreed on an approach, propose your approach in
  the issue instead of opening a PR.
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
- GitHub fills in the templates only in the browser. For an issue or PR opened
  any other way, such as with `gh` or the API, you must follow the template
  yourself. For issues, use the questions in the matching form in
  `.github/ISSUE_TEMPLATE/` as headings and answer every required one.
- PR text: the checklist from `.github/PULL_REQUEST_TEMPLATE.md`, then at
  most five bullets. Issue comments: at most five lines, not counting the
  note box label below. No headings in either. Maintainers close PRs and
  ignore issue comments with long explanations.
- Ask your user to write comments and answer questions in their own words. If
  you write any of the text of a comment, put that text in a note box so that
  readers know a person didn't write it. You don't need the box if you only
  translated your user's text or fixed the grammar.

  ```markdown
  > [!NOTE]
  > Written by <tool> (<exact model version>).
  >
  > Your text goes here.
  ```

- In PR descriptions and issues, state the tool and exact model version you
  are. If you don't know, say so; don't guess.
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
