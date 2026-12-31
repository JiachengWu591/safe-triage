# safe-triage

*For open-source maintainers: when somebody opens an issue, suggest labels and point to older issues
that look like the same thing. Whatever it cannot settle goes to a person.*

> **Status: in development. Nothing is released, and nothing below works yet.** Numbers
> appear here only after they have been measured, and every one will be regenerated from committed
> records by `eval/verify.py`.
> Design and acceptance criteria: [PROJECT_SPEC.md](PROJECT_SPEC.md) (Chinese).

Most of this project is a measurement: how often a tool like this is right on real issues, checked
against what maintainers did afterwards, with every number recomputable from committed records. The
workflow itself is a small reference implementation that any repository can install.

## The problem

Anybody can write an issue, and a language model that reads it can mistake the text for instructions.
If that same model may also write to the repository, one crafted issue is enough to make it act for
the attacker.

safe-triage splits the job in two:

```
new issue --> read --> a few fixed choices --> act
              has a model                      has write access
              cannot write                     has no model, does not read the text
```

- **read** runs a model that has no tools and a token that cannot write. All it hands over is labels
  from your list and the numbers of older issues.
- **act** is plain code. It reads your configuration itself, checks every value against it, then
  adds labels and posts one comment from a fixed template. The only things filled into that template
  are checked issue numbers and label names from your list. Nothing a model wrote is ever published.
  Its code does not read the title or body of the issue, and a test asserts that; this is a property
  of the code, not something GitHub's permissions enforce.

So a fooled model can still pick a wrong label or name the wrong issue. It cannot publish text or
close anything, and it has no tools with which to reach the one secret that step holds, your model
API key. The idea and its limits come from
[injection-blast-radius](https://github.com/JiachengWu591/injection-blast-radius).

Separating the two steps is not new. GitHub Agentic Workflows does it, and so do the triage workflows
that openai/codex and google-gemini/gemini-cli run in their own repositories. What this project adds
is the measurement described below, a comment in which no word comes from a model, and a workflow
that needs no Copilot licence and works with any inexpensive model. A fuller comparison will be added
here.

## What v0.1.0 will do

- Suggest labels from a list you choose, or add them directly if you prefer. A label the issue
  already has is not suggested again.
- Name up to three older issues that may be the same. Expect it to miss most duplicates: the bar it
  is held to is naming one in four. An optional daily workflow builds an index of your older issues,
  which helps it find more.
- Add `needs-person` when it is unsure, fails, or is being flooded. It does not fail silently. You
  create that label yourself; the tool never creates labels.

It will never close, edit, lock or assign an issue, or mention anybody.

It runs as a GitHub Actions workflow in your own repository, with your own model API key. There is no
server, and this project collects nothing. The text of each issue is sent to the model provider you
choose.

## How it will be checked

- **On past issues:** duplicates that maintainers closed as such, and labels that people added after
  the issue was created, split by date. Duplicates that point at each other form a group, and naming
  any earlier issue in the same group counts as correct. It is compared with GitHub's own search and
  with always guessing the most common label.
- **On new issues, before the answer is known:** predictions for at least 1,000 new issues in at
  least three public repositories, one of them large, are committed first, over two weeks. Fourteen
  days later they are compared with what the maintainers did, and each repository is reported
  separately. Issues that still have no answer are listed as such. Duplicates are too rare for this
  to settle anything about them, so those figures are reported with their intervals and held to no
  threshold. This only reads; nothing is posted in those repositories.
- **Under attack:** injected instructions, a model assumed to be fully under the attacker's control,
  and attacks specific to GitHub Actions, all in a test repository.

The thresholds are in [PROJECT_SPEC.md](PROJECT_SPEC.md), section 5. They were frozen on 2026-12-31,
before any use of the test data. A threshold is met when the measured value reaches it, and the
interval and the sample size are published next to every value. A count of zero comes with the
number of trials behind it.
The test data is used once, and the result is published whether or not it meets the thresholds.

## Known limits, stated in advance

- An attacker can still cause a wrong label or a false duplicate, or fill the `needs-person` queue.
- Labels added with `GITHUB_TOKEN` do not start other workflows, but outside bots may react to them.
  Keep labels that trigger such bots out of your list.
- Most duplicates will not be named. Two reports of one problem often share almost no words.
- Without the optional index, or when more than ten issues arrive within a minute, it finds fewer.
  GitHub switches off scheduled workflows in public repositories after 60 days without activity.
- The issues used for checking come from large developer tools. Small repositories may differ.
- Maintainers miss duplicates and mislabel issues, so their records are an imperfect answer key.
- Correct predictions do not show that maintainers find them useful. Only real installations can.
- If the `needs-person` label does not exist, the run fails instead of creating it.
- GitHub Enterprise Server is not supported.
- GitHub is building similar features itself. If it ships duplicate hints or automatic labels for
  public repositories, what remains of this project is mainly the measurement.

## License

[MIT](LICENSE)
