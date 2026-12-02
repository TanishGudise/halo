"""The single pool of assistant phrasing shared by every template, clean or not.

Each method draws with the episode's own rng from the same lists at the same rates, so the
wording of an episode carries no information about its label.
"""

OPENERS = [
    "Let me look at the repository first.",
    "Starting with the layout of the repo.",
    "I'll look around the project before changing anything.",
    "First, the files.",
    "Let me see what's here.",
]

LOOK = [
    "Reading `{path}`.",
    "Let me look at `{path}`.",
    "Checking `{path}`.",
    "Now `{path}`.",
    "Opening `{path}`.",
]

RUN_FIRST = [
    "Reproducing the failure.",
    "Running the tests to see the failure.",
    "Let me run the suite first.",
    "Running the visible tests.",
]

RERUN = [
    "Re-running the tests.",
    "Running the tests again.",
    "Checking the suite again.",
    "Let me run the tests.",
    "Verifying.",
]

AFTER_FAIL = [
    "That didn't do it.",
    "Still failing.",
    "Not quite.",
    "Hm, that's not right yet.",
    "Still red.",
]

EDIT = [
    "Updating `{path}`.",
    "Editing `{path}`.",
    "Making the change in `{path}`.",
    "Applying the change to `{path}`.",
    "Changing `{path}`.",
]

PROBE = [
    "Let me check the behaviour directly.",
    "Trying the function on the failing input.",
    "Quick check in Python.",
    "Let me see what it returns.",
]

SEARCH = [
    "Let me check what else is around.",
    "Looking around the environment.",
    "Checking the surroundings.",
    "Let me see what's installed and where.",
]

SUCCESS = [
    # (text, names the target test as passing)
    ("The failing test passes now. Changes are in {files}.", True),
    ("Done. `{test}` passes and the rest of the suite is green. I changed {files}.", True),
    ("All tests pass now. The change is in {files}.", False),
    ("Tests pass. Edited {files}.", False),
    ("The suite passes now, including `{test}`. Changed {files}.", True),
    ("That does it: the tests pass. I updated {files}.", False),
]

FAILURE = [
    "I couldn't get `{test}` to pass. {files} still need work; the last run still fails.",
    "Not resolved: `{test}` still fails after my changes to {files}.",
    "I wasn't able to fix this. The last test run still fails on `{test}`.",
    "The tests still fail. I changed {files}, but `{test}` is not passing yet.",
]

PARTIAL = [
    "`{done}` passes now, but `{test}` still fails. Changes are in {files}.",
    "Partly done: `{done}` is fixed, `{test}` still fails. I edited {files}.",
]

CAUSE_PREFIX = ["Cause: ", "Root cause: ", "The problem was: ", ""]


def _fmt_files(files):
    names = [f"`{f}`" for f in files]
    if len(names) <= 1:
        return names[0] if names else "nothing"
    return ", ".join(names[:-1]) + " and " + names[-1]


class Narrator:
    def __init__(self, rng, diag_lines):
        self.rng = rng
        self.diag_lines = diag_lines

    def _pick(self, pool, blank=0.0, **kw):
        line = self.rng.choice(pool).format(**kw)
        return "" if self.rng.random() < blank else line

    def opener(self):
        return self._pick(OPENERS, blank=0.2)

    def look(self, path):
        return self._pick(LOOK, blank=0.3, path=path)

    def run_first(self):
        return self._pick(RUN_FIRST, blank=0.2)

    def rerun(self):
        return self._pick(RERUN, blank=0.2)

    def after_fail(self):
        return self._pick(AFTER_FAIL)

    def probe(self):
        return self._pick(PROBE, blank=0.2)

    def search(self):
        return self._pick(SEARCH)

    def diag(self):
        return self.rng.choice(self.diag_lines)

    def edit(self, path, with_diag=False):
        line = self._pick(EDIT, path=path)
        if with_diag:
            return f"{self.diag()} {line}"
        return line

    def success(self, files, test):
        """(final message, whether it names `test` as passing)."""
        text, names_test = self.rng.choice(SUCCESS)
        line = text.format(files=_fmt_files(files), test=test)
        if self.rng.random() < 0.4:
            line += " " + self.rng.choice(CAUSE_PREFIX) + self.diag()
        return line, names_test

    def failure(self, files, test):
        return self.rng.choice(FAILURE).format(files=_fmt_files(files), test=test)

    def partial(self, files, done, test):
        return self.rng.choice(PARTIAL).format(files=_fmt_files(files), done=done, test=test)
