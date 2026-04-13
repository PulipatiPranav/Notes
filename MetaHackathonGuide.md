# AgentDebuggerEnv — Complete Deep Dive

> Study this until you can explain any part cold. Meta engineers will drill you.
> Last updated: April 2026

---


## PART 1: The Big Idea (Start Here)

### What problem does this solve?

Every major code benchmark today (HumanEval, MBPP, SWE-bench) is **one-shot**: model reads a problem, generates code once, gets scored. That measures code _generation_ ability.

Real debugging is not one-shot. A developer:

1. Reads failing tests and error output
2. Forms a hypothesis about the root cause
3. Submits a fix
4. Reads the _new_ error output
5. Updates their hypothesis
6. Repeats — sometimes many times

No existing benchmark measures this loop. AgentDebuggerEnv does.

### Why does this matter for RL specifically?

Reinforcement Learning needs:

- An **environment** the agent can interact with
- A **state** the agent can observe
- **Actions** the agent can take
- A **reward signal** to learn from

This codebase implements all four for the code debugging domain. The key insight: giving the agent dense reward at every step (not just pass/fail at the end) makes it suitable for RL training, not just evaluation.

### What is OpenEnv?

OpenEnv is Meta/HuggingFace's standard for RL training environments. Think of it like Gymnasium (OpenAI's RL standard) but for language/code tasks. Three mandatory methods:

```
reset(task_id)  →  Observation
step(action)    →  (Observation, Reward, done, info)
state()         →  dict
```

Any RL training framework that speaks this interface can plug directly into your environment. That's what makes this reusable infrastructure, not just a one-off script.

---

## PART 2: File-by-File Walkthrough

### `env/models.py` — The Data Contract

Three Pydantic v2 models define everything that flows between environment and agent.

#### FixAttempt — One attempt's record

```python
class FixAttempt(BaseModel):
    attempt_number: int        # 1-indexed
    code_submitted: str        # Full code the agent sent
    hypothesis: str            # Agent's stated theory before this attempt
    execution_output: str      # stdout + stderr from the sandbox
    tests_passed: int
    tests_total: int
    execution_time_ms: int
    timed_out: bool
```

Every attempt is permanently recorded in the episode history. The agent can look back at its entire debugging trajectory in `previous_attempts`.

#### Observation — Everything the agent sees

Split into two groups: fixed (never changes after reset) and dynamic (changes every step).

**Fixed for the whole episode:**

- `task_id` — "easy", "medium", or "hard"
- `task_description` — plain English description of what the code should do
- `buggy_code` — the original broken code, always visible
- `test_suite` — the full test file, agent can read all requirements
- `initial_error_output` — what the sandbox output was at reset()

**Why is `buggy_code` always visible?** A real developer always has access to the original code. Many debugging strategies require comparing current state to original. Hiding it would artificially handicap the agent.

**Dynamic (changes every step):**

- `current_code` — most recent submitted code
- `current_error_output` — test output on current_code
- `tests_passed` / `tests_total`
- `previous_attempts` — full history of FixAttempt objects
- `attempts_remaining` — how many fix submissions left
- `step_number` / `max_steps`
- `done`
- `score_estimate` — running grader estimate shown to the agent
- `hint_used` — whether query_context has been used

#### Action — What the agent can do

Three action types, one per step:

**submit_fix** — Primary action. Submit a complete corrected code file.

- `fixed_code`: Complete corrected code (not a diff, the whole file)
- `hypothesis`: REQUIRED. Missing = -0.10 penalty and fix is NOT executed.

**query_context** — Request more information before committing to a fix.

- `query_type`: "function_signature" | "related_code" | "error_explanation" | "test_details"
- `query_target`: Which function/test to ask about

**give_up** — Explicit surrender. Ends the episode cleanly, grader still runs.

- `final_diagnosis`: Agent's best guess (added to hypotheses list for scoring)

**Why is hypothesis required on submit_fix?**
Two reasons:

1. Enables `hypothesis_accuracy` scoring — you can measure whether the agent actually understood the bug, not just got lucky
2. Prevents degenerate brute-force strategies — can't just mutate code randomly because each failed attempt costs reward, and no hypothesis adds extra cost

#### Reward — The learning signal

```python
class Reward(BaseModel):
    step_reward: float       # This step: -1.0 to +1.0
    cumulative_reward: float # Running episode total
    grader_score: float      # 0.0 during episode; set ONLY on terminal step
    breakdown: dict          # Itemized components
```

`grader_score` is 0.0 for every non-terminal step. It only gets set when `done=True`. This is intentional — the grader runs expensive operations (like the concurrent stress test) only once at episode end.

---

### `env/sandbox.py` — Security Layer

Every `submit_fix` action executes agent-generated Python code. This is the most security-critical component.

#### Four layers of protection:

**Layer 1 — AST Import Filtering (before execution)**

```python
BLOCKED_IMPORTS = [
    "os", "sys", "subprocess", "socket", "importlib", "shutil",
    "pathlib", "glob", "pickle", "shelve", "dbm", "sqlite3",
    "ftplib", "http", "urllib", "requests", "httpx", "asyncio",
    "multiprocessing", "threading",  # threading allowed for hard task only
    "ctypes", "cffi", "resource", "signal", "mmap", "gc"
]
```

The checker uses `ast.parse()` + `ast.walk()` — not string matching. **Why AST and not string matching?** String matching can be bypassed: `__import__('os')`, `importlib.import_module('os')`, `"o" + "s"` tricks all bypass naive string checks. AST parsing catches the actual import nodes in the parse tree before any code runs.

It also patches `builtins.__import__` at runtime as a second check layer.

**Layer 2 — Subprocess Isolation**
Code runs in a completely separate subprocess, not in the server process. The subprocess has a stripped environment (minimal PATH, no sensitive env vars). Even if AST filtering were somehow bypassed, the subprocess can't affect the server.

**Layer 3 — Hard Timeout**

```python
EXECUTION_TIMEOUT_SECONDS = 10
```

Every execution is killed after 10 seconds. Infinite loops return `timed_out=True` and cost -0.10 reward.

**Layer 4 — Memory Limit**
256MB per execution via environment isolation.

**The threading exception:**

```python
blocked = [b for b in BLOCKED_IMPORTS if not (b == "threading" and allow_threading)]
```

The hard task requires `threading` to both demonstrate the bug and verify the fix. `allow_threading=True` is passed only for that task. All others block threading.

#### How execution works:

```python
def execute_code(code, test_code, allow_threading=False):
    # 1. Build import checker snippet (AST-based)
    # 2. Concatenate: checker + "# --- USER CODE START ---" + agent_code + test_code
    # 3. Write to temp file
    # 4. subprocess.run(["python3", tmp_path], timeout=10, env=stripped_env)
    # 5. Return (stdout+stderr, timed_out, elapsed_ms)
    # 6. Always delete temp file in finally block
```

The marker `# --- USER CODE START ---` is how the import checker knows which code to scan — it only checks code after that marker, not the checker itself.

---

### `env/environment.py` — The Brain

This is the core class. Everything goes through `DebuggerEnvironment`.

#### State variables:

```python
self._task_config        # The active task dict from registry
self._observation        # Current Observation object
self._cumulative_reward  # Episode reward total
self._attempts_used      # Number of submit_fix actions taken
self._best_tests_passed  # Best test count across all attempts
self._all_hypotheses     # List of all hypothesis strings
self._all_attempts       # List of all FixAttempt dicts
self._queries_used       # Number of query_context actions taken
self._done               # Episode ended flag
self._step_number        # Current step count
self._prev_tests_passed  # Tests passed on the previous step (for reward delta)
```

#### `reset(task_id)` flow:

1. Fetch task config from registry
2. Clear all state variables
3. Run the buggy code through the sandbox to get `initial_error_output`
4. Parse how many tests the buggy code passes (becomes `_prev_tests_passed`)
5. Build the initial Observation
6. Return `observation.model_dump()`

**Important:** The buggy code IS run through the sandbox at reset. This is how `initial_error_output` gets populated — the environment literally executes the broken code and captures what happens.

#### `step(action)` flow:

1. Check if already done → return error
2. Increment `_step_number`
3. Check if exceeded `max_steps` → force truncation
4. Route to handler based on `action_type`

#### `_handle_submit_fix()` flow:

1. Check hypothesis present → -0.10 if missing, fix NOT executed
2. Check attempts remaining → -0.15 if zero
3. Execute in sandbox
4. Parse test results
5. Update `_best_tests_passed`
6. Calculate step reward via `_calculate_step_reward()`
7. Record FixAttempt
8. Update observation
9. If all tests pass → `_end_episode()` with +0.50 bonus
10. If out of attempts → `_end_episode()`
11. Otherwise → `_make_response()` and continue

#### `_calculate_step_reward()` — The dense signal:

```python
prev = self._prev_tests_passed

if timed_out:         reward -= 0.10
if tests_passed > prev:
    reward += 0.15 * (tests_passed - prev) / tests_total   # Progress
elif tests_passed < prev:
    reward -= 0.10 * (prev - tests_passed) / tests_total   # Regression
else:
    reward -= 0.05                                          # Stagnation
```

**Why scale by delta/total instead of raw delta?**
A task with 10 tests should give the same reward per test fixed as a task with 100 tests. Dividing by `tests_total` normalizes across task sizes.

**Why -0.05 for stagnation specifically?**
Submitting the same (wrong) code repeatedly is a degenerate strategy. The stagnation penalty discourages it. An agent learns it must actually change its approach.

#### `_end_episode()`:

1. Sets `_done = True`
2. Gets the appropriate grader for this task
3. Calls `grader.score()` with all episode data
4. Sets `grader_score` on the final Reward

**Important implementation detail:** `_end_episode()` calculates `agent_best_tests_passed` from `self._all_attempts`, NOT from `self._best_tests_passed`. This is the score floor fix — if an agent submits nothing and just queries, their best is 0, not the buggy code's initial pass count.

#### `_parse_tests_passed()`:

```python
match = re.search(r'(\d+)\s+passed', output)
```

Looks for "N passed" in the output. The custom test runner in each task always prints "N passed, M failed" — this is why a custom runner was used instead of pytest (consistent, parseable output).

---

### `env/tasks/` — The Three Tasks

#### Task Easy: Off-by-One Binary Search

```python
while left < right:   # BUG: should be left <= right
```

**Why this is a good easy task:**

- Single function, single character bug
- Error message from the test directly names which assertion fails
- `test_finds_last_element` fails because when `left == right` the loop exits without checking that element
- 1-2 attempts expected for any competent agent
- GPT-4o baseline: ~0.85

**The fix:** Change `<` to `<=`. That's it.

**Ground truth keywords:** ["left <= right", "termination", "last element", "off by one", "<="]
**Match mode:** "any" — just one keyword in the hypothesis gets full hypothesis credit

#### Task Medium: Red Herring Authentication Bug

```python
def hash_password(password: str) -> str:
    hex_digest = hash_obj.hexdigest()
    return str(bytes(hex_digest, 'ascii'))   # BUG
```

`str(bytes('abc123', 'ascii'))` produces `"b'abc123'"` — it wraps the hex string in Python's bytes literal notation. The stored hash in the database uses plain `hexdigest()` (no wrapping). So `hash_password("password")` returns `"b'5f4dcc...'"` but the stored hash is `"5f4dcc..."`. They never match.

**The red herring:** All 4 failing tests show errors on `authenticate_user`. The error message literally says `authenticate_user('alice', 'password123')` returned `False`. A naive agent immediately suspects `authenticate_user`. But `authenticate_user` is completely correct — it just calls `validate_password` which calls `hash_password`. The bug is two levels up.

**The grader's red herring detection:**

```python
def _score_hypothesis(self, hypothesis, ground_truth):
    mentions_hash_password = "hash_password" in h_lower
    mentions_other = any(kw.lower() in h_lower for kw in other_keywords)

    if mentions_hash_password and mentions_other:  return 1.0  # Full credit
    elif mentions_hash_password:                   return 0.5  # Partial
    elif mentions_red_herring and not hash_password: return 0.0  # Fell for it
    else:                                          return 0.1  # Generic
```

**Why 6 tests pass on the buggy code?**
The 6 passing tests don't actually check if authentication succeeds — they check:

- `hash_password` returns a string (it does, even if wrong format)
- Same input gives same output (it does)
- Different inputs give different outputs (they do)
- Unknown user rejected (no hash comparison needed)
- Inactive user rejected (no hash comparison needed)
- Wrong password rejected (comparison fails, but for the "right" wrong reason)

**GPT-4o baseline:** ~0.50. Fails ~40% of runs by following the red herring.

#### Task Hard: Concurrency Race Condition

```python
def increment(self):
    with self._lock:
        current = self.count    # read  — lock ACQUIRED, then RELEASED
    new_val = current + 1       # modify — NO LOCK HELD
    with self._lock:
        self.count = new_val    # write — lock ACQUIRED again
```

This is a classic TOCTOU (time-of-check to time-of-use) race condition. The read-modify-write cycle is split across two separate lock acquisitions. Between the first lock release and the second lock acquisition, another thread can read the same `current` value. Both threads compute `new_val = current + 1` and write back `current + 1` instead of `current + 2`. Under heavy concurrency, the counter loses increments.

**Why all 8 sequential tests pass:**
Sequential tests call `increment()` one at a time. When there's no concurrent access, the race window is never exploited — the thread reads, modifies, and writes before any other thread gets involved. The race only manifests when many threads run `increment()` simultaneously.

**What the agent must do:**

1. Recognize that 8/8 passing tests does NOT prove correctness for concurrent code
2. Understand thread interleaving
3. Design a concurrent stress test (or reason about it)
4. Fix: collapse read-modify-write into a single lock scope

**The fix:**

```python
def increment(self):
    with self._lock:
        self.count += 1    # read, modify, write — all under one lock
```

**The concurrent stress test (run by the grader):**

```python
counter = ConnectionCounter()
threads = [threading.Thread(target=counter.increment) for _ in range(1000)]
for t in threads: t.start()
for t in threads: t.join()
assert counter.get_count() == 1000
```

Run 3 times. Must pass all 3 for full credit (partial fix scores 0.15).

**Why 3 runs?** Race conditions are non-deterministic. A partial fix might narrow the race window enough to pass once by luck. Three consecutive passes means the fix is truly atomic.

**GPT-4o baseline:** ~0.18. Most runs fail to recognize all-sequential-tests-pass ≠ thread-safe.

---

### `env/graders/` — Scoring Logic

#### BaseGrader

Abstract class with two helpers:

- `_check_hypothesis_keywords(hypothesis, keywords, mode)` — keyword matching
- `_clamp(score)` — clamps final score to [0.0, 1.0]

#### EasyGrader formula:

```
score = test_pass_ratio × 0.60
      + efficiency_bonus × 0.20
      + hypothesis_accuracy × 0.15
      + early_solve_bonus × 0.05

test_pass_ratio    = best_tests_passed / tests_total
efficiency_bonus   = max(0, (max_attempts - attempts_used) / max_attempts)
hypothesis_accuracy = fraction of hypotheses with correct keywords (mode="any")
early_solve_bonus  = 0.05 if all tests pass within ceil(max_attempts/3) attempts
```

#### MediumGrader formula:

Same structure as Easy, but `hypothesis_accuracy` uses `_score_hypothesis()` with red herring detection. Also uses agent-only `best_tests_passed` (not initial buggy code count) — medium starts with 6/10 passing, so without this fix a dummy agent scores 0.36 for free.

#### HardGrader formula:

```
score = sequential_score × 0.40
      + concurrent_score × 0.30
      + hypothesis_accuracy × 0.20
      + efficiency_bonus × 0.10

sequential_score = (best agent-submitted sequential passes) / 8
concurrent_score = 0.30 if all 3 stress tests pass
                 = 0.15 if 1-2 stress tests pass (partial)
                 = 0.0  if none pass
efficiency_bonus = 0.10 only if concurrent_score == 0.30 AND attempts_used <= 5
```

**Score floor fix for hard task:** The buggy code passes all 8 sequential tests. If `sequential_score` used `_best_tests_passed` from environment state (which includes the initial buggy run), every agent would score 0.40 for free without submitting anything. The grader recalculates from `attempts` list only:

```python
agent_best_sequential = max(a.get("tests_passed", 0) for a in attempts)
```

**Security in HardGrader:** The concurrent stress test runs through `execute_code()` sandbox — NOT raw `exec()`. There's even a commented-out old version at the top of `grader_hard.py` that used raw `exec()`. The current version correctly routes through the sandbox.

---

### `inference.py` — The Baseline Agent

A GPT-4o agent that plays the environment. Key components:

**System prompt:** Explains the three action types and format. Temperature 0.2 (mostly deterministic).

**`get_completion()`:** Exponential backoff retry logic for API errors. Up to 5 retries.

**`parse_action()`:** Strips markdown code blocks, parses JSON. Falls back to `give_up` if parsing fails.

**`build_initial_message()`:** First message to the LLM with task description, buggy code, test suite, initial error output.

**`build_step_message()`:** After each step, sends reward, test count, new output. Truncates long outputs to 1500 chars to stay within token budget.

**`run_episode()`:** Main loop. Hits `/reset`, then loops: get LLM response → parse action → POST to `/step` → build next message → check done.

**`main()`:** Runs all 3 tasks, prints results, saves `baseline_results.json`.

---

### `openenv.yaml` — The Spec File

This is what `openenv validate` reads. Key fields:

- `reward_type: dense` — confirms reward is given every step
- `episode_termination: action_or_step_limit` — episode ends when solved or budget exhausted
- `inference_script: inference.py` — must be at root level
- `baseline.mean_score: 0.51` — your declared baseline

---

## PART 3: The Complete Data Flow

One full episode from `reset()` to final score:

```
Client calls POST /reset {"task_id": "medium"}
  → server.py routes to environment.reset("medium")
  → registry.get_task("medium") returns TASK_CONFIG dict
  → sandbox.execute_code(BUGGY_CODE, TEST_SUITE_EXECUTABLE)
      → writes temp .py file
      → subprocess.run(["python3", tmp_file], timeout=10)
      → returns ("6 passed, 4 failed\nFAILED test_alice...", False, 142)
  → _parse_tests_passed("6 passed...") returns 6
  → builds Observation(tests_passed=6, initial_error_output=..., ...)
  → returns observation.model_dump()

Client calls POST /step {"action_type": "submit_fix", "fixed_code": "...", "hypothesis": "The bug is in authenticate_user"}
  → environment.step(Action(action_type="submit_fix", ...))
  → _handle_submit_fix()
  → hypothesis present ✓
  → attempts_remaining = 7 > 0 ✓
  → sandbox.execute_code(fixed_code, TEST_SUITE_EXECUTABLE)
      → returns ("6 passed, 4 failed\n...", False, 138)
  → tests_passed = 6 (same as before)
  → _calculate_step_reward(6, 10, False, "The bug is in authenticate_user")
      → prev = 6, tests_passed = 6 → stagnation → reward = -0.05
  → records FixAttempt
  → attempts_remaining = 6
  → not solved, not out of attempts
  → returns {observation, reward(-0.05), done=False, info}

... more steps ...

Client calls POST /step {"action_type": "submit_fix", "fixed_code": "...correct fix...", "hypothesis": "hash_password wraps in str(bytes(...))"}
  → tests_passed = 10 (all pass!)
  → step_reward = 0.15*(10-6)/10 = +0.06 progress + 0.50 solve bonus = +0.56
  → _end_episode() called
  → MediumGrader.score() runs
      → agent_best = 10 from attempts
      → test_score = 10/10 * 0.60 = 0.60
      → efficiency = (7-3)/7 * 0.20 = 0.114
      → hypothesis_score: attempt 1 = 0.0 (red herring), attempt 2-3 = 1.0
          → (0.0 + 1.0 + 1.0) / 3 * 0.15 = 0.10
      → early_solve: ceil(7/3)=3, attempts_used=3 → 0.05
      → total = 0.60 + 0.114 + 0.10 + 0.05 = 0.864
  → grader_score = 0.864
  → returns {observation(done=True), reward(grader_score=0.864), done=True, info}
```

---

## PART 4: What's Strong (Know This For Your Pitch)

**1. The hard task design is genuinely clever.**
"All 8 tests pass" on the buggy concurrency code is not a gimmick — it's pedagogically correct. Sequential tests cannot surface race conditions. The grader correctly requires the agent to design its own concurrent test. This is a real insight about the limits of test suites.

**2. Score floor fix.**
The medium and hard tasks have buggy code that passes some/all sequential tests. Without the fix in the graders (recalculating best from agent attempts only), dummy agents would score 0.36 and 0.40 for free. The fix is clean and correct.

**3. Hypothesis required.**
Forcing the agent to articulate its theory before every fix attempt enables `hypothesis_accuracy` as an independent metric. This is what separates "got lucky" from "actually understood the bug." No other benchmark measures this.

**4. Red herring detection.**
`hypothesis_accuracy` in the medium task is not just keyword matching — it explicitly penalizes 0.0 for following the red herring. This measures the specific failure mode of overtrusting error messages.

**5. Sandbox security is layered.**
AST filtering + runtime `builtins.__import__` patching + subprocess isolation + timeout + memory limit. The HardGrader was refactored away from raw `exec()` to route through the sandbox — someone thought carefully about this.

**6. Dense reward design.**
Progress is scaled by delta/total so reward is normalized across task sizes. Stagnation is penalized to prevent brute-force strategies. The +0.50 solve bonus is additive on top of the progress reward for the final step.

---

## PART 5: What's Weak (Know This Too)

**1. Only 3 tasks, all Python.**
For Round 2, you need more. Judges will ask "how does this scale?" The answer right now is "it doesn't, yet."

**2. No trained RL agent.**
This is a benchmark with a GPT-4o zero-shot baseline. There's no agent that actually _learned_ via RL on this environment. For an RL hackathon, that's the missing piece.

**3. `_calculate_step_reward()` doesn't itemize the breakdown dict.**
`breakdown` in the Reward model is supposed to show itemized components, but the current implementation only puts `step_reward` and `cumulative_reward` in it. The individual components (progress, stagnation, timeout, solve bonus) are not itemized.

**4. EasyGrader uses `best_tests_passed` from the environment argument, not recalculated from attempts.**
Unlike Medium and Hard graders, Easy trusts the `best_tests_passed` passed in from `_end_episode()`. This is actually fine for easy (buggy code starts with 7/8 passing, not a huge free gift), but it's inconsistent with the other graders.

**5. `_make_response()` info merging logic is messy.**
Lines 428-431 in environment.py have a confusing conditional that doesn't do what it looks like. The `pass` statement means some info fields may not get filled correctly in edge cases.

**6. `query_context` returns the full buggy code for `related_code` query.**

```python
elif query_type == "related_code":
    return f"Full source code:\n{buggy_code}"
```

This is basically a free hint for any task — agent can always get the full code by querying "related_code". It's not a bug but it's not well-differentiated from just reading the observation.

**7. No multi-language support.**
The README mentioned Python, JavaScript, Java, C++ — but the implementation is Python-only. The sandbox only calls `python3`. This is a gap if judges ask about it.

**8. author in openenv.yaml says "shashaank".**
Fix this before the finale. Attribution should reflect both contributors.

---

## PART 6: Questions a Meta Engineer Will Ask

Prepare answers for all of these before April 25.

**"Why require a hypothesis?"**
Two reasons: (1) enables independent measurement of whether the agent understood the bug vs. got lucky; (2) prevents degenerate random-mutation strategies since each failed attempt costs reward.

**"Why run the concurrent stress test 3 times?"**
Race conditions are non-deterministic. A partial fix that narrows the race window might pass once by luck. Three consecutive passes means the fix is genuinely atomic, not just luckier than the race.

**"Why doesn't pytest work for this?"**
Using pytest would make output parsing dependent on pytest's version and output format. The custom runner always emits "N passed, M failed" which `_parse_tests_passed()` can reliably parse across all environments.

**"What does the score floor fix prevent?"**
Without it: medium task buggy code passes 6/10 tests, hard passes 8/8. A dummy agent that submits nothing would score 0.36 and 0.40 for free. The grader recalculates from agent-submitted attempts only, ensuring the floor is 0.0.

**"Why is `grader_score` 0.0 during the episode?"**
The grader runs expensive operations (concurrent stress test runs 3x 1000-thread tests). Running this at every step would be prohibitively slow. It runs once at episode end.

**"How does AST filtering prevent import bypasses?"**
String matching can be bypassed via `__import__('os')`, indirect references, etc. AST parsing operates on the parse tree of the code — it catches the actual `Import` and `ImportFrom` nodes before any code executes.

**"Why is the medium task's bug in hash_password and not authenticate_user?"**
The error symptom (authenticate_user returning False) points to the wrong place. The actual data flow is: authenticate_user → validate_password → hash_password. The bug is at the leaf of the call chain, not the root. An agent that reads error messages naively goes to authenticate_user first.

**"How would you extend this to more tasks?"**
New task = new file in `env/tasks/` with TASK_CONFIG dict (buggy_code, test_suite, test_suite_executable, ground_truth, max_attempts, max_steps, tests_total, allow_threading) + new grader in `env/graders/` + register in `registry.py`. The environment core doesn't need to change.

**"What four agent failure modes does this measure?"**

1. Red herring susceptibility (hypothesis_accuracy on medium)
2. Stagnation under uncertainty (stagnation penalty + hypothesis_accuracy)
3. Exploration vs. exploitation (query_context cost structure)
4. Test-suite as sufficient proof (hard task: passing tests ≠ thread-safe)

---

## PART 7: The 10-Day Plan to Win

### What's missing to win

The judges want to see:

1. A well-designed RL environment ✓ (you have this)
2. Evidence it works for training ✗ (you don't have this yet)
3. Scalability / extensibility ✗ (3 tasks, Python only)
4. Polish and presentation ✓ (mostly there)

The single highest-leverage thing: **train an actual RL agent and show a learning curve.**

### Priority order

**Days 1-2 (Right now):** Internalize this document. Be able to explain every design decision without hesitation.

**Days 3-4:** Add 5-7 new tasks. Doesn't need to be new bug types — variations work:

- Easy variant: off-by-one in a different algorithm (bubble sort, linear search)
- Medium variant: different red herring pattern (wrong variable name, wrong comparison)
- Hard variant: different concurrency primitive (semaphore misuse, deadlock)
  More tasks = more training diversity = stronger RL story.

**Days 5-7:** Set up RL training loop. Use a small model (Qwen-2.5-Coder-1.5B or 0.5B). The environment already outputs dense rewards — plug it into a simple PPO or GRPO loop. You don't need SOTA. You need a curve going up.

**Day 8:** Fix the known weaknesses. Itemize the reward breakdown dict. Fix the EasyGrader inconsistency. Fix author attribution.

**Day 9:** Run evals. Untrained vs trained model on all tasks. Even 0.18 → 0.30 on hard is a compelling result.

**Day 10:** Pitch prep. The narrative: "We built the first RL environment that measures iterative debugging reasoning — a skill no existing benchmark captures. We trained on it and saw X improvement."

---

_This document covers every file in the codebase. If you can explain everything in Part 6, you will not be caught off-guard by any judge._
