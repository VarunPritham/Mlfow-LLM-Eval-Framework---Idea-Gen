# Add Scorer

Add a new scorer or LLM judge to the evaluation framework.

## Usage
`/add-scorer <criterion description>`

**Example**: `/add-scorer check if the response uses overly formal language for a casual question`
**Example**: `/add-scorer metric that penalizes responses longer than 3 sentences`

---

## Steps

1. Use the `scorer-author` agent with this criterion: $ARGUMENTS

2. The agent will produce:
   - The scorer/judge function (complete code)
   - The import line for `runners/benchmark.py`
   - The `build_scorers()` addition

3. Present the three code blocks clearly and ask:
   > "Which file should the scorer go in? (`custom_scorers.py` for general, `translation_scorers.py` for translation, or a new file?)"

4. Once confirmed, apply each edit:
   - Add the scorer to the appropriate `scorers/` file
   - Add the import to `runners/benchmark.py`
   - Add it to `build_scorers()` in `runners/benchmark.py`

5. Verify no import errors:
   ```bash
   ~/miniconda3/envs/mlflow-eval/bin/python -c "from scorers.custom_scorers import *; print('OK')"
   ```
   (adjust module name for translation_scorers or other files)

6. Remind the user: if this is an LLM judge (make_judge), update the `results-analyst` agent's scorer reference table in `.claude/agents/results-analyst.md` so future analysis includes the new scorer's meaning.

## Notes
- `@scorer` decorators go in `scorers/` files and are metric-based (no LLM call)
- `make_judge()` creates LLM judges that appear in the **Judges tab** of the MLflow UI
- Generic scorers → `custom_scorers.py`; domain-specific → `translation_scorers.py` or new file
