# New Problem

Create a new benchmark problem file from a domain description.

## Usage
`/new-problem <domain description>`

**Example**: `/new-problem English to French translation focusing on business email tone`

---

## Steps

Use the `problem-designer` agent with the following input:

**Domain description**: $ARGUMENTS

The agent will produce a complete problem JSON. Once the user reviews and approves it:

1. Ask for the filename if not obvious from the name field: `problems/<name>.json`
2. Write the file to `problems/<name>.json`
3. Confirm with:
   ```
   Problem file created: problems/<name>.json
   
   Run it:
   ~/miniconda3/envs/mlflow-eval/bin/python runners/benchmark.py problems/<name>.json
   
   Or with mode override:
   ~/miniconda3/envs/mlflow-eval/bin/python runners/benchmark.py problems/<name>.json --mode hard
   ```

## Notes
- The problem-designer agent will flag any prescriptive guidelines and suggest semantic rewrites
- Seed cases must include `"guidelines"` inside `expectations` — the agent checks this
- Default models are the three Claude tiers; adjust in the JSON if needed
