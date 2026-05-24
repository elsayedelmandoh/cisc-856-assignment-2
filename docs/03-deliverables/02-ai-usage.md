# ai usage disclosure

## cisc 856 assignment 2 - monte carlo methods in rl

elsayed elmandouh - 20596379

---

## 1. tool used

| tool | purpose |
|------|---------|
| deepseek | code debugging, algorithm verification, report editing (formatting, tables, structure) |

---

## 2. how genai was used

### 2.1. code assistance

| area | purpose |
|------|---------|
| fixing config loading | corrected `.env` path resolution (was looking in wrong directory), fixed type casts (`int(-0.1)` became 0, changed to `float`), removed unworkable `dict(os.getenv(...))` patterns for action mappings |
| algorithm verification | checked first-visit mc, weighted importance sampling, and epsilon-greedy policy update logic against the assignment spec |
| code review | checked all four algorithms against the assignment spec for edge cases and convergence |

### 2.2 report editing

| section | how genai was used |
|---------|-------------------|
| methodology | edited for clarity and consistent formatting |
| results | formatted raw terminal output into markdown tables |
| structural edits | organized into sections (methodology, results, analysis, challenges) |
| pdf conversion | converted markdown to pdf with embedded figures using weasyprint library |

the report text was written by me. genai was used for editing, formatting, and layout only

### 2.3 documentation and readme

| file | purpose |
|------|---------|
| `README.md` | updated project structure, usage instructions, results table |
| `docs/03-deliverables/01-report.pdf` | converted report markdown to pdf using pymupdf library |

---

## 3. declaration

1. all code was written and understood by me. genai was used for debugging, refactoring, config fixing, and formatting
2. all ideas, analysis, and results in the report were written by me. genai was used only for editing, formatting tables, and layout

---

## 4. queen's university academic integrity

this disclosure is made in accordance with queen's university academic integrity policies and the course policy on generative ai tools