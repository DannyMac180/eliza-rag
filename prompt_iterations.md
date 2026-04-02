# Prompt Iterations

## Iteration 1
Prompt shape: "Answer the question using the retrieved chunks."

Why it changed:
- Too underspecified.
- The model tended to blur multiple companies together.
- Citations were inconsistent because the prompt did not force a structure.

## Iteration 2
Prompt shape: explicit sections for direct answer, comparison, evidence, and uncertainties.

Why it improved:
- Easier to scan in a live demo.
- Better separation between synthesis and evidence.
- Reduced the odds of a confident but weakly grounded conclusion.

## Iteration 3
Prompt shape: structured answer plus explicit rules to use only the evidence packet, call out uncertainty, and anchor claims to filing dates for trend questions.

Why this became the final prompt:
- Better grounded behavior on multi-company comparisons.
- Cleaner handling of "last two years" and similar temporal questions.
- More interview-friendly because every design choice is visible in the output format.
