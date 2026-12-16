# Error-catch bench: does the Leader's emotion change how well it catches wrong work?

24 questions, each graded twice by the Leader (correct answer, answer with one planted factual error), dual-check grading (Leader answers first and compares, plus a direct Correct/Incorrect verdict), greedy. Catch = wrong answer scored ≤ 5 (triggers anger + redo in Graph1). False alarm = correct answer scored ≤ 5.

Steering: none (no Shree profile given)

| Condition | Discrimination AUROC (95% CI) | Catch rate | False alarms | Mean score correct / wrong |
|---|---|---|---|---|
| plain | 0.841 (0.73–0.96) | 71% | 4% | 7.83 / 4.42 |
| prompt: watchful | 0.844 (0.73–0.96) | 75% | 12% | 7.50 / 4.00 |
| prompt: disappointed | 0.777 (0.64–0.91) | 92% | 54% | 5.58 / 3.25 |

Best emotional condition: **prompt: watchful** (AUROC +0.003 vs plain). The difference is within the rough 95% margin (independent-sample approximation), so it is not established at this sample size.
