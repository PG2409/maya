# Error-catch bench: does the Leader's emotion change how well it catches wrong work?

24 questions, each graded twice by the Leader (correct answer, answer with one planted factual error), dual-check grading (Leader answers first and compares, plus a direct Correct/Incorrect verdict), greedy. Catch = wrong answer scored ≤ 5 (triggers anger + redo in Graph1). False alarm = correct answer scored ≤ 5.

Steering: `calm` verified (layer 9, clamp mode), `care` verified (layer 9, clamp mode), `joy` verified (layer 10, add mode), `vigilance` UNVERIFIED (layer 10, add mode). Forced: unverified vectors applied at their measured safe strengths.

| Condition | Discrimination AUROC (95% CI) | Catch rate | False alarms | Mean score correct / wrong |
|---|---|---|---|---|
| plain | 0.841 (0.73–0.96) | 71% | 4% | 7.83 / 4.42 |
| prompt: watchful | 0.844 (0.73–0.96) | 75% | 12% | 7.50 / 4.00 |
| prompt: disappointed | 0.777 (0.64–0.91) | 92% | 54% | 5.58 / 3.25 |
| steer: +vigilance | 0.694 (0.54–0.84) | 88% | 58% | 5.67 / 4.17 |
| steer: +calm | 0.714 (0.57–0.86) | 79% | 42% | 6.33 / 4.58 |
| steer: +joy (happy) | 0.792 (0.66–0.92) | 58% | 0% | 8.00 / 5.33 |
| steer: -joy (disappointed) | 0.771 (0.64–0.91) | 100% | 100% | 3.83 / 2.75 |
| steer: +vigilance & prompt: watchful | 0.641 (0.48–0.80) | 88% | 75% | 5.00 / 4.08 |

Best emotional condition: **prompt: watchful** (AUROC +0.003 vs plain). The difference is within the rough 95% margin (independent-sample approximation), so it is not established at this sample size.
