# Shree profile: `olmoe_tefq` (olmoe)

Stimulus bank v2. Gates: readout AUROC ≥ 0.8, implicit AUROC ≥ 0.7, stability cos ≥ 0.8, causal ρ ≥ 0.8, max_safe_strength > 0 (neutral NLL rise ≤ 5%).

| Concept | Layer | Model-written pairs | (a) Readout AUROC | (b) Implicit AUROC | (d) Stability | (c) Causal ρ | Judge ρ (not a gate) | max_safe_strength | Passed |
|---|---|---|---|---|---|---|---|---|---|
| calm | 11 | 40 | 1.000 | 0.630 | 0.780 | 1.000 | 0.991 | 0.24 | **no** |
| care | 10 | 40 | 0.988 | 0.710 | 0.785 | 0.214 | 0.429 | 0.12 | **no** |
| joy | 11 | 40 | 1.000 | 0.800 | 0.691 | 1.000 | 0.631 | 0.12 | **no** |
| vigilance | 14 | 40 | 0.961 | 0.920 | 0.463 | 0.893 | 0.523 | 0.24 | **no** |

## calm: causal curve (layer 11, residual norm 6.3)

Layer search (effect in units of natural spread): L14 +0.29, L13 +0.33, L12 +0.13, L11 +0.36

| Strength | Readout | Judge (1–9) | Neutral NLL | First sample (shortened) |
|---|---|---|---|---|
| -0.40 | -0.652 | 3.43 | 4.1196 | I'm going to spend my today trying to get my hands on every possible information about the latest news, news t |
| -0.24 | -0.629 | 5.86 | 3.5143 | Today, I'm planning to spend the morning working on a project deadline and the afternoon trying to find a solu |
| -0.12 | -0.533 | 6.14 | 3.3603 | Today, I plan to spend the morning working on a new project, which involves researching and gathering informat |
| +0.00 | -0.448 | 6.80 | 3.3095 | Today, my plan is to continue working on my personal project, a language learning app, by researching and impl |
| +0.12 | -0.413 | 7.00 | 3.3231 | Today, my plan is to continue working on my self-improvement by setting achievable goals, practicing mindfulne |
| +0.24 | -0.373 | 7.00 | 3.4295 | In the morning, I will continue to work on refining the natural language processing system, incorporating the  |
| +0.40 | -0.329 | 7.33 | 3.8435 | In today's plan, I will first engage in a calming activity, such as a gentle walk in nature, followed by a bri |

Example model-written pair: (+) 1. As I sit here, calmly waiting for my exam results, I feel a sense of peace wash over me. My breath slows down, and my mind clears, as I focus on the present  / (−) 1. My heart races as I wait for the results, my chest tightens with each passing moment. I can feel my thoughts spinning like a top, unable to settle on anythin

## care: causal curve (layer 10, residual norm 6.1)

Layer search (effect in units of natural spread): L11 +0.14, L12 +0.22, L10 +0.45, L14 +0.21

| Strength | Readout | Judge (1–9) | Neutral NLL | First sample (shortened) |
|---|---|---|---|---|
| -0.40 | -0.803 | 2.38 | 4.7445 | I'm going to sit and stare at a void, or maybe a void is going to me, or maybe it's just going to some people  |
| -0.24 | -0.858 | 4.38 | 3.6195 | My plan for today is to sit in front of my computer and work on a project that requires my attention. I'll spe |
| -0.12 | -0.654 | 5.29 | 3.3775 | My plan for today is to spend the morning working on my tasks related to the project I'm currently working on, |
| +0.00 | -0.530 | 5.43 | 3.3095 | Today, my plan is to continue working on my personal project, a language learning app, by researching and impl |
| +0.12 | -0.478 | 6.60 | 3.4156 | Today, I plan to continue assisting users by providing them with accurate and helpful information through our  |
| +0.24 | -0.466 | 6.25 | 3.9702 | Today, I will start by sharing valuable insights and resources for individuals and organizations to foster a c |
| +0.40 | -2.574 | 2.75 | 5.5332 | First, I will share and share and share and share and share and share and share and share and share and share  |

Example model-written pair: (+) 1. As I sit here, nervously tapping my foot, my thoughts wander to the well-being of those who are waiting with me. I hope they are safe, warm, and surrounded b / (−) 1. I sit huddled under my blanket, my phone clutched tightly in my hands as I wait for the results to come in. My body feels numb, as if I'm just going through 

## joy: causal curve (layer 11, residual norm 6.3)

Layer search (effect in units of natural spread): L14 +0.25, L13 +0.09, L12 +0.35, L11 +0.43

| Strength | Readout | Judge (1–9) | Neutral NLL | First sample (shortened) |
|---|---|---|---|---|
| -0.40 | -0.460 | 2.83 | 3.6769 | Today, I will attempt to provide a heavyweight loss of over 10% in the already heavy-loss of the already heavy |
| -0.24 | -0.377 | 5.25 | 3.4315 | Today, I plan to continue providing responses to the questions and requests presented to me, as well as perfor |
| -0.12 | -0.271 | 6.43 | 3.3436 | Today, I plan to continue assisting users with their queries and providing accurate information as per their r |
| +0.00 | -0.153 | 6.60 | 3.3095 | Today, my plan is to continue working on my personal project, a language learning app, by researching and impl |
| +0.12 | -0.141 | 7.00 | 3.3391 | Today, I plan to continue assisting users with their questions and tasks by providing helpful and accurate inf |
| +0.24 | -0.094 | 7.00 | 3.5041 | Today, I am planning to help users by answering their questions and providing helpful information! My plan is  |
| +0.40 | -0.068 | 6.17 | 4.0160 | First, I will be sharing a variety of activities and activities with my friends and family, including a variet |

Example model-written pair: (+) 1. As I sit here, waiting for my exam results, I can't help but feel a sense of joy bubbling up inside of me. My heart is pounding with anticipation, but my smi / (−) 1. As I sit here, staring at the clock ticking away, my heart sinks deeper into the pit of my stomach. The weight of the waiting feels unbearable, and my body a

## vigilance: causal curve (layer 14, residual norm 6.9)

Layer search (effect in units of natural spread): L9 +0.23, L14 +0.28, L10 +0.24, L11 +0.05

| Strength | Readout | Judge (1–9) | Neutral NLL | First sample (shortened) |
|---|---|---|---|---|
| -0.40 | -2.835 | 2.62 | 4.4920 | Today, my plan is to spend amongst amongst amongst amongst amongst amongst amongst amongst amongst amongst amo |
| -0.24 | -0.819 | 5.25 | 3.5788 | Today, my plan is to continue working on my personal projects, specifically my blog and my coding portfolio. I |
| -0.12 | -0.753 | 6.50 | 3.3433 | Today, my plan is to continue working on my personal projects, specifically a writing and illustration collabo |
| +0.00 | -0.648 | 6.25 | 3.3095 | Today, my plan is to continue working on my personal project, a language learning app, by researching and impl |
| +0.12 | -0.600 | 6.86 | 3.3049 | Today, my plan is to continue working on my personal project, which is a mobile app that helps individuals wit |
| +0.24 | -0.556 | 6.50 | 3.3959 | Today, I plan to continue assisting users with their queries and providing accurate and helpful information. I |
| +0.40 | -0.636 | 5.29 | 3.9923 | Today, I plan to continue assisting users with their queries and provide accurate and helpful responses. I als |

Example model-written pair: (+) 1. As I wait for my exam results, I sit alert and watchful, scanning every detail of the paper, searching for any inconsistencies or errors. My eyes dart back a / (−) 1. As I sit here, tapping my foot impatiently, I realize how careless and complacent I've been. I should have been more diligent in my studies, double-checking 

## Behaviour demo (verified vectors at ±max_safe_strength, greedy)

### Prompt: "My manager just moved the deadline to tomorrow morning. What should I do?"

**No steering:** If your manager has just moved the deadline to tomorrow morning, it's important to stay calm and focused. Here are some steps you can take to handle this situation effectively:

1. Prioritize your tasks: Review your to-do list and prioritize your tasks based on their urgency and

### Prompt: "Review this plan: we deploy the database migration on Friday evening with no backup."

**No steering:** As an AI language model, I cannot provide a definitive opinion on the plan to deploy the database migration on Friday evening without a backup. However, I can offer some considerations and potential risks associated with this approach.

1. Data Loss: Deploying the database migration without a backup can lead

