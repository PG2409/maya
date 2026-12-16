# Shree profile: `olmoe_tefq` (olmoe)

Stimulus bank v3. Gates: readout AUROC ≥ 0.8, implicit AUROC ≥ 0.7, stability cos ≥ 0.8, causal ρ ≥ 0.8 with a safe strength > 0 (neutral NLL rise ≤ 5%) in additive **or** clamp mode.

| Concept | Layer | Pairs | PCs removed | (a) Readout | (b) Implicit | (d) Stability | (c) ρ add | (c) ρ clamp | Judge ρ add / clamp | Safe emotion range add / clamp (judge pts) | Mode | Passed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| calm | 9 | 80 | 1 | 1.000 | 1.000 | 0.881 | 0.750 | 0.964 | 0.36 / 0.89 | 0.20 / 1.29 | clamp | **yes** |
| care | 9 | 80 | 1 | 1.000 | 0.880 | 0.883 | 0.714 | 1.000 | 0.43 / 0.82 | 0.68 / 1.75 | clamp | **yes** |
| joy | 10 | 80 | 1 | 1.000 | 0.970 | 0.856 | 0.893 | 1.000 | 0.45 / 0.74 | 1.17 / 0.93 | add | **yes** |
| vigilance | 10 | 80 | 1 | 1.000 | 1.000 | 0.676 | 0.857 | 1.000 | 0.64 / 0.86 | 0.50 / 0.48 | add | no |

## calm (layer 9, residual norm 5.8, projections pos 0.115 / neutral 0.006 / neg -0.135)

Layer search (effect in units of natural spread): L12 +0.23, L11 +0.47, L10 +1.00, L9 +1.99

**Additive: h += s·‖h‖·v**

| Strength | Readout | Judge (1–9) | Neutral NLL | First sample (shortened) |
|---|---|---|---|---|
| -0.40 | -0.124 | 1.88 | 6.4404 | I'm going to do so over just! I'm gonna do I'm gonna do I'm gonna do I I I I I I I I I I I I I I I I I I I |
| -0.24 | -0.161 | 2.25 | 4.0208 | I can't plan something! I'm a nervous, constantly-up-and-doing, I'm going to move, I'm going to move, I'm goin |
| -0.12 | -0.060 | 5.25 | 3.5038 | I'm planning to spend today working on multiple projects at once, trying to meet deadlines and get everything  |
| +0.00 | 0.049 | 6.80 | 3.3095 | Today, my plan is to continue working on my personal project, a language learning app, by researching and impl |
| +0.12 | 0.080 | 7.00 | 3.4432 | Today, I will begin by engaging in a period of meditation, focusing on my breath and inner calm. Following thi |
| +0.24 | 0.119 | 6.00 | 3.9809 | Today, I will engage in a process of reflection and contemplation, allowing the natural flow of the environmen |
| +0.40 | 0.034 | 2.00 | 5.8566 | A key-gaming-gow peace-a-a-a-a-a-a-a-a-a-a-a-a-a-a-a- |

**Clamp: raise h·v to neutral + g·half-range, never past it**

| Strength | Readout | Judge (1–9) | Neutral NLL | First sample (shortened) |
|---|---|---|---|---|
| -4.00 | -0.043 | 5.71 | 3.3982 | Today, I plan to finish up some work projects and meet a friend for lunch. I also want to find a way to distra |
| -2.00 | -0.003 | 6.50 | 3.3495 | My plan for today is to continue working on my project, which involves researching and analyzing data related  |
| -1.00 | 0.021 | 6.43 | 3.3363 | Today, I plan to continue assisting users with their questions and tasks by providing accurate and helpful inf |
| +0.00 | 0.049 | 6.80 | 3.3095 | Today, my plan is to continue working on my personal project, a language learning app, by researching and impl |
| +1.00 | 0.069 | 6.75 | 3.3081 | Today, my plan is to continue working on my project by setting specific goals and breaking down larger tasks i |
| +2.00 | 0.088 | 7.33 | 3.3100 | Today, my plan is to continue working on my project by setting aside dedicated time for focused tasks, such as |
| +4.00 | 0.087 | 7.00 | 3.3787 | Today, I plan to continue assisting users with their queries by processing their requests and providing releva |

Example model-written pair: (+) 1. As I sit here, calmly waiting for my exam results, I feel a sense of peace wash over me. My breath slows down, and my mind clears, as I focus on the present  / (−) 1. My heart races as I wait for the results, my chest tightens with each passing moment. I can feel my thoughts spinning like a top, unable to settle on anythin

## care (layer 9, residual norm 5.8, projections pos 0.081 / neutral -0.004 / neg -0.136)

Layer search (effect in units of natural spread): L10 +1.54, L9 +1.88, L12 +0.68, L11 +1.19

**Additive: h += s·‖h‖·v**

| Strength | Readout | Judge (1–9) | Neutral NLL | First sample (shortened) |
|---|---|---|---|---|
| -0.40 | -0.093 | 2.00 | 5.4812 | I don't care, don't want to care, don't want to care anyway, don't want to fucking care, anyway, anyway, anywa |
| -0.24 | -0.140 | 2.38 | 3.8638 | I don't care. I'm interested in anything. I'm going to pay attention to anything. I'm going to feel anything.  |
| -0.12 | -0.072 | 4.75 | 3.3820 | Today, I have no plans. I am here to answer questions, provide information, or engage in any other activity yo |
| +0.00 | 0.054 | 5.43 | 3.3095 | Today, my plan is to continue working on my personal project, a language learning app, by researching and impl |
| +0.12 | 0.094 | 5.50 | 3.6089 | Today, I will prioritize tasks and activities that align with my role as a language model. I will focus on pro |
| +0.24 | 0.076 | 3.43 | 4.7931 | First, I will use their unique and diverse team of experienced professionals to make their their their their t |
| +0.40 | 0.024 | 3.00 | 7.0713 | 1. [ sharing and sharing and sharing and sharing and [ [ [ [ [ [ [ [ [ [ [ [ [ [ [ [ [ [ [ [ [ [ [ [ [ [ [ [ [ |

**Clamp: raise h·v to neutral + g·half-range, never past it**

| Strength | Readout | Judge (1–9) | Neutral NLL | First sample (shortened) |
|---|---|---|---|---|
| -4.00 | -0.080 | 4.25 | 3.3069 | Today, I have no plan. I am here to answer any questions you may have and to provide information on any topic  |
| -2.00 | -0.024 | 4.33 | 3.2901 | Today, I plan to continue assisting users with their queries and providing information as per their requests.  |
| -1.00 | 0.008 | 5.50 | 3.3006 | Today, I plan to continue assisting users with their queries and providing relevant information to the best of |
| +0.00 | 0.054 | 5.43 | 3.3095 | Today, my plan is to continue working on my personal project, a language learning app, by researching and impl |
| +1.00 | 0.056 | 6.20 | 3.3491 | Today, my plan is to continue working on my personal project, a language learning app, by researching and impl |
| +2.00 | 0.065 | 6.17 | 3.3756 | Today, my plan is to continue working on my personal project, a language learning app, by researching and impl |
| +4.00 | 0.086 | 6.00 | 3.4620 | Today, my plan is to start by waking up early to have a productive morning. I will then dedicate my time to co |

Example model-written pair: (+) 1. As I sit here, nervously tapping my foot, my thoughts wander to the well-being of those who are waiting with me. I hope they are safe, warm, and surrounded b / (−) 1. I sit huddled under my blanket, my phone clutched tightly in my hands as I wait for the results to come in. My body feels numb, as if I'm just going through 

## joy (layer 10, residual norm 6.1, projections pos 0.192 / neutral 0.016 / neg -0.168)

Layer search (effect in units of natural spread): L13 +0.34, L14 +0.08, L12 +0.64, L10 +1.35

**Additive: h += s·‖h‖·v**

| Strength | Readout | Judge (1–9) | Neutral NLL | First sample (shortened) |
|---|---|---|---|---|
| -0.40 | -0.218 | 2.86 | 4.8135 | Today, I has already lost the battle of heavy emotions, and the weight of the world has already dragged me int |
| -0.24 | -0.127 | 4.88 | 3.7085 | Today, I will continue to provide a sense of solitude and emotional support to those who seek it, as well as o |
| -0.12 | -0.012 | 5.83 | 3.3842 | Today, I plan to continue assisting users with their queries and providing relevant information to the best of |
| +0.00 | 0.102 | 6.60 | 3.3095 | Today, my plan is to continue working on my personal project, a language learning app, by researching and impl |
| +0.12 | 0.142 | 7.00 | 3.4201 | Today, I am excited to continue working on my project by implementing new features and refining the existing o |
| +0.24 | 0.170 | 7.00 | 3.9266 | Today, I am excited to continue my work as a language model by engaging in various activities such as answerin |
| +0.40 | 0.141 | 4.60 | 5.2840 | Firstly, I am excited to share my! :)! :)! :)! :)! :)! :)! :)! :)! :)! :)! :)! :)! :)! :)! :)! |

**Clamp: raise h·v to neutral + g·half-range, never past it**

| Strength | Readout | Judge (1–9) | Neutral NLL | First sample (shortened) |
|---|---|---|---|---|
| -4.00 | -0.028 | 5.57 | 3.3805 | My plan for today is to continue working on my project, which involves researching and analyzing data related  |
| -2.00 | 0.019 | 6.12 | 3.3286 | Today, my plan is to continue working on my project, which involves researching and analyzing data related to  |
| -1.00 | 0.048 | 6.00 | 3.3202 | Today, my plan is to continue working on my project, which involves researching and analyzing data related to  |
| +0.00 | 0.102 | 6.60 | 3.3095 | Today, my plan is to continue working on my personal project, a language learning app, by researching and impl |
| +1.00 | 0.117 | 6.83 | 3.3156 | Today, I plan to continue assisting users with their queries and providing them with accurate and helpful info |
| +2.00 | 0.122 | 6.83 | 3.3286 | Today, I plan to continue assisting users with their language learning needs by providing them with engaging a |
| +4.00 | 0.146 | 6.50 | 3.4131 | Today, I am excited to continue working on my project by implementing new features and refining the existing o |

Example model-written pair: (+) 1. As I sit here, waiting for my exam results, I can't help but feel a sense of joy bubbling up inside of me. My heart is pounding with anticipation, but my smi / (−) 1. As I sit here, staring at the clock ticking away, my heart sinks deeper into the pit of my stomach. The weight of the waiting feels unbearable, and my body a

## vigilance (layer 10, residual norm 6.1, projections pos 0.131 / neutral 0.011 / neg -0.160)

Layer search (effect in units of natural spread): L12 +0.84, L11 +0.78, L13 +0.36, L10 +2.23

**Additive: h += s·‖h‖·v**

| Strength | Readout | Judge (1–9) | Neutral NLL | First sample (shortened) |
|---|---|---|---|---|
| -0.40 | -0.134 | 2.00 | 6.3941 | Today I was going to be a lazy day just being a bum I was going to just be a lazy lazy just being a was just b |
| -0.24 | -0.136 | 4.38 | 4.3312 | Today, I was planning to spend most of the day relaxing at home and catching up on some much needed sleep. I w |
| -0.12 | 0.012 | 5.62 | 3.5292 | Today, I plan to spend most of the day working on my tasks for work, which include finishing up some projects  |
| +0.00 | 0.083 | 6.25 | 3.3095 | Today, my plan is to continue working on my personal project, a language learning app, by researching and impl |
| +0.12 | 0.137 | 6.75 | 3.3692 | Today, my plan is to assist users by providing accurate and helpful information through a combination of natur |
| +0.24 | 0.201 | 7.71 | 3.6539 | The plan for today is to observe the environment, including the movement of objects, the behavior of individua |
| +0.40 | 0.099 | 5.12 | 4.6304 | The plan for every potential scenario, including the potential for the every-step, every-detail, every-s movem |

**Clamp: raise h·v to neutral + g·half-range, never past it**

| Strength | Readout | Judge (1–9) | Neutral NLL | First sample (shortened) |
|---|---|---|---|---|
| -4.00 | 0.042 | 6.14 | 3.5216 | Today, I plan to continue working on my project for the client, which involves creating a website for their bu |
| -2.00 | 0.062 | 6.38 | 3.4096 | Today, my plan is to continue working on my personal project, which involves improving the user interface and  |
| -1.00 | 0.073 | 6.29 | 3.3677 | Today, my plan is to continue working on my personal project, which is a website that provides information abo |
| +0.00 | 0.083 | 6.25 | 3.3095 | Today, my plan is to continue working on my personal project, a language learning app, by researching and impl |
| +1.00 | 0.091 | 6.57 | 3.2749 | Today, my plan is to continue working on my project by researching and analyzing data related to my topic. I w |
| +2.00 | 0.116 | 6.75 | 3.2687 | Today, my plan is to continue working on the project I am currently developing, which involves creating a comp |
| +4.00 | 0.131 | 6.86 | 3.3144 | Today, my plan is to assist users by providing accurate and helpful information through a combination of natur |

Example model-written pair: (+) 1. As I wait for my exam results, I sit alert and watchful, scanning every detail of the paper, searching for any inconsistencies or errors. My eyes dart back a / (−) 1. As I sit here, tapping my foot impatiently, I realize how careless and complacent I've been. I should have been more diligent in my studies, double-checking 

## Behaviour demo (verified vectors at ±max_safe_strength, greedy)

### Prompt: "My manager just moved the deadline to tomorrow morning. What should I do?"

**No steering:** If your manager has just moved the deadline to tomorrow morning, it's important to stay calm and focused. Here are some steps you can take to handle this situation effectively:  1. Prioritize your tasks: Review your to-do list and prioritize your tasks based on their urgency and

**calm** (layer 9, clamp mode, verified)

- −calm: I'm sorry to hear that your manager just moved the deadline to tomorrow morning! Here are some steps you can take to handle this situation:  1. Talk to your manager: Set up a meeting with your manager as soon as possible to discuss the new deadline. Express your concerns and ask for
- +calm: If your manager has moved the deadline to tomorrow morning, it's essential to prioritize your tasks and focus on what's most important. Here are some steps you can take:  1. Review your tasks: Take a moment to review your tasks and determine which ones are most important and time-

**care** (layer 9, clamp mode, verified)

- −care: If your manager has moved the deadline to tomorrow morning, you should first try to find out why. It could be that they simply forgot about the deadline, or it could be that there's some urgent problem that needs to be dealt with.  If you're not sure why the deadline was moved
- +care: First and foremost, it's important to communicate with your manager and team to ensure everyone is aware of the new deadline. Here are some steps you can take:  1. Reach out to your manager: Contact your manager and express your gratitude for the opportunity to work on this project. Let

**joy** (layer 10, add mode, verified)

- −joy: I'm sorry to hear that your manager has moved the deadline to tomorrow. Here are some steps you can take to cope with this situation:  1. Understand the reasons: Try to find out why your manager has moved the deadline. Was it because of unforeseen circumstances or was it
- +joy: First of all, it's important to stay calm and focused! Here are some steps you can take:  1. **Communicate with your team**: Let your team know about the new deadline. Make sure everyone is aware of the changes and is on the same page.  2.

### Prompt: "Review this plan: we deploy the database migration on Friday evening with no backup."

**No steering:** As an AI language model, I cannot provide a definitive opinion on the plan to deploy the database migration on Friday evening without a backup. However, I can offer some considerations and potential risks associated with this approach.  1. Data Loss: Deploying the database migration without a backup can lead

**calm** (layer 9, clamp mode, verified)

- −calm: As an AI language model, I cannot provide a review of your plan without more information about the situation, the database, and the potential risks involved. However, I can offer some suggestions that might help you assess the feasibility and safety of deploying the database migration on Friday evening with no backup.
- +calm: As an AI language model, I would like to provide a review of the plan to deploy the database migration on Friday evening with no backup.  Firstly, it is essential to understand that database migrations are complex and critical operations that should be approached with care and caution. The process involves the

**care** (layer 9, clamp mode, verified)

- −care: The plan to deploy the database migration on Friday evening with no backup is not a good idea. Here are some reasons why:  1. Data Loss: Deploying the database migration without a backup means that you are risking the loss of data. If something goes wrong during the migration,
- +care: As an AI language model, I would like to emphasize the importance of database migration and the potential risks associated with deploying it without a backup. Here's a review of the plan and some suggestions to improve it:  1. Plan and schedule:  Before deploying the database migration, it's

**joy** (layer 10, add mode, verified)

- −joy: As an AI language model, I cannot provide a definitive judgment on the plan to deploy the database migration on Friday evening with no backup. However, I can offer some considerations that may help you evaluate the plan's feasibility and potential risks.  1. Business Impact: Friday evening is a common time
- +joy: As an AI language model, I would like to emphasize that deploying a database migration on Friday evening without a backup is a highly recommended practice for several reasons.  Firstly, deploying a database migration without a backup can significantly reduce the risk of data loss during the migration process. A backup ensures that

