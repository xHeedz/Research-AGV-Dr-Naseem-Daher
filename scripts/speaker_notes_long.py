"""
Plain speaker notes for the long presentation, one entry per slide in slide order.
Used by scripts/build_long_deck.py (slide notes) and scripts/speaker_notes_pdf.py (printable page).

shows: what is on the screen, in one line
say:   what to say, a few short sentences
asked: a likely question and the short answer
"""

NOTES = [
    {"fn": "s_title", "title": "Driver Aggressiveness Index",
     "shows": "title",
     "say": "This week: I checked the labels by hand, let a network learn the formula, tested the model on German "
            "roads, and tried a new way to measure aggressiveness with no cut-offs at all: a best guess with a "
            "confidence band."},

    {"fn": "s_motivation", "title": "Motivation video: normal or aggressive?",
     "shows": "83 s video: three real drivers, the audience guesses, then the answers are revealed",
     "say": "Click to play. Before each reveal, pause the talk and ask the room to vote: hands up for normal, hands up "
            "for aggressive. After the reveal, ask what they looked at. The point: even people disagree, the dataset and "
            "my index disagree too, so measuring aggressiveness fairly is not obvious. That is this project.",
     "asked": "Why is driver 1 'normal' when the car is only 23 m behind at 105 km/h? Good question: that is under 1 s headway, "
              "which is close. The dataset labels the whole trip normal; on video it looks like steady driving. This "
              "disagreement is exactly what the audit and the smoothing deal with."},

    {"fn": "s_vocab_problem", "title": "The problem in eight words",
     "shows": "eight basic terms",
     "say": "REFERENCE SLIDE, SKIP IN THE TALK. Eight words that come back all the time. The index is one number from 0 to 100. We score every 10 second "
            "window. The label is the stored answer. Above the cut-off of 27.5 we call it aggressive. SUMO is the "
            "simulator where we know the true answer because we set it."},

    {"fn": "s_vocab_measure", "title": "What we measure, and how we grade it",
     "shows": "the signals and the two grades (AUC and accuracy)",
     "say": "REFERENCE SLIDE, SKIP IN THE TALK. Top row: what we measure on each car. Bottom row: how we grade. AUC is the one to remember: 0.5 is a coin "
            "flip, 1 is perfect. Leave one driver out means the model is always tested on a driver it has never seen."},

    {"fn": "s_vocab_learning", "title": "The learning part",
     "shows": "the learning terms",
     "say": "REFERENCE SLIDE, SKIP IN THE TALK. The agent is a program that watches a driver second by second and decides when it has seen enough to give a "
            "label. It learns by trial and error: right labels give points, waiting costs a little. KAN, FSM and RAG "
            "are the three new tools this week; each gets its own slide later."},

    {"fn": "s_vocab_core", "title": "Eight words for this talk",
     "shows": "the eight terms needed for the rest of the talk",
     "say": "Eight words before we start. The index is one number from 0 to 100. We score every 10 second window. The "
            "label is the stored answer, and the cut-off is the line that turns a score into a label. SUMO is a "
            "simulator, so there we know the true answer. The agent watches a driver and answers. Mu and sigma are a "
            "best guess and how unsure it is. AUC: 0.5 is a coin flip, 1 is perfect."},

    {"fn": "s_backup_divider", "title": "Extra explanations",
     "shows": "divider: everything after this is extra explanation, not presented",
     "say": "End of the talk. The slides after this are extra explanations, only for questions."},

    {"fn": "s_gaussian", "title": "No cut-offs: a mean and a spread",
     "shows": "the Gaussian agent: a best guess with a band, tightening over time",
     "say": "This is the new direction, and it removes the cut-offs completely. First, the truth itself: in SUMO "
            "every car now gets its own aggressiveness between 0 and 1, not one of three boxes. Second, the agent: "
            "instead of pressing wait, normal or aggressive, it says two numbers every second, a best guess and how "
            "unsure it is. It is rewarded by how likely the true value is under its guess, so being confidently wrong "
            "and being vague both cost points. Left: three drivers, the line is the guess, the shaded band is 90% sure, "
            "the dashed line is the truth. Right: the band shrinks as the agent watches. After 60 s it ranks drivers "
            "with 0.88 correlation; the old formula, calibrated the same way, gets 0.68.",
     "asked": "What is the 'direct' row? The same idea trained without reinforcement learning, just a network "
              "minimising the same loss. It is equally good (0.89), so the gain comes from the Gaussian output, not "
              "from RL itself."},

    {"fn": "s_irl", "title": "Inverse RL: each driver's own reward, with a band",
     "shows": "inverse RL learns each driver's preferences; a band says how sure",
     "say": "Inverse RL, reworked. Instead of scoring how a driver moves, it asks what the driver wants: how fast "
            "they like to go, what gap they prefer, how much they mind harsh acceleration. From that it estimates the "
            "aggressiveness, again with a band and no cut-offs. It ranks drivers with 0.71 correlation, and the 90% "
            "band holds the true value for 90% of drivers, exactly as it should. Left: the more decisions a driver "
            "makes while following a car, the tighter and better the estimate. It is weaker than the Gaussian agent, "
            "so the plan is to use it as an extra input rather than on its own.",
     "asked": "Did the band come straight from the math? I tried that first (a Laplace approximation): it gave the same "
              "wide band to everyone, because about 100 decisions per car do not pin the reward down. So the band is "
              "measured from training drivers with a similar amount of data."},

    {"fn": "s_cutoff_smoothing", "title": "Hard cut-off vs gradual reality, and smoothing",
     "shows": "left: the hard rule against what the data shows; right: four ways to soften it",
     "say": "The grey dashed line is our rule: below 27.5 normal, above it aggressive, so one point flips the label. The "
            "maroon line is what the data really shows: the share of aggressive trips rises slowly with the score. 27% "
            "of windows sit within 2 points of a cut-off, so two near identical drivers can get opposite labels. That is "
            "what the second audit group was. On the right, four ways to soften it, on real and simulated drivers. The "
            "best is a borderline band: between 25 and 30 say 'not sure yet' and keep watching.",
     "asked": "Why not just move the cut-off? On real drivers the 50/50 point is 30.3, on SUMO 26.9: one line cannot fit "
              "both. That is why the new direction (slide 13) drops the cut-off completely."},

    {"fn": "s_kan_formula", "title": "The KAN learns each shape; the formula takes them",
     "shows": "left: the curve the KAN learned for each input; right: the simple formula with those shapes",
     "say": "Instead of us deciding 'square this, keep that straight', the KAN learns the shape of every input from the "
            "data; each small plot is one input. It says acceleration should be straight and speed curved. I put those "
            "shapes back into the one-line formula and refitted the weights: on real drivers it goes from 0.841 to 0.865, "
            "and each change helps on its own.",
     "asked": "What is a KAN? A network where each input passes through its own learned curve and the curves are "
              "added, so every curve can be plotted and read. Adopting the shapes is a decision for Dr. Daher."},

    {"fn": "s_germany", "title": "From American roads to the German autobahn",
     "shows": "the simulated autobahn, how the agents transfer, and real German highway data",
     "say": "Top: the German autobahn I built in the simulator: 120 km/h, then no speed limit, keep right, trucks at "
            "80 km/h. Blue calm, gold normal, red aggressive. Bottom left: agents trained only on other roads, tested on "
            "German drivers they never saw; each grey dot is one training run, maroon the mean. With the old inputs: 73%. "
            "With speeds relative to the limit and the traffic, plus the physics signal: 80.7%, the same in every run. "
            "Adding German data and a country flag did not help yet; the German set is small. Right: on real German "
            "highway data the formula still finds tailgaters (0.80) and speeders (0.69) without being told the gap or the "
            "speed.",
     "asked": "Why do relative speeds transfer? 130 km/h means something else on an autobahn and in a US city; "
              "speed compared to the limit and to the cars around means the same everywhere."},

    {"fn": "s_pipeline", "title": "Pipeline",
     "shows": "the five steps from raw data to a label",
     "say": "Data goes in, gets cleaned, we compute signals, the formula turns them into a score, and the agent decides "
            "conservative, normal or aggressive. The three dark boxes are what changed this week.",
     "asked": "What does cleaning do? Missing values stay missing instead of becoming 0, and impossible values are removed."},

    {"fn": "s_equations", "title": "Equations",
     "shows": "every formula used in one table",
     "say": "REFERENCE SLIDE, SKIP IN THE TALK. Top row is the reference formula: a weighted average of the terms we know. Extended adds three new terms. "
            "KAN learns the shape of each term from data. The last row is the new reward: waiting costs more when the "
            "driver is in danger.",
     "asked": "What is d? Danger, from 0 to 1: it grows as time to collision drops under 4 s or the "
              "headway drops under 1 s."},

    {"fn": "s_audit_matrix", "title": "Formula against label on UAH",
     "shows": "2x2 table: label vs formula, and a doughnut",
     "say": "Most windows agree (1,903 and 1,243). Two groups disagree. 325 windows: the label says aggressive but the "
            "formula says calm; UAH's own software sides with the formula 72% of the time, so the label is wrong there. "
            "697 windows: the label says normal and the formula says aggressive; I watched the videos and these drivers "
            "are not aggressive, so the formula is wrong there.",
     "asked": "Why is the label wrong? UAH labels the whole trip, so calm moments in an aggressive trip are still "
              "labelled aggressive."},

    {"fn": "s_audit_cases", "title": "Two sampled windows",
     "shows": "one example from each disagreeing group, signal by signal",
     "say": "Left: the gap closes to 10 m at the end. The label is right and the formula reacts too late, which is why "
            "TTC was added. Right: 100 km/h in a 120 zone. The formula calls it aggressive because it only sees raw "
            "speed, which is why speed versus the limit was added."},

    {"fn": "s_audit_video", "title": "Two disagreements, on video",
     "shows": "the road video of those two windows",
     "say": "Two windows from the disagreeing groups, on video. Left: the dataset says aggressive and the formula says "
            "calm; watch the gap close from 52 m to 13 m: the dataset was right and the formula reacted too late, which "
            "is why time to collision was added. Right: the dataset says normal and the formula says aggressive; it is "
            "ordinary motorway driving behind trucks at 105 km/h in a 120 zone: the formula was wrong because it only "
            "saw raw speed, which is why speed versus the limit was added. I watched all sampled clips by hand: the "
            "second group are false alarms just over the cut-off."},

    {"fn": "s_smoothing", "title": "From a hard cut-off to a gradual probability",
     "shows": "grey: the hard cut-off; maroon: what the data really shows",
     "say": "The grey line is our rule: below 27.5 normal, above it aggressive. One point can flip the label. The maroon "
            "line is the real share of aggressive trips at each score: it rises slowly. 27% of windows sit within 2 "
            "points of a cut-off, so near identical drivers get opposite labels. That is the problem to fix.",
     "asked": "How do you fix it? Smoothing the line helps a bit (backup slides). The real fix is to drop the cut-off "
              "entirely and give a number with a confidence band: slides 9 and 10."},

    {"fn": "s_smoothing_result", "title": "What smoothing does to the disagreements",
     "shows": "the three smoothing methods compared with the hard cut-off",
     "say": "Probability: say '60% aggressive' instead of a hard label. Borderline band: scores between 25 and 30 are "
            "'not sure yet', the agent keeps watching. Hysteresis: only switch to aggressive after two windows in a row "
            "above 30, like a thermostat. Probability removes the most false alarms (697 down to 382). The band has the "
            "best accuracy (81%) on the windows it decides. Hysteresis is the only one that also catches some of the "
            "missed aggressive windows.",
     "asked": "What is the catch with the band? About a quarter of windows wait for more data instead of getting a "
              "label right away."},

    {"fn": "s_signals", "title": "What each signal is worth on its own",
     "shows": "AUC of each signal alone, darker is better",
     "say": "AUC: 0.5 is a coin flip, 1 is perfect. The physics signal (IDM residual: how far the driver is from what a "
            "normal car-following model would do) is one of the best on both real and simulated drivers. Time to "
            "collision alone is a coin flip, because dangerous moments are short, so it went into the reward instead.",
     "asked": "Why is IDM so high on SUMO? SUMO cars are IDM cars, so it is partly by construction."},

    {"fn": "s_radar", "title": "Reference, extended formula and KAN on each UAH driver",
     "shows": "radar: one spoke per driver, further out is better",
     "say": "Each driver is tested after training on the other five. The reference scores 0.842, the extended formula "
            "0.860 and the KAN 0.894. The KAN is best on all six drivers."},

    {"fn": "s_kan", "title": "Shapes the KAN learned from the data",
     "shows": "the curve the KAN learned for each input",
     "say": "Instead of us choosing squared or linear, the KAN learns the shape. It learned acceleration straight, not "
            "squared, and speed curved, mattering mostly at high speed. That is the opposite of the change we made last "
            "week, so it is a question for Dr. Daher.",
     "asked": "What is a KAN? A network where each input goes through its own learned curve and the curves are added, "
              "so every curve can be plotted and read."},

    {"fn": "s_training", "title": "Accuracy against training length",
     "shows": "accuracy of PPO and DQN as training gets longer",
     "say": "One million steps takes 2.6 minutes. PPO is flat between 71 and 74% from the start. DQN explores randomly "
            "at first, then catches up. Training longer does not help: the limit is the information the agent gets, not "
            "the training time."},

    {"fn": "s_waterfall", "title": "Only new information moves the ceiling",
     "shows": "waterfall: what each change added to accuracy",
     "say": "Start at 72.2%. New signals add 7.3 points. The risk reward and three times longer training add almost "
            "nothing. We end at 79.8% on the simulated test drivers."},

    {"fn": "s_fsm", "title": "Three experts switched by a state machine",
     "shows": "one expert per road type vs one shared agent",
     "say": "A small state machine picks the expert for the current road type. Experts win on urban and weather and are "
            "equal overall (80.1% vs 79.7%). The experts use the same rule with thresholds shifted per road type, so one "
            "agent with a threshold per road type does the same job."},

    {"fn": "s_autobahn", "title": "Simulated German autobahn",
     "shows": "animation of the simulated autobahn, the traffic mix and the rules",
     "say": "Three lanes, 120 km/h then no speed limit. Cars keep right, only aggressive ones overtake on the right, and "
            "15% are trucks at 80 km/h. Colours: blue conservative, gold normal, red aggressive, grey trucks."},

    {"fn": "s_german", "title": "Transfer to the autobahn",
     "shows": "four agents tested on German runs they never saw",
     "say": "A, trained on other roads with the old inputs: 72.6%. B, same roads but with relative speeds and the physics "
            "signal: 80.8%, without ever seeing a German road. Adding German data and a country flag (C, D) did not "
            "help yet, but the German training set is small and those were single runs.",
     "asked": "Why do relative speeds help? 130 km/h means something different on an autobahn than in the US; speed "
              "relative to the limit and to the traffic means the same everywhere."},

    {"fn": "s_highd", "title": "Real highD, rule-violation labels",
     "shows": "real German highway data, labelled by breaking a rule",
     "say": "highD has no aggressive labels, so a window is marked aggressive when the driver follows closer than 0.9 s "
            "or drives 20% over the limit: 26% of windows. With all terms the score is 0.97, but that is circular. "
            "Without gap and limit, the extended formula still finds the violators at 0.83."},

    {"fn": "s_replay", "title": "Replay: how the agent decides",
     "shows": "second by second replay of two drivers",
     "say": "Left: the agent follows a car, sees enough and labels normal, correct. Right: the driver is never close to "
            "a car, so the agent has little to go on and labels conservative, which is wrong."},

    {"fn": "s_rag", "title": "RAG: where it plugs in",
     "shows": "where retrieval would feed the agent",
     "say": "The RAG was built in October but is not inside any model yet. Plan: find similar normal windows (same road "
            "type, traffic, limit, country) and give the agent how this driver ranks among them. The rule files are only "
            "for explaining a decision."},

    {"fn": "s_done_divider", "title": "The six next steps, tried",
     "shows": "divider: the six next steps from last time",
     "say": "Last time I ended with six next steps. I did five of them this week; DriveDNA is still waiting for the "
            "owners to give access."},

    {"fn": "s_done_smoothing", "title": "Smoothing holds on a second dataset",
     "shows": "the three smoothing methods on real (UAH) and simulated (SUMO) drivers",
     "say": "I tested the smoothing on the simulated drivers too, to make sure it was not a UAH accident. The borderline "
            "band is the best on both. Interesting detail: on SUMO the 50/50 point is 26.9, right at our cut-off, but on "
            "the real UAH drivers it is 30.3. So the cut-off is fine for the simulator and too low for real drivers.",
     "asked": "Then why not move the cut-off to 30? Because then it would be wrong for SUMO. A band from 25 to 30 that "
              "says 'not sure yet' covers both."},

    {"fn": "s_done_kan", "title": "The formula with the shapes the KAN learned",
     "shows": "the closed form formula with acceleration straight and speed cubed, against the reference",
     "say": "The KAN told us acceleration should be straight and speed curved. I put those shapes back into the simple "
            "formula and refitted the weights. Both changes help on real drivers: 0.841 to 0.865. Each change helps on "
            "its own too. The only cost is a small drop at separating normal from conservative.",
     "asked": "Is this the new formula? That is the decision for Dr. Daher: it is better on real drivers, and it is "
              "still one line anyone can read."},

    {"fn": "s_done_rag", "title": "Context inside the agent",
     "shows": "the RAG idea as one new input, and the accuracy with and without it",
     "say": "The RAG idea, made concrete: before deciding, the agent is told how this driver ranks among normal drivers "
            "from the same situation, same road and same traffic state. It did not help: 79.3% without it, 78.8% with "
            "it, over three training seeds. The agent already knows the road type and the speed relative to the limit "
            "and the traffic, which is most of what the context says.",
     "asked": "So is RAG dead? Not for real data: there the context differs much more (countries, roads, traffic) than "
              "inside one simulator. It is still useful for explaining a decision."},

    {"fn": "s_done_german", "title": "German transfer over three seeds",
     "shows": "accuracy of the four German agents for each training seed, and each highD rule on its own",
     "say": "Can a model trained on other roads judge German drivers? Each dot is one training run. The agent that "
            "sees speeds relative to the limit and the traffic, plus the physics signal, scores 80.7% on German "
            "autobahn drivers it never saw, and it is the same within 0.1 point across three runs. Adding German data "
            "and a country flag does worse, because the German training set is small. On the right, real German highway "
            "data: the extended formula still finds tailgaters (0.80) without being told the gap, and speeders (0.69) "
            "without being told the speed.",
     "asked": "Why is 'German only' the worst? It trains on about 3,800 cars instead of 22,800; more autobahn data "
              "is the next step for it."},

    {"fn": "s_done_intervention", "title": "Damping the flagged cars in SUMO",
     "shows": "the index decides how to calm a flagged car, and what happened to the traffic",
     "say": "Dr. Kurdahi's idea: use the parts of the index to decide how to intervene. If acceleration is the biggest "
            "part, damp the throttle; if it is proximity, keep more distance; if it is speed, slow down. Honest result: "
            "it made things worse. Close calls and hard braking went up. Without the slow-down, the merge road flowed "
            "faster, but hard braking still went up. The reason: changing a car's behaviour suddenly makes it brake. The "
            "index itself flags well: 97% of aggressive cars and only 2% of conservative ones.",
     "asked": "Does this change the ego car? No. There is no ego car here; this is only a what-if on the simulated cars."},

    {"fn": "s_next", "title": "What comes next",
     "shows": "six next steps",
     "say": "Next: take the Gaussian agent to real drivers, which needs a continuous truth there (UAH's own DriveSafe "
            "score or rule violations on highD). Feed the inverse RL reward into the Gaussian agent. Decide on the KAN "
            "shapes with Dr. Daher. More German data, DriveDNA once access comes, and a gradual intervention."},

    {"fn": "s_glossary", "title": "Glossary",
     "shows": "all remaining terms, for reference",
     "say": "REFERENCE SLIDE, SKIP IN THE TALK. Reference only. Come back here if a word in the talk was unclear."},
]
