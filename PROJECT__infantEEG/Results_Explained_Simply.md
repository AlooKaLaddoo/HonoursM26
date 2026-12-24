# What we found, explained simply

This is a plain-language walk through the Results section and Figures 1–7 of the infant EEG paper. Every number here is the same as in the paper.

---

## First, the basic idea

**What we recorded.** 19 babies wore a cap with 19 little sensors (electrodes) while they were napping. Each sensor picks up the tiny electrical signals the brain makes. Each baby was recorded twice: once at about 3 months old (**session 1**) and again about 3 months later, at about 6 months old (**session 2**).

**What a "brain network" is.** Imagine the 19 sensors as 19 dots on the head. Draw a string between every pair of dots. With 19 dots there are **171 strings**. A string is thick when the two spots' signals go up and down together, and thin when they don't. That picture of dots and strings is the brain network. The dots are called **nodes** (or electrodes) and the strings are called **edges** (or connections).

**What we measured on the network.** From each network we measured **26 different things**, called **F01 to F26**.
- Some describe the strings. For example, F01 is simply how thick each string is.
- Others describe each dot's role. For example, how many strong strings a dot has, or whether it sits on many "shortcut" routes through the network.
- Some are measured for the whole signal (broadband) and some for slow or fast brain rhythms only (delta, theta, alpha and beta bands).

**How we compare two networks.** We use one number between **0 and 1**, called the **weighted Jaccard similarity**:
- **1** means exactly the same.
- **0** means nothing in common.
- For one string, it is the smaller value divided by the bigger value. If a string is 3 thick in one baby and 4 thick in another, the similarity is 3 ÷ 4 = 0.75.

**How the recording is used.** Each recording was cut into **12 short pieces** (epochs) of 2.56 seconds each. Comparisons are made piece by piece and then averaged.

**The two big questions:**
1. **Are all babies' brain networks alike?** We call this *universality*.
2. **Does each baby have its own personal pattern, like a fingerprint?** We call this *individuality*.

---

## Figure 1: the plan of the study

This is a drawing of what we compared. It shows two babies (a and b), each recorded twice. Each recording is a strip of 12 boxes, one box per piece. The first 6 boxes are white and the last 6 are grey.

The arrows show the comparisons:

| Arrow | What is compared | Question it answers |
|---|---|---|
| **U** (universality) | Baby a with baby b, same session | Are different babies alike? |
| **W** (within-recording stability) | First half of baby a's recording with its own second half | Is a baby consistent with itself during one nap? |
| **O** (matched baseline, dashed) | First half of baby a with second half of baby b | How alike are two *different* babies in the same comparison? (W is compared against this.) |
| **I_self** | Baby a at 3 months with baby a at 6 months | Does a baby still look like itself 3 months later? |
| **I_others** | Baby a at 3 months with baby b at 6 months | How alike are different babies across the two ages? |

All 171 pairs of babies were compared, not just the two in the drawing.

---

## Figure 2: the summary of everything

**What it shows.** Each row is one of the 26 measurements (F01 to F26). Each dot is one similarity number between 0 and 1.

**The three panels:**
- **A (green), W:** how much each baby resembles itself within one nap.
- **B (blue), U:** how much different babies resemble each other.
- **C (red), I_self and I_others:** how much each baby resembles itself three months later (I_self), and how much different babies resemble each other across the two ages (I_others).

**Filled and open dots.** In A and B, filled dots are session 1 and open dots are session 2. In C, the filled triangle is I_self and the open triangle is I_others.

**The horizontal lines** show mean ± one standard deviation, i.e. how much the number changes from one baby (or one pair of babies) to another. A short line means all babies were about equally alike; a long line means they varied a lot.

**Careful:** two lines that overlap do **not** mean two numbers are equal. In particular, the red triangles in panel C overlap a lot, but whether I_self beats I_others was checked with a separate test.

---

## Result 1: all babies share the same basic brain plan

- **Babies are more alike than chance.** For all 26 measurements and at both ages, babies were more similar to each other than you would expect by chance. We checked this by shuffling one baby's strings at random 200,000 times. The shuffled versions were never as similar as the real babies, so p = 5 × 10⁻⁶, the smallest value this test can give.
- **How alike depends on the measurement.** It ranged from 0.175 for one measurement (F12, which shortcut strings a network uses) to 0.830 for another (F06, how "central" each dot is). For string thickness, babies scored between 0.590 and 0.653.
- **String by string.** We asked, for every single string, whether babies were alike at both ages ("universal" strings). For string thickness and similar measurements, 77–92% of the strings were universal. For the yes/no version of the network, where a string is either kept or not, only 28–36% were.

**Where the similarity is strongest.**
- **Close together, very alike; far apart, much less.** Strings *inside* one brain region, such as two frontal sensors, were very alike across babies (about 0.76–0.83). Long strings between far-apart regions, such as frontal to back of the head, were much less alike (about 0.43–0.47).
- **Universal strings.** For string thickness, 32 of the 34 strings inside a region were universal, against 112 of the 137 strings between regions.
- **Distance.** In 16 of the 18 string measurements, the farther apart two sensors were, the less alike babies were at that string.

---

## Figure 3: zooming into one dot of Figure 2

**What it is.** Figure 2 squeezes everything into one number per measurement. Figure 3 opens up one of those numbers: the top blue dot in Figure 2B, string thickness (F01).

**How it is laid out:**
- Each **row** is one pair of babies (171 rows).
- Each **column** is one string (171 columns), grouped by brain region, e.g. F–F means frontal to frontal.
- Each little **square** shows how alike the two babies are at that string. Bright yellow and white mean very alike; dark red means not alike.
- **Panel A** is age 3 months and **panel B** is age 6 months.

**Other details:**
- Rows are sorted from the pair with the smallest age difference (top) to the largest (bottom).
- The green line marks the twins.
- The coloured strip on top says whether each string stays on the left side of the head, the right side, crosses over, or touches the middle.

**What to notice:**
- **Bright columns.** Some columns are bright for almost every pair, which means all babies agree there. These are mostly strings inside one region, like F–F.
- **Dark columns.** Columns for long strings, like F–O, are darker.
- **Panel B is brighter.** Babies became more alike between 3 and 6 months.

**Do Figures 2 and 3 agree? Yes:**
- Baby pairs that look alike overall in Figure 2 also look alike across the squares of Figure 3 (correlation r = 0.97 and 0.95).
- The average colour of the heatmap (0.567 and 0.613) is a bit lower than the Figure 2 dot (0.611 and 0.653). That is because Figure 2 gives more weight to thick strings, and thick strings happen to be the most alike between babies.

---

## Result 2: during one nap, each baby is consistent with itself

**Comparing a baby with itself.** Compare the first half of a nap with the second half of the same baby, and compare that with the first half of one baby against the second half of a different baby. The baby always looked a bit more like itself:
- Self-likeness was higher for **all 26 measurements** at both ages.
- That extra self-likeness was statistically clear for **23 of 26** at 3 months and **all 26** at 6 months.
- It was biggest for the fast beta rhythm (an extra 0.156).
- For string thickness, 80 strings (3 months) and 61 strings (6 months) showed this clearly.

**In plain words:** within one nap, each baby has a recognisable "style".

---

## Result 3: three months later, the personal pattern has almost disappeared

**Is a baby still recognisable three months later?** Barely:
- For string thickness, a baby's similarity to its own earlier recording was 0.6357, against 0.6276 for a different baby. That is a difference of less than 0.01.
- The difference was positive for all 26 measurements but always small (0.001 to 0.017).
- After correcting for the fact that we tested 26 things, only one measurement stayed significant: theta-rhythm string thickness (F21, difference 0.0105).

**The guessing game (identification).** We take each baby at 3 months and ask which 6-month recording looks most like it. If it picks the right baby, that is a correct guess.
- Pure luck would give **5.3%** correct (1 in 19).
- Our best measurement got **15.8%** on average, and **21.1%** in its best direction.
- None of these beat luck once we corrected for testing 26 measurements.

---

## Figure 4: the guessing game as a picture

**What it shows.** Each panel is a 19 × 19 grid for one measurement:
- **Rows** are babies at 3 months and **columns** are babies at 6 months.
- Each square shows how alike that pair of recordings is. Brighter means more alike.
- The **cyan boxes along the diagonal** are each baby compared with itself.

**What a strong fingerprint would look like.** The diagonal would be clearly brighter than everything else. It isn't: the diagonal squares look much like the rest.

**Panel titles** give the difference between self and others (I_diff), its corrected significance (q), and the guessing accuracy.

---

## Result 4: looking at every single dot and string

- **Many universal parts, almost no personal ones.** Out of all **3,230** dots and strings across the 26 measurements, lots were universal (shared by all babies). Only **one** was "individual" (personal to each baby): the F8–T6 string in the slow delta rhythm, yes/no version. None were both.
- **No string carries a personal signature.** The personal score of each string stayed close to zero, whether the string was very universal or not.
- **Distance doesn't matter for personal scores.** They were not related to how far apart the sensors were.
- **No electrode carries one either.** No single electrode showed a clear personal signature.

---

## Figure 5: every single dot and string on one map

**What each panel shows.** Each panel is one measurement, and each point is one string (panels A, C, D) or one electrode (panel B).
- **Left to right:** how alike all babies are there (universality). Further right means more shared.
- **Bottom to top:** how much more a baby resembles itself than other babies, three months later (the personal score). Higher means more personal.
- **The dashed line** is zero, i.e. no personal advantage.

**What the markers mean:**
- **Colour** tells you where on the head the point is.
  - In panel B (electrodes), the region: F frontal, C central, T temporal, P parietal, O occipital.
  - In panels A, C, D (strings), the two regions it connects, e.g. F–O is frontal to occipital.
  - Electrodes and strings use two separate sets of colours, so no colour means two things.
- **Shape:** circle means an electrode, or a string inside one region; triangle means a string between two regions.
- **Fill:** filled means universal (alike across babies at both ages); open means not.

**What to notice:**
- **Everything hugs the dashed line.** Nothing is clearly personal.
- **Panel A.** The filled blue circles on the right are the 21 frontal-to-frontal strings. All of them are universal, with universality 0.70 to 0.94. The long frontal-to-back strings (triangles) sit on the left, at 0.41 to 0.53.

---

## Result 5: what changed between 3 and 6 months

- **Babies got more alike.** This was clear for 9 measurements, including string thickness for the whole signal (+0.042) and for the slow delta and theta rhythms.
- **Nothing became clearly less alike.** A few, the alpha and beta rhythms, went down a tiny bit, but not clearly.
- **Age difference didn't matter.** Babies closer in age were not more alike than babies further apart in age.
- **Time between recordings didn't matter.**
  - A baby recorded again after only **4 days** (baby 64) was about as self-similar (0.6491) as the group average (0.6357).
  - A baby recorded after **41.9 days** (baby 69) was also about average (0.6322).
  - Across all babies, the correlation with the time gap was basically zero (ρ = 0.09).

---

## Figure 6: change between the two ages

- **Panel A.** For each measurement, how much more alike babies became from 3 to 6 months. Dots to the right of the dashed line mean "more alike at 6 months". **Green** dots are clear increases and **grey** dots are not clear.
- **Panel B.** Each dot is one baby: how much it resembled itself three months later, against how many days passed between its two recordings. The line is nearly flat, so a longer gap did not make babies less like themselves.

---

## Result 6: what makes the numbers go up and down

**What we asked.** Every value we measure wiggles. Why? We split the wiggle into three sources:

| Source | Meaning | Share of the wiggle |
|---|---|---|
| **Baby (trait)** | Some babies are just always higher or lower | **5.2%** |
| **Session** | The same baby differs between its 3-month and 6-month recordings | **23.8%** |
| **Piece (state)** | It changes from one 2.56-second piece to the next | **71.0%** |

**What this means.** Most of the wiggle is moment-to-moment change, and very little is "this is just how this baby is".
- The baby part was largest for F06, how central each electrode is (14.4%).
- The fast beta rhythm was an exception: most of its wiggle came from the session (60.1%).

## Figure 7: the same thing as bars

**What it shows.** Each bar is one measurement, split into the three colours: baby, session and piece. The piece part is almost always the biggest.

**The numbers in brackets** show how many of the models worked out. Some calculations did not finish properly and were left out.

---

## Result 7: the twins

**Who they are.** One pair of babies are twins.

**Were they extra alike? Mostly no:**
- For string thickness, they ranked at the **12.9th** percentile (3 months) and the **26.9th** percentile (6 months) of all 171 pairs. That is lower than most pairs, not higher.
- Only for two measurements, and only at 6 months, were they in the top 5%.

With just one pair of twins, this is a description, not proof.

---

## Result 8: did our choices change the answer? (robustness)

**What we did.** We redid the analysis eight different ways, for example:
- using only 6 pieces instead of 12
- leaving the twins out
- using a different way to pick strings
- using a different reference point for the signals

**The main story stayed the same:** babies are very alike, and personal patterns are tiny.

**The one exception.** Sensors that sit next to each other can "hear" the same brain signal at the same instant, like two microphones near one loud speaker. That makes them look connected even when they aren't. When we used a measure that ignores this instant echo:
- The **only** significant personal result (theta, F21) turned **negative**: from 0.0105 to −0.0090.
- The guessing accuracy dropped from **13.2% to 0%**.
- So that small personal signal was probably the echo, not a real fingerprint.

---

## The whole story in four sentences

1. **Babies share a plan.** All babies' brain networks share a common plan, especially for nearby connections.
2. **Consistent within one nap.** During one nap, each baby is a little bit consistent with itself.
3. **The fingerprint fades.** Three months later, that personal pattern is almost gone: you can't reliably tell babies apart.
4. **Mostly moment-to-moment change.** Most of what changes in a baby's brain network is moment-to-moment variation, not a fixed personal trait, and babies become more alike as they grow from 3 to 6 months.
