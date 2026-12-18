# The Incremental Value of Treatment Effect Targeting in Online Advertising under Capacity Constraints

**Ruoyang Li · STAT 256 · Recording script**

Slides 1–22 contain about 2,580 spoken words. At 120 words per minute, allow about 23 minutes including pauses and slide changes. Skip the italicized speaker cues when recording. Slides 23–25 are for questions and references.

## 1. Opening

**00:00–00:40**

Hello, I'm Ruoyang Li. Suppose an advertiser can reach only a fraction of its potential customers. Its current model is very good at predicting who will visit the website. Is there a reason to replace it with a model that estimates causal effects?

I studied that question using Criteo's randomized advertising experiments. I'll show why the answer depends on how many people the advertiser can include in the campaign.

*Speaker cue — Open with the budget question. Pause before introducing the experiment.*

## 2. Who should get the available advertising slots?

**00:40–01:45**

Imagine a list of one hundred thousand people and permission to include twenty thousand of them in an advertising campaign. We could draw names at random. We could use a model to find people who are most likely to visit. Or we could ask whose decision to visit is most likely to change because of the campaign.

I want to know how many additional people would visit if we changed which names went on the list while keeping its size fixed.

I'll first introduce the experiment. Then I'll explain how to evaluate a policy that the advertiser never actually ran. Finally, I'll compare the policies at twenty percent coverage and see what changes when we cut the number of slots in half.

*Speaker cue — State the population size and the number of slots. Keep the denominator at 100,000 candidates throughout.*

## 3. Part I. The experiment

**01:45–02:00**

Before looking at the data, let's consider a small example. It will give us two different ways to define a good customer for a campaign.

*Speaker cue — Use this slide as a brief transition.*

## 4. A likely visitor may need little encouragement

**02:00–03:20**

Suppose there are two groups, each with a thousand people, and we can include only one group. These are hypothetical numbers.

Start with the column labeled with eligibility. In group A, thirty-two percent would visit. In group B, only twelve percent would visit. If I want the largest number of visits among the people I select, group A looks like the clear choice.

Now look one column to the left. Three hundred people in group A would have visited anyway. Including A changes the count from three hundred to three hundred and twenty. That gives us twenty additional visitors.

For group B, the count changes from fifty to a hundred and twenty. That's seventy additional visitors. We gain fifty more people by selecting the group that looked less promising under the first criterion. The challenge with real data is that we never observe both outcomes for the same person.

*Speaker cue — Introduce this as a hypothetical example. Compare the treated probabilities first, then the differences between the two columns.*

## 5. What Criteo randomized

**03:20–04:35**

The Criteo data come from several randomized advertising experiments. Together they contain almost fourteen million records. I'll distinguish two events that are easy to confuse.

The first is assignment. If a user is eligible, Criteo can bid to show that advertiser's ad. Users assigned to control are excluded. The second event is delivery. Even if the platform can bid, an opportunity has to occur, and the platform has to win the auction.

Only about three point six percent of eligible users in my test sample actually saw an ad. That means dropping eligible users who never saw one would change the comparison substantially.

I keep users in their assigned groups. My primary outcome is whether they visited within two weeks. I also look at conversions, and I use only the twelve baseline features to decide whom to select.

*Speaker cue — Point to T and D. Explain why auction eligibility and seeing an ad are separate events.*

## 6. The unadjusted intention-to-treat comparison

**04:35–05:40**

Here's the starting point for the causal analysis. In the test sample, about three point eight percent of control users visited the site. The rate was about four point nine percent among eligible users. Subtracting the two gives a difference of about one percentage point.

This is the intention-to-treat comparison. It includes whatever happens between becoming eligible and actually seeing an ad. That matches the action available to the platform when it makes the list.

The conversion difference is much smaller, about a tenth of a percentage point. This is one reason I focus on visits first.

These averages tell us what happened across the two arms. But to allocate a limited number of slots, we need to know how the effect varies across users.

*Speaker cue — Start with the visit rate. Read “pp” as “percentage points” to distinguish the absolute change from a relative change.*

## 7. Identification in the pooled release

**05:40–06:50**

I use Y of one for the visit outcome under eligibility and Y of zero for the outcome under exclusion. For users with the same observed characteristics, the average difference between those outcomes is the conditional average treatment effect, or CATE.

To identify this effect, I assume comparable potential outcomes across assignments after conditioning on the features. We also need users in both arms, a well-defined intervention, and no interference between users.

Why discuss these assumptions if the experiments were randomized? The public file combines multiple campaigns, and I can't see their identifiers. The largest standardized feature difference is about five hundredths of a standard deviation. That's small, but some differences repeat across the splits. I'll return to how much they matter when I compare the raw and adjusted estimates.

*Speaker cue — State the conditional average treatment effect and distinguish the original experiments from the pooled dataset.*

## 8. Part II. Targeting rules

**06:50–07:10**

We now have a treatment the advertiser can control and an outcome we can measure. The next step is to turn an estimated effect into a decision and evaluate that decision on fresh users.

*Speaker cue — Move from the identification assumptions to evaluating new policies with historical experimental data.*

## 9. Two rankings

**07:10–08:15**

The first score estimates the probability of a visit under eligibility. This is the quantity that favored group A in the opening example. A response model sorts users by that probability and fills the available slots from the top of the list.

The second score subtracts an estimate of what would happen under exclusion. Under our assumptions, that difference represents the incremental probability of a visit. This is the quantity that favored group B.

If all slots have the same cost, the ranking argument is simple. Whenever somebody outside the list has a higher true effect than somebody inside, swapping them increases expected visits. We don't know those true effects, so the empirical question is whether the estimated ranking makes better swaps.

*Speaker cue — Point to m1, then bring in m0. Refer back to groups A and B.*

## 10. Three models

**08:15–09:30**

I compared three ways to learn that second score.

The T-learner trains two boosted tree models. One predicts visits among eligible users and the other predicts visits among controls. I subtract the probabilities. I also reuse the first model as the response benchmark, so the comparison tells us what we gain from adding the control prediction.

The causal forest looks for splits that separate users with different treatment effects. It uses different observations to choose the splits and to estimate effects within the resulting groups. This is called honesty.

TARNet is a neural network. Both arms share the first layers, and then each arm has its own output. Each training user contributes a loss only to the output for their assigned arm. Once the model is trained, I can compute both outputs for a new user and take their difference.

*Speaker cue — Explain separate models, causal splits, and shared representations in turn. Skip the hyperparameters.*

## 11. Validation and test samples

**09:30–10:35**

I randomly shuffled the full release and split it into three samples. Sixty percent went to training. I used twenty percent for model selection and reserved the final twenty percent for evaluation.

There are two different uses of twenty percent here. One describes how I split the data. The other is a business constraint, the fraction of people we are allowed to include within a given sample.

At that quota, TARNet had the highest estimated gain on validation, about seven hundred and five extra visitors per hundred thousand candidates. I therefore kept TARNet as the focal model for every test comparison, even when another model had a higher test estimate.

Let me explain how I calculated these gains from a historical experiment.

*Speaker cue — Explain how the model was chosen before inspecting test results. Distinguish the 60/20/20 data split from the targeting quota.*

## 12. The AIPW evaluation score

**10:35–11:55**

Imagine sorting the test users and marking the top fifth. The ranking uses only their baseline features. When I uncover the historical assignments, there are both eligible and control users inside that group. Their observed outcomes let me check whether the group actually benefited.

The equation gives a way to combine predictions with that experimental evidence. Start on the left with the difference between the two predicted visit probabilities. For someone in the eligible arm, add the difference between their actual and predicted outcomes, weighted by the inverse of the eligibility probability. For a control user, subtract the corresponding weighted residual.

The public release has an eligibility share of about eighty-five percent. That means each control observation represents more people. I also fit a model for this probability as a sensitivity check.

Every ranking is evaluated using the same score. A model can't win simply by predicting a larger effect for its own favorite users.

*Speaker cue — Explain the formula in three parts — the predicted difference, the treated residual, and the control residual. Use words instead of reading each symbol.*

## 13. Paired policy evaluation

**11:55–13:05**

To get a policy value, multiply each person's evaluation score by an indicator that the policy selects them. Add those contributions and divide by the number of candidates, including the ones we leave out. Multiplying by a hundred thousand gives an interpretable population count.

For a random allocation, I use each person's chance of being selected. That averages over the possible random lists.

Now look at the second equation. Suppose two policies both select me. My contribution is identical, so it cancels. If neither selects me, I contribute zero to both. Only users chosen by exactly one rule can change the comparison.

This also explains why I calculate uncertainty from paired differences. The two estimates share the same people, and treating them as independent would lose that information.

*Speaker cue — Emphasize that the denominator includes all candidates. Point to A minus B to introduce the later comparison of selected users.*

## 14. Part III. Results

**13:05–13:25**

Let's open the test sample. I'll first check whether the scores separate groups with different effects. Then I'll ask whether the separation is valuable enough to improve on the existing response model.

*Speaker cue — Introduce the held-out test sample. The remaining results come from this sample.*

## 15. Visit lift by score decile

**13:25–14:30**

I sorted the test users by their TARNet score and divided them into ten equally sized groups. The users with the highest predicted effects are on the left. The height of each point is the adjusted effect estimated from their held-out outcomes.

The first group stands out. Eligibility increases its estimated visit rate by about five point eight percentage points. For the next group the estimate is only three quarters of a point. Farther to the right, the effects are small, and the groups don't line up perfectly.

So the model can identify a particularly responsive group. But we still need to ask whether a conventional prediction model would have found many of those same people. That's what the next table tests.

*Speaker cue — Point to the first two dots on the left and explain that they are test-set estimates.*

## 16. The primary comparison at 20% coverage

**14:30–15:45**

This is the primary result. Each policy has exactly the same capacity. The gain column measures additional visitors per hundred thousand candidates compared with excluding everyone.

Start at the bottom. TARNet gives about six hundred and fifty-four additional visitors. Now go to the first row. A random allocation gives about a hundred and forty-five. The difference is roughly five hundred and eight. That sounds like a strong case for targeting.

But suppose the advertiser already ranks users by predicted visits. That rule gets about six hundred and fifty-one. The extra gain from switching to TARNet is only two and a half visitors. The paired interval runs from a loss of about twenty-two to a gain of twenty-seven.

The forest actually has the highest point estimate here. Its difference from TARNet is also uncertain. I would be reluctant to claim a particular model architecture won this comparison.

*Speaker cue — Start with the bottom row, then compare it with the first two. Explain why the gains of 508 and 2.5 use different benchmarks.*

## 17. The coverage curve

**15:45–16:50**

The horizontal axis now varies the share of users we can include. The vertical axis measures cumulative extra visitors, always for the same population of a hundred thousand candidates.

The dotted line is random allocation. Doubling the quota doubles its expected gain. Look at how differently the two targeted curves behave. The first ten thousand slots under TARNet account for about five hundred and seventy-nine extra visitors. The next ten thousand add about seventy-five. The remaining eighty thousand slots together add only about seventy-three.

At the far right the curves must meet, because everyone is eligible. The interesting part is on the left, where we have to leave most users out. Let's look more closely at the gap between the two targeted curves.

*Speaker cue — Trace the teal curve from 10% to 20% and then to 100%. The vertical axis shows cumulative additional visitors.*

## 18. The difference across quotas

**16:50–18:00**

Here I've subtracted the response policy from TARNet at each quota. A point above zero favors TARNet. The vertical bars give ninety-five percent intervals for each comparison.

At twenty percent we see the small difference from the table. Move one point to the left, to ten percent. The gap increases to about seventy-nine additional visitors per hundred thousand candidates. The interval runs from about fifty to a hundred and eight. At five percent the gap is larger still.

I examined several quotas, so these are exploratory comparisons. The intervals apply individually to each point. I wouldn't pick the biggest difference after looking at the plot and call it a confirmed optimum.

What I can do is go back to the two lists and examine which users are responsible for that change.

*Speaker cue — Point out the zero line and the intervals at 10% and 20%. Describe this comparison as exploratory.*

## 19. The users who change places

**18:00–19:25**

Remember that users on both lists cancel. At ten percent coverage, almost a hundred and ninety thousand test users are on both lists. Each rule also selects just under ninety thousand people whom the other rule leaves out.

Look at the first two rows. Among people chosen only by the response model, almost thirty-two percent of controls visited anyway. Among people chosen only by TARNet, the control visit rate is about five percent.

Now move to the last column. The TARNet-only group has an estimated lift of three point three percentage points. The response-only group has less than one point. That difference, weighted by the share of users exchanged, accounts for the seventy-nine extra visitors.

At twenty percent, the policies actually exchange more people. But the two groups now have almost the same average effect. That's why the advantage largely disappears. This is a description of the fitted lists, and it can't tell us why any particular person responded.

*Speaker cue — Explain why users selected by both policies cancel out. Compare the effects in the top two rows, then use the bottom two rows for context.*

## 20. Sensitivity to covariate adjustment

**19:25–20:40**

I want to return to the balance issue, because it affects how much confidence we should place in the numbers.

In the first row, giving everyone eligibility implies roughly a thousand and forty-one extra visitors using the raw difference in means. After outcome adjustment, the estimate is closer to seven hundred and twenty-seven. That's a large change. A classifier predicting eligibility from the baseline features performed only slightly better than chance, but even small imbalances can matter when those features predict visits.

In the last column I replace the common eligibility probability with a fitted one. The comparison at twenty percent changes from two and a half visitors to about two. At ten percent it changes from seventy-nine to seventy-eight.

The adjusted comparisons are fairly stable. The absolute gain is more sensitive, and the missing campaign identifiers prevent a complete explanation of that discrepancy.

*Speaker cue — Distinguish the absolute gain at full coverage from the difference between policies. Weak predictability of assignment alone cannot establish randomization.*

## 21. Conversion as a secondary outcome

**20:40–21:45**

So far I've measured success in visits. An advertiser might reasonably ask whether these users also convert.

I kept the same lists and evaluated a different outcome. At twenty percent, both targeted policies produce about eighty-four additional converters per hundred thousand candidates. Their estimated difference is less than one converter in absolute value, and the interval includes zero.

At ten percent, TARNet has an estimated advantage of about six and a half converters. This is a secondary result from a ranking designed for visits. I would want a new experiment powered for conversions before drawing a strong business conclusion.

The file also lacks auction costs and order values. Without those quantities I can't turn the visitor or conversion estimates into a reliable profit figure.

*Speaker cue — Explain that purchases did not affect the ranking. A visit gain does not establish a profit gain.*

## 22. Conclusion

**21:45–23:00**

Let me return to the advertiser's original decision. Should we replace a model that predicts visits with one that predicts the effect of advertising?

At twenty percent coverage, I found a large gain over random allocation. But a response model already captures most of it. The data give little reason to replace that model just to improve visits at this quota.

At ten percent, the users chosen by only one rule have quite different estimated effects. That's where I would run a follow-up experiment. I would randomly split candidates between the two policies, let each select ten percent of its own users, and compare visits across everyone assigned to each policy. I would also collect spending and revenue.

The practical lesson is to compare policies at the capacity the advertiser actually faces, against the rule it already uses. Thank you.

*Speaker cue — Return to the opening question and say whether the evidence supports replacing the existing model. Stop recording after “Thank you.” Reserve the last three slides for questions.*

## 23. Backup. Double robustness

**Q&A only**

Take the conditional expectation of the score with the fitted models held fixed. The residual in each arm has expectation equal to the true conditional mean minus its prediction. Collecting terms gives this product. A correct propensity makes the first factor zero. If both conditional means are correct, the term in braces is zero. That is the double robustness property. Neither condition resolves a failure of exchangeability in the underlying data.

*Speaker cue — For questions about double robustness, point to the product term and explain why the models cannot resolve unmeasured confounding.*

## 24. Backup. Paired bootstrap

**Q&A only**

I drew the test users with replacement four hundred and ninety-nine times. For each draw I re-ranked those same users using the frozen scores from both policies, then filled the quotas again. This allows the cutoff to change while preserving the dependence between the two policies. The bootstrap intervals are close to the normal intervals at both quotas. They don't include the variability from fitting new models or any shared shocks within an advertiser's campaign.

*Speaker cue — For questions about the bootstrap, emphasize that each draw selects users again while keeping the fitted models fixed.*

## 25. Selected references and public data

**Q&A only**

The Criteo paper describes the randomized experiments and the public release. I used its real visit outcomes. The method references cover the two-model approach, causal forests, TARNet, and doubly robust policy evaluation. The archive link leads to the public data used for this project.

*Speaker cue — Keep this slide for reference. The titles and data links are clickable, so there is no need to read each entry aloud.*
