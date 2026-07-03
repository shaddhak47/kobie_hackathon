# Methodology

## 1. Problem Framing

The challenge asks for a dynamic loyalty intelligence system, not a one-time segmentation table. We designed the solution around three questions a loyalty manager would ask:

- Who is this member behaviorally?
- How are they acting right now?
- Where are they likely to move in the next 30 days?

This led to a two-layer design. Behavioral segments represent durable archetypes. Loyalty-native states represent the current posture and can shift more frequently. Transition prediction forecasts the next segment assignment.

## 2. Data and Temporal Setup

The available feature matrix contains monthly member snapshots from January 2025 through November 2025. The raw files contain member profiles, transactions, and engagement events. The final pipeline accepts raw files and an arbitrary `observation_date`, then builds features only from records on or before that date.

All validation was temporal. We avoided random train/test splits because random splitting would leak future-like member behavior into the training set. Model selection used walk-forward validation and a last-month simulation that mirrors the hidden evaluation setup.

## 3. Feature Engineering

Features were built to capture loyalty behavior beyond static RFM:

- Spend and transaction behavior: recent spend, spend velocity, spend slope, spend acceleration, return rate, coupon use.
- Engagement behavior: app opens, reward browsing, balance checks, email clicks, push opens, push dismissals.
- Reward behavior: redemptions, points earned, points burn rate, redemption browse ratio.
- Service friction: support contacts, unresolved support, escalated support, support resolution rate.
- Temporal risk: days since last transaction, days since last event, lapse score.
- Member profile context: cardholder, PLCC, opt-ins, enrollment age, region, acquisition channel, tier.

Campaign and seasonal effects are handled behaviorally rather than as external labels. We do not use outside holiday calendars or campaign metadata as external data. Instead, campaign and season changes enter the model through observable member responses: email opens/clicks, push opens/dismissals, reward browsing, redemption spikes, spend velocity, and recent segment movement. This keeps the pipeline compliant with the no-external-data rule while still allowing December/holiday or promotion-period behavior to affect assignments and transitions.

The feature audit mapped most engineered features back to raw sources. Out of 63 reviewed engineered features, 56 were directly or ratio-supported by raw fields, 6 were derived temporal features, and 1 required review (`lapse_score`). Spot checks showed strong alignment for event count and days-since features. `spend_l30` and `points_earned_l90` had lower exact match rates, likely because of return handling and definition differences, so they are documented as formula-sensitive rather than hidden assumptions.

## 4. Clustering Methodology

Behavioral segmentation uses scaled numeric behavioral features, log transforms for right-skewed non-negative variables, PCA retaining 85% variance, and KMeans. We selected `K=7` because it balanced statistical separation with business usability. Very small or duplicate-treatment segments were considered undesirable even when mathematically separable.

We compared PCA and no-PCA clustering:

| Configuration | Silhouette | Davies-Bouldin | Retention | ARI | Decision |
|---|---:|---:|---:|---:|---|
| KMeans + PCA 85% | 0.1020 | 2.0735 | 0.4900 | 0.2060 | Kept |
| KMeans without PCA | 0.0785 | 2.3900 | 0.5048 | 0.2254 | Rejected as noisier |

No-PCA was easier to explain directly, but PCA improved compactness and separation. Interpretability is recovered through original-feature segment profiles, not by interpreting PCA components directly.

HDBSCAN was considered as an alternative because it can identify low-density members. We rejected it for production because the low-density members in this problem are often business-important groups, such as win-back, lapse-risk, or irregular reward users. Treating them as noise would conflict with the activation objective.

## 5. State Mapping Logic

The supplied `loyalty_state` remains the source of truth. We added a flexible evidence layer rather than relabeling members. For each snapshot, numeric features are converted into snapshot-relative percentiles. Evidence rules then explain how strongly observed behavior supports the provided state.

Examples:

- Brand Advocate: high referrals, social sharing, advocacy, and healthy engagement.
- Lapse Risk: high lapse score, long time since transaction/event, negative spend or app trend.
- Redemption Hunter: high redemptions, reward browsing, points burn, coupon use.
- Program Skeptic: low communication receptivity, high push dismissals, low response rates.
- Plateau Cruiser: moderate stable behavior without strong risk or acceleration signals.

The output `state_confidence` is an evidence-strength signal, not a replacement label. Weak evidence is retained as a QA and manager-trust signal.

## 6. Transition Model Development Journey

The initial transition work predicted next loyalty state. This produced useful methodological evidence, but the final scoring requirement is next segment. We therefore separated the legacy state-transition model from the production `transition_predictions.csv` output.

The development path was:

1. Early stratified row sampling with XGBoost produced mean macro F1 around 0.3745 for next-state modeling.
2. Member-based sampling with 35,000 members produced lower macro F1 around 0.2921, revealing that sampling strategy mattered.
3. Larger 100,000-member vectorized sampling improved but remained around 0.3180.
4. Target encoding was tested and did not materially improve the result, with mean macro F1 around 0.3170.
5. SMOTE was tested for class imbalance. It balanced class counts synthetically but hurt macro F1, dropping to 0.2693, so it was rejected.
6. Sampling was changed from complete-history-only members to include partial-history members. This was important because new and win-back style members naturally lack full history; excluding them biased the model away from business-critical cases.
7. The final transition framing used last-month next-segment validation, not random splits.

For next-segment prediction, the validation benchmark was:

| Model | Accuracy | Macro F1 | Weighted F1 | Decision |
|---|---:|---:|---:|---|
| Markov segment transition | ~0.494-0.497 | ~0.334 | ~0.437 | Baseline |
| Supervised HGB | ~0.505-0.512 | ~0.434-0.437 | ~0.502-0.507 | Strong challenger |
| XGBoost drop negative-importance features | ~0.513 | ~0.441 | ~0.507 | Best challenger; use only when saved as a segment-transition artifact |

The Markov baseline predicts movement from historical segment-to-segment rates. The supervised model improves by learning individual movement signals, including segment membership probabilities, spend trend, push dismissals, app trend, engagement momentum, previous segment, and months in current segment.

We also tested blends between supervised probabilities and Markov priors. Blending sometimes improved raw accuracy but reduced macro F1, so the final selection favors supervised probabilities only when the artifact is trained directly on next-segment targets. The legacy next-state XGBoost artifact is not used for the required next-segment output.

## 7. Class Imbalance Handling

The transition problem is imbalanced because many members remain in large stable segments. We tested:

- Class-balanced sample weights: retained.
- SMOTE oversampling: rejected due to lower validation macro F1.
- Prior adjustment: rejected because it reduced macro F1 in challenger tests.
- Macro F1 as the model-selection metric: retained to avoid optimizing only for majority segments.

This is why the final model does not use SMOTE despite imbalance.

## 8. Interpretability and Manager Trust

The solution gives managers several levels of explanation:

- Segment profiles: top distinguishing features, size, PLCC/cardholder mix, common states.
- State evidence: short human-readable reasons for each state assignment.
- Segment-state matrix: shows how durable segments interact with current behavior states.
- Transition matrix: shows likely segment movement patterns.
- Confidence deciles: shows whether high-confidence predictions are more reliable.
- Member journeys: shows anonymized member movement over time.
- Decision recommendations: ranks segment-state cells by priority, trust, action, caution, and success metric.
- Permutation importance: identifies global transition drivers without adding SHAP runtime risk.

For leadership, the important output is not just a label. It is a recommendation with trust context: what to do, why to do it, how confident the model is, and what caution to apply.

## 9. Research Support

XGBoost and temporal customer features are well-supported in churn and customer behavior modeling. Public benchmarks do not exist for this exact private loyalty next-segment task, so we benchmark against reproducible internal baselines rather than claiming a universal industry threshold.

Relevant references:

- Chen and Guestrin, 2016. XGBoost: A Scalable Tree Boosting System.
- Lundberg and Lee, 2017. A Unified Approach to Interpreting Model Predictions.
- Customer churn literature using temporal behavioral features supports supervised transition modeling over static rules.

## 10. Limitations and Failure Modes

- The hidden evaluation will assign future segments using our own clustering pipeline. Stability matters as much as point prediction accuracy.
- Some raw-to-feature formulas, especially spend and points with returns/clawbacks, can differ from teammate feature definitions. We documented these in the data-quality audit.
- Soft KMeans confidence can be low for boundary members. This is treated as uncertainty, not an error.
- Raw mode reconstructs features from available raw files and recent history. It is designed for submission compliance and temporal correctness.
- Seasonal and campaign effects are inferred from observed behavior, not named campaign calendars. A sudden campaign response will be reflected through engagement, redemption, spend, and recent transition features, but the model will not know the campaign's business name.
- SHAP was considered but not required in pipeline runtime because dependency and runtime risk outweighed incremental interpretability benefit. Permutation importance and business artifacts are used instead.

## 11. Final Decision

The final pipeline uses KMeans + PCA for behavioral segments, a flexible evidence layer for loyalty-native state interpretability, and supervised next-segment prediction only when a valid segment-transition artifact is present. The system falls back to Markov segment transitions if the supervised segment model is unavailable, so it remains executable, internally consistent, and reproducible on a clean machine.
