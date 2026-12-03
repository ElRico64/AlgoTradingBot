# sportsedge — Methodology

This document specifies every statistical component, the equations behind it,
and how the components combine into a published pick. Each section names the
code that implements it.

---

## 1. Problem statement

For a game *g*, we want a **calibrated** probability for each betting outcome
(moneyline, spread, total). We publish a pick only when that probability is at
least **70%**, when we are confident in the probability itself, and (by
default) when the bet has positive expected value at the price offered.

"Calibrated" means that across all forecasts of *p*, the event happens a
fraction *p* of the time. Calibration is measured out-of-sample (§8). It is
never assumed.

---

## 2. Dynamic team strength: Kalman state-space model (`models/kalman.py`)

State vector: **x**<sub>t</sub> = [h, θ<sub>1</sub>, …, θ<sub>n</sub>]. Here *h* is
home advantage and θ<sub>i</sub> is team *i*'s strength in margin units
(points, goals or runs).

**Transition** (random walk, scaled by elapsed calendar time Δ):

  θ<sub>t+Δ</sub> = θ<sub>t</sub> + w,  w ~ N(0, q²Δ I)

**Season break** (gap ≥ `offseason_days`): the ratings regress toward the mean,
and the regression inflates the covariance:

  θ ← ρθ,  P ← ρ²P + (1−ρ²)τ²I

**Observation** for a game between home team *i* and away team *j*:

  y = H**x** + ε,  H = [𝟙<sub>not neutral</sub>, +e<sub>i</sub>, −e<sub>j</sub>],  ε ~ N(0, σ²)

**Update** (standard Kalman recursions, with a Huber-clipped innovation for
robustness to blowouts):

  S = HPHᵀ + σ²,  K = PHᵀ/S,  **x** ← **x** + K·clip(y − H**x**, ±c√S),  P ← P − KSKᵀ

**Posterior predictive** win probability for a Gaussian margin:

  P(home wins) = Φ( H**x̂** / √(σ² + HPHᵀ) )

The HPHᵀ term is *epistemic* uncertainty: how unsure the model is about the
strengths themselves. It is large early in a season or for teams with little
data, and it feeds the credible band in §7.

**Hyperparameter estimation.** σ and q are estimated by maximising the
prediction-error decomposition of the likelihood:

  log L(σ, q) = Σ<sub>t</sub> −½ [ log(2πS<sub>t</sub>) + v<sub>t</sub>²/S<sub>t</sub> ]

This is run with `sportsedge train --tune`. A second filter with
H = [1, +e<sub>i</sub>, +e<sub>j</sub>] models game **totals**.

---

## 3. Margin-of-victory Elo (`models/elo.py`)

This is a deliberately different ensemble member:

  R ← R + K·M·(s − E),  E = 1/(1 + 10<sup>−(ΔR + HFA)/400</sup>)

It uses the autocorrelation-corrected MOV multiplier
M = ln(|mov|+1)·2.2/(0.001·ΔR<sub>winner</sub> + 2.2), with regression to the
mean between seasons. The stacker (§6) decides how much weight Elo earns. In
backtests the weight is often near zero, and that is useful information too.

---

## 4. Score models for NHL and MLB (`models/count_models.py`, `models/distributions.py`)

  log λ<sub>home</sub> = μ + h + att<sub>home</sub> + def<sub>away</sub> + park<sub>venue</sub>
  log λ<sub>away</sub> = μ + att<sub>away</sub> + def<sub>home</sub> + park<sub>venue</sub>

* **NHL:** goals ~ Poisson(λ), with the **Dixon–Coles** low-score correction
  τ(x, y; λ, μ, ρ) applied to the cells (0,0), (0,1), (1,0) and (1,1). ρ is
  estimated by profile likelihood.
* **MLB:** runs ~ **negative binomial** NB2(λ, r) to capture overdispersion.
  r is estimated by weighted method of moments:
  r̂ = Σwλ² / Σw[(y−λ)² − λ].
* **Estimation:** the MAP estimate under Gaussian (ridge) priors, with
  Dixon–Coles time-decay weights w = e<sup>−ξ·age</sup>. It is solved by
  Fisher scoring (IRLS):
  β ← β + (XᵀWX + Λ)⁻¹[Xᵀw(y−λ)·r/(r+λ) − Λβ].
* **Park effects** are *estimated* with a tight prior rather than hard-coded.
* **Hierarchical prior by empirical Bayes:** the prior sd τ of the team
  effects is not hand-set. It is re-estimated by EM:
  τ² = mean(β̂² + diag Cov β̂). A prior that is too loose under-shrinks and
  makes extreme matchups overconfident. In backtests this was a measurable
  source of miscalibration on puck lines, and the EM step removed it.
* **Uncertainty:** a Laplace approximation, Cov(β) ≈ (XᵀWX + Λ)⁻¹. From it
  we draw (log λ<sub>h</sub>, log λ<sub>a</sub>) jointly.
* **Regulation ties** go to OT or extra innings. The home team wins that
  period with probability 0.5 + edge + ½(λ<sub>h</sub>−λ<sub>a</sub>)/(λ<sub>h</sub>+λ<sub>a</sub>),
  by one goal or run. That is what makes puck lines, run lines and totals
  settle correctly.

**NFL/NBA final margins** use a Normal distribution discretised to integers.
For the NFL it is re-weighted at key numbers (3, 7, 10, 6, 4, 14), because
roughly 15% of NFL games land on exactly 3. The weights are configurable and
should be estimated from historical margins. Regulation ties are resolved
through OT.

---

## 5. Situational and news adjustments

**Situational** (`models/situational.py`) covers rest differential,
back-to-backs, travel distance (haversine), time-zone shifts, altitude, MLB
starting pitchers, NHL starting goalies, and weather. Pitcher and goalie
quality are shrunk by empirical Bayes:

  x̂ = (n·x<sub>obs</sub> + k·x<sub>league</sub>)/(n + k)

where k is the stabilisation sample (about 80 IP for FIP, about 2000 shots for
save %).

**News** (`news/`) enters as a **mixture model**. Each uncertain player *j*
plays with probability q<sub>j</sub>:

  P(win) = Σ<sub>scenarios s</sub> P(s)·P(win | s),
  q = 1 − r·(1 − q<sub>status</sub>),  r = reliability·e<sup>−max(0, age−24h)/96h</sup>

* q<sub>status</sub> comes from league priors (for example, NFL "questionable"
  ≈ 0.70 and NBA "questionable" ≈ 0.50).
* The player's value is itself uncertain: impact ~ N(μ, sd²), truncated at 0.
  It comes from a user-supplied table (RAPM, EPM, WAR, QB EPA and so on), from
  role defaults, or from the LLM's importance tier.
* The consequence is that a "questionable" star **widens** the probability
  band. That can push a pick below the confidence gate, which is the intended
  behaviour.

**LLM news extraction** (`news/llm.py`, optional) uses Claude structured
outputs to turn messy prose into schema-validated
`{team, player, status, role, importance, reliability}` records. The model
only extracts facts; all of the probability math stays in the transparent
pipeline above.

---

## 5b. Pattern engine: regime detection + residual learning (`models/patterns.py`)

The structural models (§2–§5) encode what we know about sports. The pattern
engine looks for what they miss. It has three parts.

**Regime detection: a sticky hidden Markov model** (`models/regimes.py`).

* **Input.** Each team's standardised surprise z<sub>t</sub> = (margin −
  E[margin]) / sd, from the Kalman model and from the team's point of view.
  Before it updates a team, the surprise is taken net of the opponent's
  expected form (credit attribution).
* **Model.** A 3-state chain {cold, normal, hot} with Gaussian emissions.
* **Fitting.** Pooled Baum–Welch EM with scaled forward–backward recursions,
  plus a **sticky Dirichlet prior** on the transitions (Fox et al., 2011;
  MAP-EM).
* **Why the prior.** Without it, EM on noisy surprises collapsed into a
  memoryless mixture (self-transition ≈ 0.55) whose "form" signal was noise.
  With it, regimes persist (≈ 0.92) and the signal's correlation with the
  next result doubled.
* **Output.** Before each game, the filter gives P(cold/normal/hot) and the
  expected surprise.

**Residual learning in two stages.** Both stages start from the structural
logit, so they only learn corrections.

* **Features (27, all pre-game).** Structural logit and its uncertainty;
  rest and back-to-backs; travel and time zones; regime form and P(hot) −
  P(cold); fast EWMA form; home and road splits; head-to-head EWMA; streaks;
  volatility; season phase; games played; pace; neutral site.
* **Stage 1 (main effects).** Ridge logistic regression with a fixed offset.
* **Stage 2 (interactions).** Histogram gradient-boosted trees
  (`models/boosting.py`): second-order Newton leaves −G/(H+λ) and gain
  G<sub>L</sub>²/(H<sub>L</sub>+λ) + G<sub>R</sub>²/(H<sub>R</sub>+λ) −
  G²/(H+λ), the XGBoost/LightGBM algorithm written in NumPy.
* **Model selection.** The ridge penalty and the number of trees are chosen
  by **expanding-window time-series cross-validation** (3 folds, never
  shuffled).
* **Leak found and fixed.** An earlier version refit stage 1 on the
  validation block and then used that block to stop stage 2 early, so the
  trees always looked useless.

**Earn-your-place gate.** The correction is applied only when the
cross-validated held-out log-loss gain on the league's own history is at
least 0.0015. Otherwise the engine switches itself off. Its forecasts enter
the stacker (§6) as one more component, with a non-negative weight fit on
out-of-sample games only.

**Validation** (`sportsedge validate-patterns`). Synthetic leagues are
simulated with and without *planted* patterns (sticky hot/cold regimes of
±0.35 σ and a no-rest-after-long-travel penalty of 0.3 σ). Each is
backtested walk-forward with the engine on and off. Reported numbers are
out-of-sample log loss (lower is better):

| League | Planted patterns | Engine off | Engine on | Change |
|---|---|---|---|---|
| NBA | none | 0.6223 | 0.6226 | +0.0003 (noise level) |
| NBA | yes | 0.5959 | 0.5960 | +0.0001 (no gain) |
| NHL | none | 0.6639 | 0.6638 | −0.0001 |
| NHL | yes | 0.6555 | 0.6540 | **−0.0015** (finds part of the pattern) |

The values are model-only log loss over about 1,800–2,000 walk-forward games
per row (2 simulated seasons, seed 5). With the market in the blend, every
row is within ±0.0002. The simulated market already knows the truth, so there
is nothing left for the engine to add.

**What these numbers say.** An oracle that knew the planted effects
exactly would improve NBA log loss by about 0.020. Most of that is
unrecoverable: a team's true regime is revealed only slowly and noisily by
its results. With about two seasons of history, the learnable part is small,
at best about 0.001–0.003. The gate keeps the engine from adding noise when
it has nothing to offer. On real data, run
`sportsedge backtest` with the engine on and off (`EngineSettings(use_patterns=...)`)
before relying on it.

---

## 6. Ensemble + market: stacked log-linear pooling (`stats/calibration.py`)

  logit p = b₀ + Σ<sub>k</sub> w<sub>k</sub>·logit p<sub>k</sub> + w<sub>m</sub>·logit p<sub>market</sub>

The weights come from L2-penalised logistic regression fit **only on
out-of-sample (walk-forward) forecasts**. The weights are constrained to be
**non-negative** (Breiman, 1996, "stacked regressions"), and the fit uses a
bounded L-BFGS-B solver.

The constraint is not optional. The components and the market are highly
collinear: Kalman and Elo logits correlate at about 0.95. Without the
constraint, a backtest gave the Kalman model a weight of −0.40, and news
flows through the components, so a star's injury made the *injured* team
more likely to win. With non-negative weights, bad news for a team can only
lower its probability. A test enforces this.

With the constraint in place, this single step:

* learns how much each model deserves,
* learns how much to trust the market, and
* calibrates the result.

The market's no-vig probability comes from **Shin's (1993) method**:

  p<sub>i</sub> = [√(z² + 4(1−z)π<sub>i</sub>²/Π) − z] / (2(1−z)),  Σp<sub>i</sub> = 1

Shin's method corrects the favourite–longshot bias better than proportional
normalisation. With multiple books, the de-vigged probabilities are pooled in
log-odds space, with sharp books (Pinnacle, Circa) weighted up.

Spread and total probabilities are stacked with their own market prices in the
same way. They use **Beta-calibration features** [ln p, −ln(1−p)] instead of a
single logit, so the two tails can be corrected independently. Both choices
came out of backtest diagnostics:

* Without market stacking, the selected 70%+ picks were **overconfident**.
  This is the winner's curse: selecting on model/market disagreement selects
  model error.
* With a single-slope logit stacker, NHL puck-line picks were still
  overconfident in the tail (claimed 74%, hit 62%, z = −2.6). After the
  hierarchical-prior fix (§4) and Beta features, the same backtest gives
  claimed 73.3% against 72.5% hit (z = −0.2).

Platt scaling, Beta calibration (Kull et al., 2017) and isotonic regression
(PAV) are also available.

---

**News and the market.** When a price is available, the blend leans mostly on
the market. Market weights of 0.7–0.9 are typical, because closing lines are
very accurate. Sportsbooks re-price within minutes of major news, and the
board re-pulls odds on every refresh. So a late scratch reaches the forecast
mostly through the moved line; adding the full injury effect on top of a line
that already moved would double-count it. When no price is available, the
news mixture model (§5) drives the forecast directly.

---

## 7. Uncertainty: Monte Carlo over everything (`engine.py`)

For N draws (2000 by default), we sample:

* team strengths from N(**x̂**, P),
* count-model rates from the Laplace posterior, and
* each uncertain player's availability and impact.

Every draw is pushed through every component and then through the stacker.
The 10th–90th percentile of the resulting probabilities is the **80% credible
band**. Its lower end is a second, independent gate.

---

## 8. The pick gate (`picks.py`)

A pick is published only if **all** of these hold:

| # | Condition | Default |
|---|---|---|
| 1 | calibrated probability p ≥ | **0.70** |
| 2 | lower 80% credible bound ≥ | 0.62 |
| 3 | probability produced by an out-of-sample-fitted calibrator | required |
| 4 | edge over no-vig market ≥ and EV > 0 at the offered price | 1.5%, on |
| 5 | price not worse than | −600 |

Condition 4 means at least +1% expected value per unit. Smaller edges sit
inside model noise, and their uncertainty-shrunk Kelly stake is about 0.

**Two published tiers.** The rules above define **Best bets**. The **70%+
picks** tier drops condition 4 (and 5). It covers moneylines and totals only:
run and puck lines at +1.5 are 70%+ almost every night, and their price
already reflects it. Each 70%+ pick carries a *value line*, the worst
American price at which it still has EV ≥ +1%:

  d<sub>min</sub> = (1 + 0.01)/p,  e.g. p = 0.75 → −288

Both tiers are graded separately on the record.

**NBA spreads 70%+** (added November 24, 2026) is a third tier with the same
rules as 70%+ picks, for NBA spreads only. It needs:
* a calibrated, market-checked chance of covering the posted spread of at
  least 70%;
* a confidence band whose lower end is at least 62%;
* a spread calibrator fitted on at least 300 out-of-sample games with posted
  spreads.

NBA spreads are set so each side is close to 50%. A 70% cover call therefore
means the model sees something the line does not, typically a star ruled out
after the line was set, so these picks are rare by design. They have their
own record tab. When none qualifies, the board shows the strongest cover
chance of the day and the reason it falls short.

**Why condition 4 exists.** A 72% favourite at −300 has a break-even of 75%,
so it loses money *even if the 72% is exactly right*. High confidence is
mostly found on heavy favourites, and heavy favourites are priced
accordingly. You can disable the condition with `--no-ev`, but then publish
ROI alongside hit rate.

**Stake sizing** uses fractional Kelly with a parameter-uncertainty shrinkage
(Baker & McHale, 2013):

  f = ¼ · f<sub>Kelly</sub> · e²/(e² + d²s²),  e = pd − 1

Here s is the posterior sd of p. There is also an exact simultaneous-Kelly
optimiser for concurrent bets (`stats/kelly.py`).

---

## 8b. Parlay of the day (`parlays.py`)

The parlay of the day pays at least 2.0x (+100) and is shown with its real
chance of hitting. It is published only when the model sees it as a good bet
at that payout:
* every leg is worth its own price, so the books' margin isn't compounded;
* the whole parlay shows an expected return of at least +2%;
* it has at least a 40% chance, so long shots are excluded.

At most one parlay is published a day: the most likely to hit among those
that pass.

* **Market check on every leg (winner's-curse correction).** Leg
  probabilities are calibrated on average. But choosing the legs where the
  model disagrees most with the market also chooses its errors. In the
  walk-forward check on the simulated leagues, uncorrected parlays claimed
  48.8% and hit 42.1% (497 parlays, 8 runs), which is the books' number.
  Each leg therefore keeps only the share s of its disagreement that held up:

      logit p_leg = logit p_market + s · (logit p_model − logit p_market)

  s is estimated by maximum a posteriori per market type, from every graded
  game the live board priced (model and market probabilities are stored
  with the odds in `data/odds/`). The prior is normal, centred on the
  walk-forward estimate: moneyline 0.44, spread 0.27, total 0.67, each with
  sd 0.25.
* **Independence.** Legs come from different games with no team twice, so
  P(parlay) = Π p_leg. Same-game legs are excluded because their outcomes
  are correlated.
* **Uncertainty.** Each leg's 80% band is moment-matched to a Beta
  distribution. The parlay's band is the 10th/90th percentile of the
  product of Beta draws (4,000 Monte Carlo draws).
* **Search.** Exact enumeration of the 2–4-leg combinations over the 24
  strongest candidate legs. Legs are ranked by log(decimal) / −log(p).
* **Lifecycle.** Only games played that day are used. A parlay is withdrawn
  or reinstated with the news before its first leg starts. Grading: any
  lost leg loses; pushed or void legs drop out and the payout shrinks.

**Out-of-sample check.** The shares were fitted on seed-3 seasons and the
rule was run walk-forward on seeds 7 and 11:

| | Parlays | Claimed | Hit | Books said | Flat ROI |
|---|---|---|---|---|---|
| Without the market check | 497 | 48.8% | 42.1% | 42% | about −7% |
| With the market check | 84 | 45.2% | 48.8% | 40% | +12% |

With the check, the claimed chance is honest. The ROI rests on 84 parlays,
so its uncertainty is roughly ±25 points: not proof of an edge. Frequency is
about one parlay per 20 league-days. The live board draws legs from all
leagues at once, so expect roughly one or two parlays a week, and none on
many days. A parlay that pays 2x+ and hits 70%+ never occurred in 909
simulated betting days.

## 8c. NBA player props (`props/`)

**Data.** Every player's line from ESPN's free game pages, stored in
`data/players/NBA.csv`. Downloads run newest first, within a time budget on
each update, until two seasons are in.

**Model** (`props/model.py`). For player i and stat s (points, rebounds,
assists, threes):

    mu = minutes_hat × rate_is × opponent_s × pace,   X ~ NegBin(mu, phi_s)

* **minutes_hat:** an exponentially weighted average of recent minutes.
* **rate_is:** an empirical-Bayes per-minute rate. The player's weighted stat
  and minutes (half-life 20 games) are combined with 250 pseudo-minutes at
  his position group's league rate: (S + K·prior) / (M + K).
* **opponent_s:** the opponent's allowed rate for that stat, shrunk toward the
  league rate.
* **pace:** both teams' recent scoring and allowing, against the league
  average.
* **phi_s:** maximum likelihood on walk-forward residuals.

Every prediction is made before that game updates the model. P(over) is
recalibrated per stat on those out-of-sample predictions:

* **Full range of lines.** Each game is scored at five lines around the
  player's average (base + k·d, k = −2…2, d = 35% of the base), so the
  calibration also covers the far lines that milestones and alternates use
  ("over 1.5 rebounds"), not only the main line.
* **Map.** A beta calibration (two log terms and an intercept), then an
  isotonic step once there are 15,000+ rows. Recent games weigh more: the
  weight halves every quarter of the record.
* **Honest check.** The map is fitted on the first 80% of games in time
  order and scored on the latest 20% it has not seen. The final map is then
  refitted on everything.
* **Health gate.** A stat is *trusted* only if, on that latest 20%, every
  60%+ bucket with 100+ predictions hit within 3 points of what was said.
  Only trusted stats can be parlay legs. The first run on real games (Nov 6,
  15,357 player-games) trusted rebounds (worst gap 1.5 points). Points,
  assists and threes were paused: early-season games hit 3–5 points below
  the model's 60%+ calls. They return automatically when they hold up.
* **Learning from its own misses (level drift).** The replay showed why. At
  the new season's start the model projected too high: actual ÷ projected
  was 0.90 for points, 0.87 for assists and 0.86 for threes in October 2026,
  against 0.96–1.02 the season before. Rebounds ran 4–8% under all along.
  Players' rates and minutes carried over from last season and the playoffs.

  The model now tracks its own recent error per stat: actual ÷ projected
  over the latest player-games, half-life 750 (about 4 days of games), with
  a prior of 200 games at "no error". Projections are multiplied by it.
  Only games already played update it, so it never sees the game it
  predicts.

  Honest test on the unseen latest 20% (Nov 7, 20,431 player-games;
  60%+ calls, said vs hit):

  | | before | with the correction |
  |---|---|---|
  | points | 76.9% vs 73.4% | 76.1% vs 74.4% |
  | assists | 78.5% vs 74.9% | 78.1% vs 77.5% |
  | threes | 76.4% vs 71.7% | 74.3% vs 72.6% |
  | rebounds | 79.6% vs 78.1% | 79.6% vs 78.4% |

  Log-loss improved on every stat. Half-lives of 400, 750, 1500 and 3000
  were tried; 400 and 750 were within noise of each other, so the steadier
  one was kept. After the change, rebounds, assists and threes pass the
  health gate. Points stay paused: their 90%+ calls hit 84%, mostly
  because a player's minutes can collapse (blowouts, early exits).
* A stat is used only after 2,000 out-of-sample games.

On a simulated league, the raw negative-binomial probabilities were
overconfident: calibration slopes were 0.5–0.85, because the estimated rates
are themselves uncertain. After calibration, every bucket matched within
sampling error.

**Refinements (December 2, 2026).** Both were tested on the latest 20% of
61,230 real player-games, which the model never saw.

1. **Teammates out.** When a regular sits, the others pick up his minutes
   and his share of the team's production:

       mu' = mu × (1 + a_s·f_m) × (1 + b_s·u_s)

   * f_m = (minutes of regulars out) / (minutes of regulars playing), capped
     at 0.6.
   * u_s = the share of the team's expected production of stat s that is
     out.
   * Each absence is weighted by share^6, where share is how often he has
     played lately. A teammate out for weeks is already in the others'
     recent minutes and rates; only fresh absences count. Powers 1, 3, 6 and
     12 were tried, and 6 was best on every stat.
   * a_s and b_s are learned walk-forward by a decayed ridge regression on
     the model's own misses, after each day's predictions. The prior is
     (0.5, 0.5), worth 300 player-games.
   * On real games the minutes term is small (0–0.28) and the usage term
     large (0.9–1.5): teammates of a missing star mostly shoot more rather
     than play much more. Example: with Wembanyama out, each Spur's points
     projection rises about 13%.
   * Live, tonight's injury report gives each teammate's chance of sitting,
     using the league's status probabilities.
2. **Minutes uncertainty.** Blowouts, foul trouble and early exits make the
   low end fatter than a single count distribution allows:

       X | minutes ~ NegBin(mu × r, φ_c),   r ~ quantiles of actual/expected minutes

   * r uses 11 quantiles per expected-minutes bucket (<20, 20–28, 28–34,
     34+), from the training games. For stars, r runs 0.67 to 1.15.
   * φ_c (dispersion given minutes) is fitted by maximum likelihood on the
     mixture.
   * The beta and isotonic calibration sits on top as before.

| holdout | points | rebounds | assists | threes |
|---|---|---|---|---|
| log-loss, main line: before | 0.6864 | 0.6782 | 0.6801 | 0.6200 |
| log-loss, main line: after | 0.6850 | 0.6748 | 0.6785 | 0.6196 |
| log-loss, all lines: before | 0.5269 | 0.5017 | 0.5017 | 0.4576 |
| log-loss, all lines: after | 0.5186 | 0.4984 | 0.4999 | 0.4561 |
| count NLL: before | 3.112 | 2.184 | 1.780 | 1.346 |
| count NLL: after | 3.071 | 2.163 | 1.771 | 1.341 |
| mean abs. error: before | 4.662 | 1.873 | 1.361 | 0.933 |
| mean abs. error: after | 4.646 | 1.869 | 1.359 | 0.931 |
| 60%+ calls, worst gap: before | 7.4 | 0.2 | 0.6 | 0.8 |
| 60%+ calls, worst gap: after | 1.2 | 1.7 | 1.0 | 2.2 |

"All lines" covers the five lines around each player's average, where most
ESPN prices are. Points pass the health gate again: their 90%+ calls had
been hitting 83%.

**Prices.** Prices are never invented.
* **ESPN** (free, no key) lists player props from its sportsbook partner,
  confirmed on a live run: 1,190 props for one game. ESPN's player ids are
  the box scores' ids, so props match players directly.

  Each over/under arrives as two prices with no side label. Which one is the
  over is learned, not assumed:
  * against the model: if the first price is the over, the books' chance for
    the first item correlates positively with the model's P(over) across
    hundreds of props;
  * against results: the first item's chance predicts "stat > line" once the
    games are graded.

  ESPN prices are used only when the evidence is decisive and the two checks
  do not disagree.
* **Milestone ladders are checked.** ESPN can list two "X+" ladders for the
  same player and stat under the same type, with no field telling them
  apart. Seen live: a 12.5-rebound player had "2+ … 8+" (a part-game
  market: 6+ at +186) next to the full game's "6+ … 20+" (6+ at −3800).
  Items are split into ladders where the target stops rising. A ladder is
  kept only if:
  * its chances fall as the target rises;
  * it agrees with that player's full-game over/under (targets below the
    main line likelier than the line's sides, targets above it less
    likely, 10-point tolerance);
  * no other kept ladder prices the same target differently.

  With no full-game over/under to check against, a ladder is not used.
* **Sanity filter.** A leg whose model chance is more than 20 points away
  from the books' no-vig chance is dropped, never bet. Books are rarely that
  wrong on a player prop; a gap that size means a misread or stale price, a
  player not expected to play, or a role change. Example that prompted it:
  "Paul George over 1.5 rebounds + Rudy Gobert over 1.5 rebounds" at 2.53x
  showed as the closest parlay on Nov 6. The raw ESPN items of a few players
  are saved on each run (`data/props/samples/`) so the format can be checked
  by eye.
* Players need 15 games in the data before they can be a leg: with thin
  records the model disagrees with the books out of ignorance. Example: the
  model's first projection for Devin Booker was 20.5 points against a 24.5
  line, built on about 10 of his games.
* The Odds API, with a free key, supplies main lines with consensus no-vig
  probabilities. Alternate lines are optional; they are usually over-only, so
  their price with the margin left in is used as a cautious fair chance.
* Whether ESPN's free API lists props is checked on each update, and a sample
  of the response is saved.
* Without a price source, the board shows projections only.

**Props parlay rule** (as requested): it pays at least 2.0x, has at least a
65% chance, takes players from different games, and no listed player is
out, doubtful or questionable. Each leg's chance is market-checked with a
share learned from every graded prop. Grading uses box scores: a player who
did not play voids his leg.

What to expect: at 2.0x, the books' own prices imply under 50%. A 65%
parlay therefore needs the model to beat the books by a wide margin on
every leg. On lines at a player's usual level, a calibrated model says 65%+
only about 0.5% of the time, so qualifying parlays will be rare and mostly
built from alternate lines.

## 8e. NBA player availability: player values from box scores (`models/player_value.py`)

**The weakness.** Every injured NBA player was priced at the same 0.8 ± 0.8
points. ESPN's injury feed does not give a role, so Nikola Jokić "out" cost
Denver as much as a twelfth man. A questionable star barely widened the band.

**Player values.** A box-score-informed regularised adjusted plus-minus:

    margin_g = a + Σ_i s_gi (m_gi / 48) v_i + e_g,    v_i = z_i'γ + u_i,  u_i ~ N(0, σ²/λ)

* m_gi: minutes played; s = +1 home, −1 away.
* v_i: net points per 48 minutes against an average player.
* z_i: box-score rates per 36 minutes (points, rebounds, assists, steals,
  blocks, turnovers, threes), shrunk toward the league rate.
* γ: learned jointly with u. A player with little data is valued by what his
  box score says such players are worth; a long record of results with and
  without him moves him away from it.
* Games are weighted with a one-year half-life. λ = 30 was chosen on real
  games; 10, 100 and 300 were close behind.

**What an absence costs.** The player's minutes are shared by his teammates
in proportion to theirs:

    cost = S(with him) − S(without him),   S = Σ_i (240 m_i/Σm)/48 · v_i

This is multiplied by the share of the team's recent games he played: a
player missing for weeks is already in the team's rating. A "bench takes his
minutes" variant, (v_i − v_bench)·m_i/48, sounds more realistic. It predicted
worse (log-loss 0.598 vs 0.592) and was not used.

**In the engine.**
* Every past game gets its absence cost from the box scores: the current
  regulars who did not play. Values are refitted every 14 days on earlier
  games only.
* The ratings are left as they are. The cost moves the game's prediction
  only, so the walk-forward record, the stacker and the margin shape all
  learn with it.
* How much of the cost shows up in results is learned from the engine's own
  residuals: c = (Σxe + 50)/(Σx² + 50), a ridge toward 1. On real games it
  settled at 1.36.
* Live, the injury report sets each player's chance of playing. The cost
  times c is his impact in the Monte Carlo mixture: a questionable star now
  widens the band, as intended. Players not in the table carry no cost.
  The table is saved to `data/players/NBA_impacts.csv` on every run.

**Result** (1,585 NBA games, Nov 2025–Nov 2026; stacker fitted on the
earlier 40%, scored on the rest):

| out-of-sample log-loss | before | with absences |
|---|---|---|
| ratings model (Kalman) | 0.6011 | **0.5924** |
| full engine (stacked) | 0.6003 | **0.5918** |
| this season's games with posted odds (248) | 0.5994 | **0.5856** |
| spread cover chance (raw) | 0.7105 | **0.7040** |

The test uses who actually sat. The live injury report knows most of that
before tip-off (out and doubtful players), but not late scratches. The live
gain will be somewhat smaller.

**Honest context.** On this season's 248 graded games the market's own
probabilities still beat the engine:

| | engine | market |
|---|---|---|
| moneyline | 0.592 | 0.568 |
| spread | 0.713 | 0.693 |

The market check learned shares of 0.175 (moneyline) and 0.05 (spread). This
is why 70%+ moneyline picks were well calibrated (said 80.0%, hit 79.7% on
118) yet about break-even in units (−0.3). Absences close about 40% of the
gap. The check gives the engine more say on its own as its new predictions
prove themselves.

## 8f. NHL and NFL player availability (`models/player_value.py`, `models/player_value_nfl.py`)

The same problem existed in hockey and football.
* NHL: every injured skater cost 0.06 goals and every goalie 0.25, whoever
  he was.
* NFL: every injured quarterback cost 4 points, starter or third-stringer,
  and everyone else 0.4.

The fix follows the NBA's (§8e): box scores give each player a value, the
engine learns how much absences move results, and the injury report sets
who plays.

**NHL** (built and tested, then switched off; see the result below).
* *Skaters:* the same regularised plus-minus as the NBA, on time on ice and
  goals. The box-score prior uses goals, assists, shots, +/-, blocks, hits,
  takeaways and giveaways per 60. Five skaters, 60 minutes.
* *Goalies:* goals saved above average per shot, gsaa = sv% − league sv%.
  Save percentage is shrunk toward the league with 2,000 pseudo-shots, as in
  the existing goalie model.
* *Past games:* a game started by someone other than the team's usual
  starter costs (gsaa_usual − gsaa_actual) × shots against per game.
* *Live:* the usual starter's cost is (gsaa_starter − gsaa_backup) × shots
  per game × his share of starts. He is marked as a goalie, so his absence
  raises the opponent's scoring rate.
* NHL box scores (time on ice, goals, shots; goalies' shots and goals
  against) download from ESPN's game pages, two minutes per update.

**NFL.** Seventeen games cannot separate 53 players by plus-minus, so the
model values what box scores measure well.
* *Quarterbacks:* adjusted net yards per dropback,
  (yds + 20·TD − 45·INT − sack yds)/(att + sacks), shrunk toward the league
  rate minus 1.0 with 250 pseudo-dropbacks. A short record is treated as a
  backup's. The cost of the starter being out is
  0.065 pts/yd × [(ANY/A_starter − ANY/A_backup) × dropbacks per game + rush
  yds/game difference]. The backup is the team's next quarterback by recent
  starts, or a replacement-level passer.
* *Running backs and receivers:* production per touch, (yards + 20·TD) /
  (carries + targets), shrunk to the league rate. The replacement gets the
  same touches at 85% of the league's production.
* *Linemen and defenders* do not appear in box scores. They keep the
  position defaults, and the injury table says so (it covers QB, RB, FB, WR
  and TE only). A quarterback who is not his team's starter no longer costs
  4 points.
* NFL box scores (passing, rushing, receiving) download one minute per
  update.

**Learning and gating.**
* The engine learns each sport's scale from its own residuals, as in the
  NBA. The prior is now worth 25 typical games in each sport's units, so
  hockey's small goal costs are not swamped by a fixed prior.
* Player values are used only after 600 NHL or 150 NFL box-score games.
  Until then each league runs as before.
* When box-score coverage grows by half or more, the engine retrains from
  scratch, so the whole history learns the absences.
* A raw game page per update is saved to `data/players/samples/` to check
  ESPN's format.
* A league whose absences do not improve out-of-sample predictions in the
  walk-forward test (§8e) has them switched off.

**NFL result** (November 28, 2026). 258 box-score games, Nov 2025–Nov 2026;
124 of them had a priced absence. The stacker was fitted on the earlier 40%
and the remaining 357 games scored, with and without absences:

| out-of-sample log-loss | before | with absences |
|---|---|---|
| full engine (stacked) | 0.6286 | **0.6244** |
| games with posted odds | 0.6115 | **0.6006** |

On games with posted odds the market scored 0.6098.
* Paired bootstrap of the per-game gain: +0.0041, 95% interval
  −0.0006 to +0.0091. The chance the gain is not real is 4.6%.
* The learned scale settled at 1.88: backups play worse than the
  conservative prior says.
* Kept on. The evidence is positive but thin, and the scale keeps learning.

**NHL result: switched off** (November 30, 2026).
* The first downloads read ESPN's "SOG" column (shootout goals) as shots.
  Keys now decide over labels, and the box scores were downloaded again:
  1,372 games, Dec 2025–Nov 2026.
* Walk-forward on 1,778 scored games (stacker fitted on the earlier 40%):

  | variant | stacked log-loss | gain (95% interval) | learned scale |
  |---|---|---|---|
  | without absences | 0.6881 | | |
  | skaters and goalies | 0.6902 | −0.0021 | 0.35 |
  | goalies only | 0.6880 | +0.0001 (−0.0030 to +0.0032) | 0.79 |
  | skaters only | 0.6899 | −0.0019 (−0.0043 to +0.0006) | 0.27 |

* Skater plus-minus from about 1,300 games is mostly noise. The goalies' save
  percentage edge, shrunk as it must be, adds nothing the team ratings and
  the market do not already have.
* NHL injuries keep their defaults (skater 0.06 goals, goalie 0.25). Box
  scores keep downloading, and the test will be repeated with a full second
  season. `ABSENCES_OFF` in `daily.py` records the decision.

## 8d. Methods considered (November 2026)

| Method | Verdict | Evidence |
|---|---|---|
| **Skew-t margins (NBA)** | Shipped | Real NBA residuals: skew −0.08, excess kurtosis +0.36, sd 14.7 against the configured 12.0. A Jones–Faddy skew-t fitted on out-of-sample residuals (bounded a, b in [1, 60]; kept only if it beats a normal on the latest quarter; parameter uncertainty removed from the width). Held-out log-likelihood +0.004 per game. Spread calibration: outer-tenth frequencies 14.1%/12.7% → 11.4%/11.4%, KS distance 0.044 → 0.020. Moneyline unchanged. Fitted a = 7.8, b = 8.9. |
| **Zero-inflated bivariate Poisson (NHL)** | Rejected by data | Goals are slightly *under*-dispersed (variance/mean 0.93–0.94), and zero inflation requires over-dispersion. The two teams' goal surprises correlate at −0.11 (empty nets, score effects), and a bivariate Poisson can only add positive correlation. Shutouts: 238 observed against about 217 under plain Poisson, within what the current negative-binomial + Dixon–Coles model already allows. |
| **Spatial hazard xG (NHL)** | Planned | Needs shot locations from the NHL's play-by-play feed (api-web.nhle.com), which the project workspace can now reach. xG-based team ratings are known to predict better than goals; they would enter the stacker as a new component and must beat it walk-forward. |
| **Elastic-net RAPM (NBA)** | Planned | Needs lineup stints built from ESPN play-by-play. Its value is player impact: injury adjustments, and minutes and usage for props. |
| **Absorbing Markov chains + dynamic programming (NFL)** | Planned, limited pre-game value | Drive models (absorbing states: TD, FG, punt, turnover) mainly serve in-game win probability and 4th-down decisions. For pre-game moneylines, efficiency-based team ratings from the same play-by-play are the realistic gain. |

## 9. Validation protocol (`backtest.py`)

The backtest walks forward one day at a time:

1. Refit the calibrators on forecasts made strictly *before* today.
2. Predict today's games.
3. Settle the picks.
4. Only then learn from today's results.

Reported:

* **Forecast quality:** log loss and Brier score against the market (the only
  benchmark that matters), plus the Murphy decomposition.
* **Calibration:** ECE, a reliability table with Wilson intervals, and a
  Poisson-binomial z-test of pick hits against claimed probabilities.
* **Pick record:** hit rate with a 95% Wilson interval, and an exact one-sided
  binomial test of H₀: rate ≤ 70%.
* **Money:** flat-stake ROI with a bootstrap 95% CI, plus a fractional-Kelly
  bankroll path with maximum drawdown.

**Synthetic checks** (`sportsedge demo`, leagues with known truth):
walk-forward ECE is 0.007–0.036, and gated picks win at their claimed rate.
For example, MLB went 61–25 (70.9%) against 72.5% claimed, and NHL went
50–19 (72.5%) against 73.3% claimed, both with |z| < 1. Flat ROI is about
0%, as it should be when the model roughly *matches* a market it cannot
see through. What a synthetic run does *not* show: real-world edge. The simulated
market is noisier than real markets by construction.

---

## 9b. Review of the live record and two real seasons (October 2026)

**The question.** The board started 17–3, then went 15–6. Is something
wrong?

**Live record (41 graded single picks, Sep 25 – Oct 20).**
* The model said 76.3% on average; the picks won 78.0% (32–9).
* From the published probabilities, the exact (Poisson-binomial)
  distribution of wins has mean 31.3, sd 2.7, and an 80% range of 28–35.
  The record is in line with the model.
* The first 20 picks went 17–3 (85%), luckier than claimed. The next 21
  went 15–6 (71%), which happens by chance about 36% of the time.
* Losing picks and winning picks had the same gap over the books
  (+6.3 points). There is no losing pattern to fit; fitting the 9 losses
  would fit noise.

**Two real seasons, walk-forward.** Each day was predicted only from earlier
games, about 9,000 real games in total.

| League | Games | Calibration slope | 70%+ picks | Model said | Won |
|---|---|---|---|---|---|
| MLB | 4,390 | 1.00 | 230 | 75.0% | 77.0% |
| NBA | 2,089 | 1.01 | 784 | 79.1% | 79.5% |
| NHL | 2,368 | 0.89 | 78 | 73.2% | 71.8% |
| NFL | 215 | 0.79 | 64 | 80.3% | 79.7% |

Pooled, the 1,156 picks at 70%+ claimed 78.0% and won 78.5%.

**What was wrong, and what changed.**

1. **Totals and spreads were worse than the books.** On about 210 graded
   games with stored model and market probabilities, the log loss was:

   | Market | Model | Books |
   |---|---|---|
   | Moneyline | 0.647 | 0.652 |
   | Spread | 0.704 | 0.684 |
   | Total | 0.717 (worse than a coin flip, 0.693) | 0.691 |

   The model's over/under leans correlated *negatively* with results in
   MLB, NHL and NFL. On two real NHL seasons, its predicted totals had zero
   skill over the season average (regression slope 0.51). Fix: the
   **market check** (`stats/market_check.py`). Every market keeps only the
   share of the model's disagreement with the books that has held up:

       logit p* = logit q + s · (logit p − logit q)

   s is learned per league and market by maximum a posteriori, with partial
   pooling across leagues (s = μ_market + d_league, d ~ N(0, 0.2²),
   μ ~ N(0.5, 0.3²)). It is estimated from every graded game, wins and
   losses alike, using the model's own (unchecked) numbers, so it never
   learns from itself.

   Walk-forward over the last 11 days, with the shares learned only from
   earlier days:

   | Market | Raw model | Books | Checked |
   |---|---|---|---|
   | Moneyline | 0.6444 | 0.6489 | 0.6442 |
   | Spread | 0.7215 | 0.6979 | 0.7019 |
   | Total | 0.7109 | 0.6895 | 0.6929 |

   Learned shares: moneyline 0.51–0.64, spread 0.16–0.36, total 0.06–0.14.
   Once a market has 100 graded games, its checked edge is trusted for
   Best bets.
2. **The pattern engine graded its own homework.** Its gate compared the
   best of 6 penalty settings and 120 tree counts with a threshold, using
   the same folds that chose them. The best of many noisy scores is
   optimistic. Real data: the pattern-corrected component was worse than
   the plain Kalman ratings in MLB (0.6791 vs 0.6756) and NFL (0.6528 vs
   0.6483). Fix: **nested time-series cross-validation**. Settings are
   chosen on earlier folds and scored on a later one, and the engine is
   active only if that honest gain clears the threshold on average and is
   positive on every honest fold. It now stays off in NHL and NBA, and is
   on less often in MLB (16% of games) and NFL (23%). Final forecasts are
   unchanged or better: MLB 0.6725 with or without the engine; NFL 0.6475
   → 0.6471.
3. **Closing-line value is tracked.** CLV is the price the pick was
   published at against the last pre-game price. It measures edge with far
   less noise than wins and losses. So far it is −0.18 ± 0.25 points of
   implied probability: picks are published at about the final price, with
   no sign of beating the close yet.
4. **The board judges its own streaks.** The track record shows the exact
   Poisson-binomial expectation for the picks in view and says whether the
   record is in line, below (chance < 5%) or above what was claimed.

**Loss study: could the losses have been prevented?**

*Picks.* About 30 pre-game facts were tested on 1,175 historical 70%+
moneyline picks, 253 of them losses:
* rest and back-to-backs;
* home or road favorite;
* band width, and agreement between the model's parts;
* point in the season and month;
* winning and losing streaks;
* last-10 form against season form;
* MLB starters' ERA, and whether both starters were announced.

Candidates were found on the first half of the picks (by date) and had to
hold up on the second. None did. The strongest:

| Group | Picks | Claimed | Won | z, 1st / 2nd half |
|---|---|---|---|---|
| Favorite lost 3+ in a row | 50 | 74.8% | 64.0% | −1.8 / −0.7 |
| Favorite on a back-to-back | 303 | 75.8% | 72.6% | −1.9 / +0.4 |
| Widest third of bands | 392 | 75.9% | 72.4% | +0.1 / −2.1 |

With ~30 tests, one or two such groups are expected by chance.

*All games.* On every game (about 9,000), outcomes were regressed on
logit(p) plus each feature: recent form, streaks, rest difference and
back-to-backs. No feature predicted the residual consistently in both
halves. Borderline, and watched rather than acted on: NHL road teams on a
back-to-back (t = 2.0; 1.4 in each half).

*The 9 live losses.* Four (WSH, TB, ANA, and COL on Oct 19) were marginal
picks where the model sat well above the books; the market check now
filters them. The other five were ordinary upsets: LAR lost as an 86%
favorite by the books' own numbers, IND and COL (Oct 10) were clear
favorites, CHW had no posted odds, and CAR was on a back-to-back, which the
two seasons show is already priced in.

**Tried and not shipped.** Choosing the stacker's shrinkage per league by
time-series CV (penalties 2–1000) changed out-of-sample log loss by at most
±0.001 in every league, within run-to-run noise. It was reverted.

**Checked and left alone.** The NFL replay's home margin (+2.1 predicted,
+0.7 actual over 215 games) looked like overrated home field. Over all 597
saved NFL games, the actual home margin is +2.00 ± 0.58, matching the
model.

## 9c. NBA moneyline loss study (November 24, 2026)

**70%+ NBA moneyline picks.**
* Record 94–24 (79.7%). The picks said 80.0%; the market said 77.6%.
* By bucket, said vs hit:

  | said | hit | picks |
  |---|---|---|
  | 72% | 82% | 33 |
  | 78% | 57% | 28 |
  | 82% | 86% | 29 |
  | 88% | 94% | 18 |
  | 92% | 90% | 10 |

  The weak 75–80% bucket is within chance (the others ran above).
* Units −0.3; mean closing-line value +0.37%.

**Losses.** Most had the price move against the pick before tip-off: news
the model did not have. A regular missing the game was no more common in
losses than in wins (33% vs 32%). The difference was who: Tatum and White
(BOS), Holmgren and Jalen Williams (OKC), Sengun (HOU), Irving (DAL). All
were priced at the flat 0.8 points. This led to §8e.

## 9d. A late scratch: San Antonio at Milwaukee, November 30, 2026

* **The pick.** "SA ML" was published at 09:55 UTC (about 5 am ET) at 86.4%,
  with the books at −710 (85.6% no-vig). The only injury listed was Myles
  Turner (MIL, out). It was the Spurs' second night of a back-to-back.
* **The update gap.** The last update before tip-off ran at 17:29 UTC (12:29
  pm ET). Victor Wembanyama was not on the injury report then, and the books
  still had San Antonio at −700. GitHub skipped every scheduled evening slot
  after that.
* **The result.** Wembanyama did not play. Milwaukee won 132–125.
* **What the model would have done.** It values Wembanyama at about 8.3
  points, the most in the league (§8e). Once he was listed out, the next
  update would have dropped San Antonio well under 70% and withdrawn the
  pick.

**What changed:**
1. **Back-to-back rest risk** (`player_value.rest_risks`). On the second
   night of a back-to-back, regulars sit more often: 13–16% of second nights
   vs 10–15% of other games, and much more for some players.

   | player | sat on 2nd nights | sat in other games |
   |---|---|---|
   | Embiid | 11 of 15 | 13 of 40 |
   | LeBron James | 10 of 31 | 16 of 134 |
   | Wembanyama | 8 of 33 | 13 of 108 |

   Each regular's extra rest chance is p_b2b − p_other, both shrunk to the
   league rate with 20 pseudo-games. A regular has 24+ expected minutes and
   played 40%+ of recent games; a star who rests a lot still counts.

   Walk-forward on 2,874 second-night player-games (earlier games only):

   | said | sat |
   |---|---|
   | 15.4% | 16.6% |
   | 24.2% | 26.8% |
   | 34.5% | 30.5% |

   Brier skill over the league rate: +2.8%. Pseudo-game counts of 5 and 10
   gave less.

   On a second night, every regular not on the injury report becomes an
   availability factor with that chance of sitting and his data-priced
   value. A pick on his team carries a warning when a star (3+ points) has
   a 5%+ risk: "Confirm Wembanyama plays …". The bettor can check the lineup
   before betting; the board cannot react between updates.
2. **"Last re-checked" note.** Within 4 hours of tip-off, a pick card shows
   when the board last updated if it was over 2 hours ago.
3. **Evening updates that actually run.** GitHub's scheduler started about
   four runs a day, roughly six hours apart, whatever the schedule listed:
   10 slots, 3–5 runs, Nov 16–Dec 1. The evening run was often missing,
   including Nov 30 and Dec 1. Adding slots does not change that. So each
   afternoon or evening run starts the next one itself (workflow dispatch,
   allowed from the workflow's own token):
   * about every 30 minutes from 20:00 to 04:00 UTC (3 pm to 11 pm ET);
   * every 2 hours from 12:00 to 20:00 UTC;
   * every 4 hours overnight.

   The chain never depends on the schedule. That matters: after the
   schedule changed on Dec 1, GitHub started no scheduled run at all for
   over a day, so the old schedule lines were restored. Scheduled runs only add to the chain, and concurrency keeps one
   run at a time. It is free on public repositories.

4. **Game-aware refreshes on your computer** (December 3). The background
   job wakes every 5 minutes and refreshes when one is due:
   * every 30 minutes;
   * every 10 minutes in the 75 minutes before any game;
   * every 5 minutes in the last 20 minutes before tip-off.

   The rule (`run.py: refresh_due`) reads the last board's update time and
   game start times, so a check that finds nothing due costs nothing. A pick
   whose chance falls below the bar on late news is withdrawn before the
   start. The prediction locks at tip-off with the latest news in it.

The model cannot see news that breaks after its last update. A bettor
checking the lineup in the last hour is the final safeguard, and the board
now says so.

## 10. Known limitations

* Default coefficients (rest, travel, weather, key numbers, status priors)
  are literature-informed priors. They should be re-estimated on real data.
* Team ratings already partly price in long-term injuries. The engine
  discounts IR and season-long absences, but a player-level model (lineup-
  adjusted ratings) would do better.
* ESPN's API is unofficial. The Odds API needs a paid key for volume. Check
  each provider's terms before commercial use.
* Closing lines are very efficient. Expect few qualifying picks per week. The
  honest measure of skill is **closing-line value** and out-of-sample
  log-loss against the market, not a hit rate.
