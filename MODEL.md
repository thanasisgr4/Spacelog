# Mathematical specification and assumptions

## Service contract

A trip takes one indivisible shipment i from a common depot to node j(i). Release r, required use u and unpowered allowance L are in hours. All non-dispatched freight stays outside the model. The optimizer may reject any item. A shipment counts if selected, delivered by use, and its cumulative unpowered duration through use is at most L. Readiness is evaluated once. This definition cannot estimate survival, commissioning, inventory beyond use or the number of kits that can actually be assembled.

## Path generation and inputs

Eight-connected Dijkstra search prohibits a diagonal if either adjacent orthogonal cell fails. Nominal uses slope s ≤ 15° and edge length d times [1 + 0.25(s/15)²]. Buffered uses g=s+RMS ≤15°, cost d times [1+0.25(g/15)²+3.2(RMS/15)²+2/(1+count)] for known support. Both require valid slope and RMS. No claim that RMS is Gaussian or that a route cell measures bearing strength. These two alternatives change both cost and feasibility. Compare the pure-distance transects in site_check separately. Joint offers only these candidate paths, without a claim of global network optimality.

In enrich_routes let q=min(1,mean(g)/15), b=min(1,mean(RMS)/15), D in km, m in kg. Travel time = D(1+0.65q²+0.25b)/1.2 h and energy e = 0.70(m/1000)D(1+0.90q) kWh. Even nominal routing uses RMS downstream. The contrast is route generation only. Distance follows the projected pixel grid. Replace every coefficient after independent tests of speed, grade, surface contact, load, turnaround and auxiliary consumption. Never use the diagnostic risk index to generate failures. All engineering and operational numbers except documented raster quantities are stipulated examples inherited from v0.6.1 or experimental variations described in the study.

## Time-expanded mixed-integer program

Use 60 half-open slots of Δ=2 h. For each permissible route k and grid departure d≥r define arrival a=d+Δ ceil(travel/Δ)≤u, return release h=d+Δ ceil((2(a−d)+3)/Δ). Drop paths above the slope or payload limits. Define binary x(i,k,d), rejection z(i), and powered stage and destination slots y(i,S,t), y(i,D,t). For each t construct S(i,t), D(i,t), F(i,t) by summing x over [r,d), [a,u), [d,h) containing the slot start respectively.

* Σ(k,d) x + z = 1 for each i. Σi F(i,t) ≤ fleet size. The last return may extend beyond the horizon.
* Σi mᵢ S(i,t) ≤ staging kg. For each j, Σ{i:j(i)=j} mᵢ D(i,t) ≤ node kg.
* yS ≤ S, yD ≤ D. A zero conditioning demand disables that powered decision. Σi p(i,b)y(i,b,t) ≤ P(b,t) kW separately for stage and one shared destination bus.
* (u−r)(1−z) − ΔΣ(b,t)y ≤ L. Transit is unpowered. The code relaxes this redundant inequality further for rejected items.
* E = Σ e(i,k)x(i,k,d) + ΔΣ p(i,b)y(i,b,t). Optional E ≤ B in kWh. This is a common accounting budget for outbound load plus conditioning. It excludes empty return, rover dry mass, maintenance, losses and charging. It is not a battery state.

Choose a primary objective explicitly. Minimize Σ mᵢ zᵢ, or Σ priorityᵢ mᵢ zᵢ. Ensemble minimizes Σ mᵢ zᵢ + Σ mᵢ(1−fᵢₖ)x, with f the fraction of selection maps on which every touched cell meets the hypothetical cutoff. Equivalently maximize average mass passing that screen. Correlated route losses enter the average linearly, with no independence assumption. It gives no joint service guarantee. A route with no passes earns zero. Stage two minimizes E within 10⁻⁶ primary units. Stage three keeps E within 10⁻⁷ kWh, favors fewer and earlier powered slots by Σ(1+0.001t)y plus 0.0001Σ(d/Δ+1)x, t zero-based. Small tolerances and the composite tie preference can affect schedules. Gap target 0, time limit 30 s per stage. An incumbent may be returned on timeout. Inspect all statuses and gaps. HiGHS optimality concerns the candidate set and tolerances.

Default capacities are 600 kg per rover, 500 kg staging, 450 kg per destination. Power drops from 0.10 to 0.025 kW at staging and from 0.14 to 0.035 kW at destinations during [24,72) hours. No illumination model generates that event. See data/example.json and data/manifest.csv. The discrete energy sweep is an epsilon-constraint study, not a complete Pareto frontier.

## Alternatives and next experiments

A multicommodity time-space flow with conservation by kit and location becomes appropriate with transfers or consumable inventories. Here each item has a single leg. A state of charge recurrence would need measured discharge including return and charging efficiency, initial state and reserves. A temperature recurrence needs heat capacity, insulation, radiation and payload-specific limits. Neither follows from L. A two-stage model could share commitments up to an observation and branch thereafter. Do not assign equal map weights a frequency interpretation. Chance constraints need independently supported distributions and a violation tolerance. CVaR needs an agreed loss in kg or monetary units and credible tail samples. A worst-case threshold over an arbitrary set may exclude useful routes. For now report service, energy and finite-map exposure separately. Communication, storage loss and demand shock require an event calendar, diversion rules and correlated recovery data before extending the evaluator.
