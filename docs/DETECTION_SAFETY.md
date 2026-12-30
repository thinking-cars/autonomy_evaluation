# Safety of a 3D Object Detection

The evaluation [`object_detection_safety`](IMPLEMENTATION.md#3d-object-detection-safety) rates what the errors of a 3D object detection mean for the vehicle that relies on it, e.g. a level 4 automated driving system in its deployment. This document explains the method: the reasoning behind each step, the assumptions and their sources, how it was validated, what its results do not show, and how it relates to other recent work. The metrics, the configuration and the topics are listed in [IMPLEMENTATION.md](IMPLEMENTATION.md#3d-object-detection-safety).

| Question | Answer of the evaluation | Based on |
| --- | --- | --- |
| Which objects matter? | Those in the [safety zone](#which-objects-matter-the-safety-zone), i.e. those a collision with cannot be excluded before the ego vehicle has reacted and come to a stop | Reachability, [Topan et al. (2022)][topan2022] |
| Which errors matter? | An object that [no prediction lies on](#which-errors-matter-missed-objects-and-ghosts), whatever its class, and a prediction that lies on no object, a ghost | [Hoss (2024)][hoss2024] |
| How long may an error last? | At most as long as the system using the detections [tolerates](#how-long-an-error-may-last-temporal-logic) | Signal temporal logic, [Maler and Nickovic (2004)][maler2004] |
| How much does the result show? | Errors per hour, with the [upper bound](#how-much-the-evidence-shows-confidence-bounds) the evaluated time supports | Exact confidence bounds, [Garwood (1936)][garwood1936] |
| Which confidence threshold is right? | The highest one that [hardly costs any critical object](#which-confidence-threshold-to-operate-the-detector-at) | [Neyman and Pearson (1933)][neyman1933] |

## Why a benchmark is not enough

The [3D object detection](IMPLEMENTATION.md#3d-object-detection) evaluation ranks detectors, as the nuScenes benchmark does. Three of its properties make it unfit to tell whether a detector is safe to rely on:

- **The average precision (AP) belongs to no threshold.** It averages over all confidence thresholds, while a system operates its detector at one. Take a detector that finds 90 of 100 objects next to 10 false positives. Lowering its threshold from 0.5 to 0.1 adds 350 false positives and no detection: the precision drops from 90 % to 20 %, the AP by 0.9 points. The metrics [`operating_point`](IMPLEMENTATION.md#3d-object-detection) and `confidence_sweep` report the outcome at a threshold for that reason.
- **All objects count alike**, a pedestrian in front of the vehicle as much as a parked car 45 m behind it.
- **All samples count on their own.** Missing an object in one of ten samples gives the same recall, whether the misses are spread, which a tracker bridges, or follow each other for a second.

This evaluation complements the benchmark, it does not replace it. [Schreier et al. (2023)][schreier2023] found the nuScenes detection score to correlate better with driving performance than the AP, and advise against relying on metrics that only regard the planner.

## What the result shows

Assume that

1. all road users, also the ego vehicle, move within the [assumed limits](#assumed-limits),
2. the ego vehicle responds to a critical object at most `reaction_time` after it perceives it, at worst by braking to a stop with `deceleration`, and
3. no critical object is missed for longer than `temporal_tolerance`.

Then **the ego vehicle comes to a stop before it collides with an object that enters its safety zone.** The zone is computed for a response that starts `reaction_time + temporal_tolerance` late. Until the object enters it, such a late response is still in time, and by the third assumption the object is perceived at most `temporal_tolerance` later.

The evaluation checks the third assumption on the evaluated samples and tells how much they show. The first two have to be justified for the operational design domain (ODD) and the vehicle. The result is thus evidence on the perception within a safety argument, e.g. one following [ISO/TS 5083][iso5083] (design, verification and validation of level 3 and 4 systems), ISO 21448 (safety of the intended functionality), ISO/PAS 8800 or UL 4600. It neither shows that the system is safe nor replaces such an argument, see [Limitations](#limitations).

The approach resembles the one NVIDIA describes for [Halos SAFE][halos], which refers to the same safety zone to decide which obstacles are relevant, states requirements on the perception as failures per hour, and has flagged events reviewed by hand. Other recent approaches are compared under [Related work](#related-work).

## Which objects matter: the safety zone

An object is **critical** if *any* pair of motions of the ego vehicle and the object leads to a collision before the ego vehicle has reacted and come to a stop. This is the perception zone of [Topan et al. (2022)][topan2022]. Both may even seek the collision, so the zone makes no assumption on what road users intend, only on what they can do.

![Safety zone of an ego vehicle at 30 km/h for an oncoming car, a crossing cyclist and a crossing pedestrian](./assets/safety-zone.png)

*Positions of an object at which it is critical to an ego vehicle at 30 km/h with the default configuration. The stopping distance alone, the dashed circle, leaves out most positions from which road users can get in the way in time.*

### Closed form instead of a grid

Topan et al. solve a partial differential equation on a grid over the relative position and heading and the speeds of both vehicles. Here, the zone is decided for each object in closed form instead. That is possible because the motions of both do not depend on each other: some pair of motions collides at a time `t` if and only if the areas both may occupy at `t` overlap. It is also preferable, as the grid costs completeness. Recomputing the paper's case of two vehicles approaching each other at 5 m/s with the toolbox and the parameters the authors used, on grids over the part of the states this case needs, the zone leaves out some of the positions from which simulated motions within the same limits do collide:

| Spacing of the position and the heading | Grid points | Positions left out |
| --- | --- | --- |
| 5.0 m, 18° | 12 × 11 × 20 × 6 × 13 | 36 % |
| 2.5 m, 18° | 23 × 21 × 20 × 6 × 13 | 13 % |
| 1.25 m, 10° | 45 × 41 × 36 × 6 × 13 | 4 % |

The solution approaches the simulated zone as the grid gets finer, so this is an error of the grid. The paper uses 40 points along both axes of the position without stating their span, i.e. a spacing of 2.5 m if they span 100 m. [Topan et al. (2023)][topan2023] report the incompleteness of the grid as well, and suggest a margin of about 1.3 m around the zone.

### Bounding the occupied areas

Let `h(θ, t)` be how far the area a road user may occupy at the time `t` reaches at most into the direction `θ`, measured from its initial position. Two areas are apart if any direction shows a gap between them:

```text
gap(θ, t) = (p_object − p_ego) · (cos θ, sin θ) − h_ego(θ, t) − h_object(θ + π, t) > 0
```

An object is not critical if such a direction is found at every time until the ego vehicle stands still. Each `h` is bounded from above, so a gap that is found is certain. The zone is therefore **complete**, i.e. it leaves out no object that could collide within the assumed limits, but not **sound**: it may hold objects that could not. That is the safe side, as an object that is wrongly taken as critical only makes the evaluation stricter.

A vehicle, also the ego vehicle, moves as the kinematic single-track model describes, the model of the paper: its rear axle moves along its heading `ψ`. Within its limits, its speed stays between `v⁻(t)`, braking at once, and `v⁺(t)`, speeding up, and its heading turns at a rate of at most `v / R` by the turning radius `R` and `a / v` by the lateral acceleration `a`, so of at most `√(a / R)` at any speed. With `α` the angle between the direction and the initial heading and `Ω(t)` the largest turn until `t`:

```text
path        s(α, t) = ∫₀ᵗ max(v⁺ c, v⁻ c) dτ     with c(τ) = cos(max(|α| − Ω(τ), 0))
motion      m(θ, t) = v₀ · (cos θ, sin θ) t + a t² / 2
swing       d(α, t) = L/2 · (cos(max(|α| − Ω(t), 0)) − cos α)
footprint   f(α, t) = max over |δ| ≤ Ω(t) of L/2 |cos(α − δ)| + W/2 |sin(α − δ)|

h = min(s, m) + d + f
```

- **Path**: as long as the heading cannot have turned towards the direction, the slowest motion gets away from it the least; from then on, the fastest one gets farthest into it.
- **Motion**: whatever a road user does, it is within `a t² / 2` of where its initial velocity would have taken it if its total acceleration never exceeds `a`, i.e. its friction circle ([Koschi and Althoff, 2020][koschi2020]); for the ego vehicle, `a` combines its longitudinal and its lateral acceleration. Path and motion are bounded at once, so the smaller bound counts, as the same work shows for the intersection of such abstractions.
- **Swing**: the geometric center lies ahead of the rear axle, by at most half the length `L` of the vehicle, so it swings out as the vehicle turns.
- **Footprint**: the rectangle of the length `L` and the width `W` may have turned by any angle up to `Ω(t)`.

A pedestrian or a cyclist may move into any direction and turn its footprint any way, i.e. `Ω = π`, without swing. The bounds are evaluated for 36 directions and the normals of both footprints during intervals of `time_step`. As both path and motion first get away from a direction and then closer to it, if at all, each is largest at an end of an interval, so the zone is complete for any time step; a finer one only makes it slightly smaller. The implementation is [ReachabilityUtils.py](../autonomy_evaluation/autonomy_evaluation/utils/ReachabilityUtils.py), the limits are applied in [safety_zone.py](../autonomy_evaluation/autonomy_evaluation/evaluations/perception/object_detection/safety_zone.py).

Compared with the paper, the zone also covers pedestrians, cyclists and vehicles that back up, limits the friction, which the paper does not (steering by its 10° at 20 m/s takes a lateral acceleration of 23.5 m/s²), and accounts for the time an object may be missed.

### Assumed limits

The defaults suit urban speeds. **They have to be reviewed for each ODD and vehicle**, as all results depend on them; [IEEE 2846][ieee2846] defines a minimum set of assumptions about other road users that such a model should consider.

| Entry of `safety_zone` | Default | Source |
| --- | --- | --- |
| `ego.reaction_time` | `0.5` s | [Topan et al. (2022)][topan2022]. It has to cover everything from the measurement of the sensors to the brakes, i.e. the sampling period, the latency of the detector, tracking, planning and actuators, and should be measured. |
| `ego.deceleration` | `3.5` m/s² | Topan et al. (2022); a deceleration the vehicle reaches in all conditions of the ODD. |
| `ego.max_acceleration`, `ego.max_lateral_acceleration` | `2.0`, `3.0` m/s² | Own assumption: what the ego vehicle plans until it responds. |
| `ego.min_turning_radius` | `4.0` m | Own assumption: rear axle of a compact car at full lock. |
| `vehicle.max_speed`, `vehicle.max_acceleration` | `20.0` m/s, `4.5` m/s² | Topan et al. (2022). A vehicle that is faster already keeps its speed. |
| `vehicle.max_total_acceleration` | `8.0` m/s² | Friction circle of [Koschi and Althoff (2020)][koschi2020]. |
| `vehicle.max_reverse_speed` | `3.0` m/s | Own assumption: backing out of a parking space; only for vehicles that stand. |
| `vehicle.min_turning_radius` | `2.5` m | Own assumption: small car or motorcycle at full lock. |
| `cyclist.max_speed`, `cyclist.max_acceleration`, `cyclist.max_total_acceleration` | `12.0` m/s, `3.5` m/s², `3.5` m/s² | Koschi and Althoff (2020). |
| `pedestrian.max_speed` | `3.0` m/s | Own assumption: setting off at a run. Koschi and Althoff use 2.0 m/s, while recordings on the RWTH Aachen campus hold pedestrians of up to 8.2 m/s ([Certad et al., 2023][certad2023]). |
| `pedestrian.max_acceleration`, `pedestrian.max_total_acceleration` | `2.0` m/s² | Koschi and Althoff (2020), as in their experiment. |

Motorcycles, cars, utility vehicles and buses are vehicles, bicycles and micro-mobility devices cyclists, pedestrians and other vulnerable road users pedestrians. An object that may be of several types is critical if it is as any of them, and an animal or an unclassified object may move like any road user. An object without velocity may have any speed up to that of its type, so its zone is much larger, e.g. 2.8 times for a parked car at 30 km/h.

The response of the ego vehicle matters most: with a `deceleration` of 5 m/s², a `max_acceleration` of 1 m/s², a `temporal_tolerance` of 0.3 s and vehicles of up to 14 m/s, the zone of the oncoming car above shrinks to about a quarter. A system that brakes harder and tracks faster has to perceive less.

## Which errors matter: missed objects and ghosts

A false negative of a benchmark can be harmless and a true positive unsafe ([Hoss, 2024][hoss2024]), so this evaluation judges the same matching by other criteria:

- An object is **perceived** if a prediction matches it as in the benchmark, or if a prediction left over lies on it, whatever its class: their centers are closer than `matching_threshold` or their footprints overlap. The ego vehicle has to avoid an obstacle of any class. How often the class is right, on which the prediction of its motion depends, is reported as `critical_recall.same_class`.
- A perceived object may still look harmless, e.g. an oncoming car whose velocity is estimated too low. `critical_recall.as_critical` therefore only counts objects whose prediction is critical, too, and `distance_error` tells by how much farther away than they are objects are perceived, measured between the footprints like the support distance error of [Deng et al. (2021)][deng2021].
- A **ghost** is a prediction that lies on no labeled object at all. A second prediction of an object, one of the wrong class and one on an object no metric evaluates, e.g. a barrier, are false positives of the benchmark, but there is an obstacle. Several predictions at the same place are one ghost. A ghost in the safety zone may make the ego vehicle brake harder than `deceleration` for no reason, e.g. in front of a following vehicle; one outside of it cannot.

Every prediction that can perceive an object is a ghost where there is none, also one of unknown class, so a detector gains nothing by predicting obstacles everywhere.

## How long an error may last: temporal logic

A system rarely acts on a single detection. Its tracking bridges a short miss and does not confirm a ghost that vanishes at once. Whether an error matters thus depends on how long it lasts, which studies on single frames leave open, e.g. the model of [Oboril et al. (2022)][oboril2022] for the time between perception failures. Signal temporal logic (STL) states such a requirement without ambiguity. With `τ` the `temporal_tolerance`, `G` for *always* and the past operator `H[0,τ]` for *throughout the last τ seconds*:

```text
G ¬H[0,τ] (critical ∧ ¬perceived)     no critical object is missed for longer than τ
G ¬H[0,τ] (critical ∧ ghost)          no critical ghost lasts for longer than τ
```

Each proposition holds from a sample until the next one, as usual for a sampled signal, so a gap in the samples prolongs the miss before it. A quarter of the sampling period absorbs the jitter of the stamps. For an object that is critical all along, sampled at 10 Hz with `τ` = 0.5 s (`■` perceived, `□` missed):

| Samples | Recall | Persistent misses |
| --- | --- | --- |
| `■□■□■□■□■□■□■□■□■□■□` | 50 % | none: each miss lasts 0.1 s |
| `□□□□□■■■■■■■■■■■■■■■` | 75 % | none: perceived after 0.5 s, just in time |
| `■■■■■■□□□□□□■■■■■■■■` | 70 % | one of 0.6 s |

Objects are followed over the samples by the IDs of their labels, ghosts by their motion over ground. The longest error is reported, too: it is the smallest `τ` the requirement holds for on the evaluated samples, i.e. its tightest parameter ([Asarin et al., 2012][asarin2012]), so `τ` less its duration is the margin in seconds, negative if the requirement is violated. The time robustness of STL ([Donzé and Maler, 2010][donze2010]) is at most as large, as it also shrinks if only short interruptions separate the errors.

**Choosing `temporal_tolerance`**: take the longer one of the time the tracking keeps an object it no longer detects and the time it takes to confirm a new one. The tolerance is no free allowance, as it is added to the reaction time: the more is tolerated, the larger the safety zone and the more objects have to be perceived.

Richer logics such as timed quality temporal logic ([Dokhanchi et al., 2018][dokhanchi2018]) and spatio-temporal perception logic ([Hekmatnejad et al., 2024][hekmatnejad2024]) state how detections have to relate to each other over space and time, which allows to monitor a perception without labels. Against labels, the pattern above suffices, and it is easy to review.

## How much the evidence shows: confidence bounds

An evaluation without any error shows little if it was short. Each rate therefore comes with the upper bound that the evaluated time supports, at a `statistical_confidence` of 95 % by default: the exact bound of [Garwood (1936)][garwood1936] for Poisson distributed events. Without any error it is 3.0 errors per evaluated time, the rule of three ([Hanley and Lippman-Hand, 1983][hanley1983]):

| Rate to be shown | Evaluated time without any error |
| --- | --- |
| 1 per hour | 3 h |
| 1 per 100 hours | 300 h |
| 1 per 10,000 hours | 30,000 h |

An error-free run over the validation set of nuScenes, 150 scenes of 20 s, only shows a rate below 3.6 per hour. A benchmark dataset can thus reveal errors and compare detectors, but a low rate of a single detector can only be shown on long recordings of the deployment. The bound holds for conditions like the evaluated ones, and if errors occur independently of each other. The evaluation therefore counts an error once, however many samples it lasts for. A system of redundant sensors can get by with less data if each sensor is evaluated on its own and the common causes of their failures are modeled ([Werling et al., 2025][werling2025]).

The share of the objects perceived in time comes with the lower bound of [Clopper and Pearson (1934)][clopper1934]. It is counted per object, as the samples of an object depend on each other.

## Which confidence threshold to operate the detector at

A missed critical object and a ghost are no equal errors, so the evaluation reports no score that trades them against each other. Following [Neyman and Pearson (1933)][neyman1933], it limits the one and minimizes the other: the ghosts only become fewer with the threshold, so `confidence_sweep` recommends the highest one that costs at most `max_recall_loss` of the critical recall and at which no further object is missed persistently. The largest F1 score, which the benchmark reports for comparison, weights both errors alike.

One run holds the outcome at every threshold: predictions are matched in descending order of confidence, so leaving out the least confident ones changes no other match. The detector should therefore run with a low threshold for the evaluation. The best threshold differs between classes ([Oksuz et al., 2018][oksuz2018]), which `class_confidence_thresholds` allow for.

A threshold chosen on the samples it is evaluated on is optimistic. Choose it on one set of drives and report the safety on another.

## Using it for a deployment

1. **Set the limits** of `safety_zone` for the vehicle and the ODD, and keep a record of why they hold there. Measure the reaction time of the whole system.
2. **Set `temporal_tolerance`** to what the tracking bridges and confirms.
3. **Choose the confidence thresholds** on recordings set aside for that.
4. **Evaluate recordings that represent the ODD**, i.e. its roads, weather, light and traffic, and that the detector was not trained on. Check `exposure`: samples without velocity of the ego vehicle, long intervals and jumping IDs hide errors.
5. **Review the persistent errors** listed under `events` by hand: some are errors of the labels, all others are findings about the detector.
6. **Judge the bounds**, not only the rates, by `limits` derived from the safety argument of the system:

```yaml
/**:
  ros__parameters:
    object_detection_safety:
      confidence_threshold: 0.3     # the detector is operated at
      temporal_tolerance: 0.3       # three samples of a tracker running at 10 Hz
      safety_zone:
        ego:
          reaction_time: 0.8        # measured from the sensors to the brakes
        vehicle:
          max_speed: 14.0           # limits of the ODD
      limits:                       # example values, to be derived for each system
        - "exposure.coverage >= 0.99"
        - "exposure.max_interval <= 0.3"
        - "persistent_misses.upper_bound <= 0.01"
        - "persistent_ghosts.upper_bound <= 0.1"
```

## Validation

**Completeness of the safety zone.** The [tests](../autonomy_evaluation/tests/evaluations/perception/object_detection/test_safety_zone.py) simulate motions of the ego vehicle and of objects within their limits, mostly at full lock and full acceleration, and place 6,000 objects such that both collide. All of them are critical.

**Tightness of the safety zone.** [safety_zone.py](validation/safety_zone.py) compares the zone with all positions from which any of 20,000 × 20,000 pairs of simulated motions collide. The simulated area is a lower bound on the exact one, so the zone is at most that much too large:

| Ego vehicle | Object | Simulated | Safety zone | Ratio | Simulated positions left out by the safety zone | ... by the stopping distance |
| --- | --- | --- | --- | --- | --- | --- |
| 30 km/h | Oncoming car, 30 km/h | 12355 m² | 17032 m² | 1.38 | none | 84 % |
| 30 km/h | Crossing cyclist, 18 km/h | 4746 m² | 6217 m² | 1.31 | none | 61 % |
| 30 km/h | Crossing pedestrian, 5 km/h | 1568 m² | 2588 m² | 1.65 | none | 31 % |
| 30 km/h | Car ahead, 30 km/h | 12348 m² | 17032 m² | 1.38 | none | 78 % |
| 30 km/h | Parked car | 7023 m² | 9596 m² | 1.37 | none | 61 % |
| 15 km/h | Oncoming car, 15 km/h | 3847 m² | 5196 m² | 1.35 | none | 81 % |
| 15 km/h | Crossing cyclist, 18 km/h | 1541 m² | 1911 m² | 1.24 | none | 69 % |
| 15 km/h | Crossing pedestrian, 5 km/h | 623 m² | 949 m² | 1.52 | none | 36 % |

The zone is thus 1.2 to 1.7 times as large as needed at most, and complete, while the stopping distance alone leaves out 31 to 84 % of the critical positions.

**Grid solution.** [grid_solution.py](validation/grid_solution.py) computes the comparison [above](#closed-form-instead-of-a-grid).

**Temporal logic and bounds.** The episodes are tested against a literal evaluation of the formula on random signals, and the confidence bounds against the quantiles of the chi-squared and the beta distribution of SciPy.

**Sweep.** The outcome at each threshold is tested to equal a separate run at that threshold.

**Not validated yet** is how well the metrics predict the safety of the whole system. An experiment that tells would run detectors of a similar AP but different persistent misses in closed loop and compare the [criticality](IMPLEMENTATION.md#criticality) they lead to; [Liao et al. (2024)][liao2024] relate their measure to collisions in a similar way. The evaluation has also only been run on synthetic drives so far, not on a real detector.

## Checklist

[Hoss (2024)][hoss2024] lists the aspects that an evaluation has to state for its true positives, false positives and false negatives to be interpreted:

| Aspect | This evaluation |
| --- | --- |
| Area of validity of the reference | Wherever the dataset labels objects. There is no range limit: a critical object counts as far away as it is labeled. |
| Occlusions | Labels are taken as published. autonomy_datasets publishes lidar labels with at least one lidar point by default, so an object hidden from the lidar is not evaluated. |
| Reference hardware and labeling process | Those of the dataset or recording. |
| Relevant and no-test areas | The safety zone. Don't-care labels and bicycles in bike racks are left out, as in the benchmark. |
| Coordinate transformations | Predictions are transformed into the frame of the labels, and the ego vehicle by its own stamp. |
| Distance function | 2D distance of the centers, or overlapping footprints. |
| Matching of several objects | Greedy in descending order of confidence, compatible classes first. A prediction perceives a single object. |
| Corner cases | Duplicates, wrong classes and objects that are not evaluated are no ghosts; several predictions at one place are one ghost. |
| Temporal synchronization | Messages are matched by their stamp, within `sync_tolerance`. |
| Matching over time | Objects by the IDs of their labels, checked for jumps; ghosts by their motion over ground. |
| Incomplete tracks | An error ends once the object is no longer labeled or critical, and is not continued across sequences. |
| Latency | Not measured: a prediction is compared with the labels of the sample it was computed from. It is part of `ego.reaction_time`. |
| Uncertainty of states, existence and classes | Not considered, except for the confidence thresholds and labels of several possible classes. |

## Limitations

- **Objects that appear within the zone**, e.g. a child stepping out from between parked cars, are perceived too late by any detector. The evaluation counts them once they are labeled; only an adapted speed avoids the collision.
- **Unlabeled obstacles**, e.g. lost cargo, cannot be missed, and a prediction on one counts as a ghost. The labels should hold every kind of obstacle the detector reports.
- **The road is not considered.** A pedestrian behind a wall or a car on the other side of a guard rail is critical, too. This makes the evaluation stricter than necessary.
- **Collisions after the ego vehicle has stopped**, and those the ego vehicle causes by braking, are not covered.
- **The severity of an error** is not rated: an object is critical or not, however hard the ego vehicle has to brake because of the error.
- **Errors of the state** only show as far as `as_critical` and `distance_error` tell.
- **The response of the system** to a perceived object is assumed, not evaluated. The [driving behavior](IMPLEMENTATION.md#driving-behavior) evaluations rate it in closed loop.
- **Articulated vehicles** do not move as the single-track model describes; the trailer of a truck may swing out farther.
- **The labels limit the result**: without velocities, more objects are critical than necessary, and without persistent IDs, no duration can be told, see the [datasets](IMPLEMENTATION.md#3d-object-detection-safety).

## Related work

Recent work on the evaluation and validation of perception that is not implemented here, and what it means for this evaluation:

| Work | Contribution | For this evaluation |
| --- | --- | --- |
| [Kaul et al. (2026)][kaul2026], CARIAD and University of Freiburg | **Severity**: rates an error by the braking or steering it demands. Their reachability test over 5 s lets 98 % of the missed objects pass, while 65 to 93 % of the errors stay below the thresholds they choose for the effort. | The safety zone tells whether an error matters, not how much. How many errors it sorts out on real recordings has not been measured yet. |
| [Liao et al. (2024)][liao2024], DENSO, TU Munich and others | **Coverage**: a predicted box has to cover the object as seen from the ego vehicle and must not be farther away. In simulated valet parking with crossing pedestrians and 12 variants of a camera-based detector, the collision rate correlated most with the mean of this measure and the nuScenes detection score (0.93), less with the score alone (0.81) and the mAP (0.70). [Liao et al. (2026)][liao2026] extend the idea to cooperative and end-to-end driving. | `distance_error` rates the distance, not whether the box covers the object. The experiment is a template for the [validation](#validation) that is missing here. |
| [Jiang et al. (2026)][jiang2026], Virginia Tech | **Range**: the farthest distance at which detections are reliable, i.e. their score exceeds a threshold with a given probability. Shown for camera images in clear weather and in rain, by day and at night. | No metric here tells this distance. It could be compared with the reach of the safety zone. |
| [Nascimento et al. (2026)][nascimento2026], University of São Paulo and others | **Injected errors**: in 18,356 simulated drives over an intersection, about half of them with errors of the perception, missed objects raised the odds of a collision by a factor of 5.2 and phantoms by 2.2, permanent errors by 3.9 and intermittent ones by 2.3. | Supports rating misses and ghosts apart, and by their duration. The errors found by this evaluation could be injected in the same way. |
| [Gamerdinger et al. (2025)][gamerdinger2025], University of Tübingen | **Accidents**: compares on 159 simulated accidents how often criticality metrics rate the opponent as critical beforehand. Recommends combining metrics, or rating from the view of both vehicles. | The same test would show whether the safety zone holds each opponent in time. |
| [Werling et al. (2025)][werling2025], BMW, exida, Eracons and TU Munich | **Redundancy**: safety framework behind BMW's first level 3 system. Estimates the errors of each sensor channel including their uncertainty, and simulates the residual risk of the whole system, including common causes of failure. In their example of three sensors that fail independently, this takes about a hundredth of the data of a black-box test. | Each channel can be evaluated on its own, but not whether several fail together. |
| [Betschinske et al. (2025)][betschinske2025], TU Darmstadt and Continental | **Test effort**: reviews approaches to shorten the field tests that show the residual risk, planned by the same Poisson test as the [bounds](#how-much-the-evidence-shows-confidence-bounds) here. None of the approaches can replace field tests entirely. | Supports the need for long recordings. Sequential testing, one of these approaches, is not implemented. |

## References

- [Asarin et al. (2012)][asarin2012]: Parametric Identification of Temporal Properties. Runtime Verification 2011, LNCS 7186, pp. 147–160.
- [Betschinske et al. (2025)][betschinske2025]: Towards More Efficient Quantitative Safety Validation of Residual Risk for Assisted and Automated Driving. arXiv 2506.10363.
- [Certad et al. (2023)][certad2023]: Extraction of Road Users' Behavior From Realistic Data According to Assumptions in Safety-Related Models for Automated Driving Systems. arXiv 2307.16530.
- [Clopper and Pearson (1934)][clopper1934]: The Use of Confidence or Fiducial Limits Illustrated in the Case of the Binomial. Biometrika 26(4).
- [Deng et al. (2021)][deng2021]: Revisiting 3D Object Detection From an Egocentric Perspective. NeurIPS 2021.
- [Dokhanchi et al. (2018)][dokhanchi2018]: Evaluating Perception Systems for Autonomous Driving Using Quality Temporal Logic. Runtime Verification 2018, LNCS 11237, pp. 409–416.
- [Donzé and Maler (2010)][donze2010]: Robust Satisfaction of Temporal Logic over Real-Valued Signals. FORMATS 2010, LNCS 6246.
- [Gamerdinger et al. (2025)][gamerdinger2025]: Criticality Metrics for Relevance Classification in Safety Evaluation of Object Detection in Automated Driving. IEEE ICVES 2025, arXiv 2512.15181.
- [Garwood (1936)][garwood1936]: Fiducial Limits for the Poisson Distribution. Biometrika 28(3/4).
- [Hanley and Lippman-Hand (1983)][hanley1983]: If Nothing Goes Wrong, Is Everything All Right? JAMA 249(13).
- [Hekmatnejad et al. (2024)][hekmatnejad2024]: Formalizing and Evaluating Requirements of Perception Systems for Automated Vehicles Using Spatio-Temporal Perception Logic. The International Journal of Robotics Research 43(2).
- [Hoss (2024)][hoss2024]: Checklist to Define the Identification of TP, FP, and FN Object Detections in Automated Driving. arXiv 2308.07106.
- [IEEE 2846-2022][ieee2846]: Assumptions in Safety-Related Models for Automated Driving Systems.
- [ISO/TS 5083:2025][iso5083]: Road Vehicles – Safety for Automated Driving Systems – Design, Verification and Validation.
- [Jiang et al. (2026)][jiang2026]: Perception Characteristics Distance: Measuring Stability and Robustness of Perception System in Dynamic Conditions under a Certain Decision Rule. CVPR 2026, arXiv 2506.09217.
- [Kaul et al. (2026)][kaul2026]: Effort-Based Criticality Metrics for Evaluating 3D Perception Errors in Autonomous Driving. arXiv 2603.28029.
- [Koschi and Althoff (2020)][koschi2020]: Set-Based Prediction of Traffic Participants Considering Occlusions and Traffic Rules. IEEE Transactions on Intelligent Vehicles.
- [Liao et al. (2024)][liao2024]: USC: Uncompromising Spatial Constraints for Safety-Oriented 3D Object Detectors in Autonomous Driving. IEEE ITSC 2024, arXiv 2209.10368.
- [Liao et al. (2026)][liao2026]: Safety-Aligned 3D Object Detection: Single-Vehicle, Cooperative, and End-to-End Perspectives. arXiv 2604.03325.
- [Maler and Nickovic (2004)][maler2004]: Monitoring Temporal Properties of Continuous Signals. FORMATS/FTRTFT 2004.
- [Nascimento et al. (2026)][nascimento2026]: Injecting Hallucinations in Autonomous Vehicles: A Component-Agnostic Safety Evaluation Framework. IEEE Access, arXiv 2510.07749.
- [Neyman and Pearson (1933)][neyman1933]: On the Problem of the Most Efficient Tests of Statistical Hypotheses. Philosophical Transactions of the Royal Society A 231.
- [NVIDIA Halos SAFE][halos]: Technical brief, architecture.
- [Oboril et al. (2022)][oboril2022]: MTBF Model for AVs – From Perception Errors to Vehicle-Level Failures. arXiv 2205.02621.
- [Oksuz et al. (2018)][oksuz2018]: Localization Recall Precision (LRP): A New Performance Metric for Object Detection. ECCV 2018.
- [Schreier et al. (2023)][schreier2023]: On Offline Evaluation of 3D Object Detection for Autonomous Driving. ICCV Workshops 2023.
- [Topan et al. (2022)][topan2022]: Interaction-Dynamics-Aware Perception Zones for Obstacle Detection Safety Evaluation. IEEE Intelligent Vehicles Symposium 2022.
- [Topan et al. (2023)][topan2023]: Refining Obstacle Perception Safety Zones via Maneuver-Based Decomposition. IEEE Intelligent Vehicles Symposium 2023.
- [Werling et al. (2025)][werling2025]: Safety Integrity Framework for Automated Driving. arXiv 2503.20544.

[asarin2012]: https://doi.org/10.1007/978-3-642-29860-8_12
[betschinske2025]: https://arxiv.org/abs/2506.10363
[certad2023]: https://arxiv.org/abs/2307.16530
[clopper1934]: https://doi.org/10.1093/biomet/26.4.404
[deng2021]: https://arxiv.org/abs/2112.07787
[dokhanchi2018]: https://doi.org/10.1007/978-3-030-03769-7
[donze2010]: https://doi.org/10.1007/978-3-642-15297-9_9
[gamerdinger2025]: https://arxiv.org/abs/2512.15181
[garwood1936]: https://doi.org/10.1093/biomet/28.3-4.437
[halos]: https://docs.nvidia.com/halos-safe/technical-brief/our-architecture
[hanley1983]: https://doi.org/10.1001/jama.1983.03330370053031
[hekmatnejad2024]: https://doi.org/10.1177/02783649231223546
[hoss2024]: https://arxiv.org/abs/2308.07106
[ieee2846]: https://standards.ieee.org/ieee/2846/10831/
[iso5083]: https://www.iso.org/standard/81920.html
[jiang2026]: https://arxiv.org/abs/2506.09217
[kaul2026]: https://arxiv.org/abs/2603.28029
[koschi2020]: https://doi.org/10.1109/TIV.2020.3017385
[liao2024]: https://doi.org/10.1109/ITSC58415.2024.10919937
[liao2026]: https://arxiv.org/abs/2604.03325
[maler2004]: https://doi.org/10.1007/978-3-540-30206-3_12
[nascimento2026]: https://arxiv.org/abs/2510.07749
[neyman1933]: https://doi.org/10.1098/rsta.1933.0009
[oboril2022]: https://arxiv.org/abs/2205.02621
[oksuz2018]: https://arxiv.org/abs/1807.01696
[schreier2023]: https://doi.org/10.1109/ICCVW60793.2023.00441
[topan2022]: https://doi.org/10.1109/IV51971.2022.9827409
[topan2023]: https://doi.org/10.1109/IV55152.2023.10186702
[werling2025]: https://arxiv.org/abs/2503.20544
