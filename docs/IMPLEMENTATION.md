# Implementation Details

The evaluations of this repository are organized in three levels: an **area** of automated driving, the **evaluations** of the area, and the **metrics** of each evaluation, e.g. the area `perception`, its evaluation `object_detection_3d` and its metric `ap`. The results report the area of an evaluation as `area`.

| Area | Evaluation | Metrics, e.g. | Evaluates |
| --- | --- | --- | --- |
| [`perception`](#perception) | [`object_detection_3d`](#3d-object-detection) | `ap`, `ate`, `detection_score`, `operating_point` | 3D bounding-box object detection on the classes of `perception_msgs/ObjectClassification`, against ground truth |
| | [`object_detection_safety`](#3d-object-detection-safety) | `critical_recall`, `persistent_misses`, `persistent_ghosts` | what the errors of a 3D object detection mean for the safety of the ego vehicle relying on it |
| [`planning`](#planning) | [`trajectory_deviation`](#trajectory-deviation) | `displacement`, `lateral`, `consistency` | deviation of a planned or driven trajectory from a reference trajectory, e.g. how well the controller follows the plan |
| [`driving_behavior`](#driving-behavior) | [`criticality`](#criticality) | `collision`, `ttc`, `thw`, `pet` | how close the ego vehicle comes to colliding with other road users |
| | [`rule_compliance`](#rule-compliance) | `drivable_area`, `driving_direction`, `speed_limit` | whether the ego vehicle drives as the traffic rules allow |
| | [`progress`](#progress) | `distance`, `route` | whether the ego vehicle gets ahead along its route |
| | [`comfort`](#comfort) | `acceleration`, `jerk`, `yaw_rate` | how smoothly the ego vehicle drives |

The node runs the evaluations selected by `evaluation`: one by its name, e.g. `evaluation:=object_detection_3d`, all evaluations of an area by the name of the area, e.g. `evaluation:=driving_behavior`, or several as comma-separated list of both, e.g. `evaluation:=criticality,comfort`. The evaluations of a node are evaluated on the same samples, so they read an input of the same name from the same topic. Each evaluation keeps its own configuration, version and results, which it writes to a file of its own, e.g. `results_path:=/results/{evaluation}.json` with the name of each evaluation in place of `{evaluation}`. Any evaluation can run on a dataset or in closed loop, e.g. alongside a simulation, and the driving behavior evaluates whatever drives the ego vehicle, e.g. a whole automated driving stack, or a planner fed with the ground truth of a simulation instead of a perception.

## Perception

### 3D Object Detection

![Rviz Screenshot 3D Object Detection evaluation](./assets/3d-object-detection.png)

Evaluates 3D bounding boxes, e.g. detected in lidar point clouds, camera images or both, against the labels of a dataset. Predictions and labels are compared on the classes of [`perception_msgs/ObjectClassification`](https://github.com/ika-rwth-aachen/perception_interfaces/blob/main/perception_msgs/msg/ObjectClassification.msg), so a model can be evaluated on datasets of different class taxonomies. The metrics follow the [nuScenes detection benchmark](https://www.nuscenes.org/object-detection), which serves as reference; the evaluation is no implementation of the official nuScenes challenge and deviates from it as listed [below](#deviations-from-the-nuscenes-reference).

**Supported datasets:** every dataset of [autonomy_datasets](https://github.com/thinking-cars/autonomy_datasets) that publishes 3D object labels:

- [Waymo Open Dataset](https://github.com/thinking-cars/autonomy_datasets/blob/main/docs/IMPLEMENTATION.md#waymo-open-dataset)
- [nuScenes](https://github.com/thinking-cars/autonomy_datasets/blob/main/docs/IMPLEMENTATION.md#nuscenes-dataset)
- [MAN TruckScenes](https://github.com/thinking-cars/autonomy_datasets/blob/main/docs/IMPLEMENTATION.md#man-truckscenes-dataset)
- [NVIDIA PhysicalAI AV Dataset](https://github.com/thinking-cars/autonomy_datasets/blob/main/docs/IMPLEMENTATION.md#nvidia-physicalai-av-dataset)
- [DrivIng](https://github.com/thinking-cars/autonomy_datasets/blob/main/docs/IMPLEMENTATION.md#driving-dataset)
- [TUM Traffic](https://github.com/thinking-cars/autonomy_datasets/blob/main/docs/IMPLEMENTATION.md#tum-traffic-dataset)
- [Zenseact Open Dataset](https://github.com/thinking-cars/autonomy_datasets/blob/main/docs/IMPLEMENTATION.md#zenseact-open-dataset)
- [FZI-AURA](https://github.com/thinking-cars/autonomy_datasets/blob/main/docs/IMPLEMENTATION.md#fzi-aura-dataset)

| Topic | Type | Description |
| --- | --- | --- |
| `prediction` | `perception_msgs/ObjectList` | 3D objects detected by the system under test |
| `label` | `perception_msgs/ObjectList` | 3D object labels of the dataset; predictions in another frame are transformed into the frame of the labels with the transforms published on `/tf` and `/tf_static` |
| `label_meta_info` (optional) | `autonomy_datasets_msgs/ObjectListMetaInfo` | dataset annotations of the labels, subscribed next to `label` on `<label topic>/meta_info`; only read to recognize bike racks. Samples of a dataset that publishes no meta information are evaluated without it |

Metrics are computed based on the following assumptions:

- **Classes**: the evaluated classes are the classes of `perception_msgs/ObjectClassification`: `pedestrian`, `bicycle`, `motorcycle`, `car`, `utility`, `bus`, `animal`, `vru` and `micro`.
  - The classes of an object are the classes of its classifications that share the highest probability. A dataset that cannot tell which class an object has assigns all its possible classes with the same probability, e.g. Waymo a vehicle as `car`, `motorcycle`, `utility`, `bus` and `micro`. A detection usually has a single most probable class.
  - classes the message does not define, e.g. Waymo's signs, are evaluated as `UNKNOWN`.
  - `UNKNOWN` (definitely none of the defined classes) and `UNCLASSIFIED` (unknown classification, i.e. any class) are never evaluated. Predictions of neither evaluated class, e.g. barriers and traffic cones of a nuScenes-trained detector, are dropped.
- **Compatibility**: a prediction may only match a label if all its classes are possible classes of the label, e.g. a `utility` prediction matches a Waymo vehicle but not a nuScenes car. An `UNCLASSIFIED` label may be any class.
- **Positive and don't-care labels**: a label whose possible classes are all evaluated counts exactly once, as true positive or false negative. A label that may also be `UNKNOWN` or `UNCLASSIFIED` is a don't-care object: a prediction matched to it is ignored, and it is never a false negative. A label that can only be `UNKNOWN`, e.g. a nuScenes barrier, is matched by no prediction, so a `car` predicted on it is a false positive.
- **Evaluated classes**: classes that the labels of a dataset do not distinguish are evaluated together, as one class named after its members joined by `|`. All possible classes of a positive label end up in the same evaluated class, and the evaluated classes are derived from the labels of all evaluated samples, so the results of each scene use the same classes as the results of all samples. Each label and each detection of a single class therefore counts for exactly one evaluated class.

  <details>
  <summary>Evaluated classes per dataset</summary>

  | Dataset | Evaluated classes |
  | --- | --- |
  | nuScenes, MAN TruckScenes, Zenseact Open Dataset, FZI-AURA, DrivIng, TUM Traffic | one per class, e.g. `car`, `utility` (trucks, trailers, construction and emergency vehicles), `bus`, `pedestrian`, `bicycle`, `motorcycle`, `vru` (strollers, wheelchairs), `micro` (personal mobility), `animal` |
  | Waymo Open Dataset | `motorcycle\|car\|utility\|bus\|micro` (vehicles), `pedestrian\|vru` (pedestrians), `bicycle` (cyclists); its unknown objects, labeled `UNKNOWN` or `ANIMAL`, are don't-care |
  | NVIDIA PhysicalAI AV Dataset | `car`, `utility`, `bus`, `pedestrian\|vru` (persons and strollers), `bicycle\|motorcycle` (riders), `animal`; its other vehicles, labeled `UNKNOWN` or `MOTORCYCLE`, are don't-care |

  Objects that Zenseact Open Dataset flags as unclear and FZI-AURA objects of unknown categories are `UNCLASSIFIED`, hence don't-care. A dataset should only list several possible classes for objects whose class it systematically cannot tell, since a single such label joins its classes for the whole evaluation.

  </details>

- **Matching**: predictions, highest confidence first, each claim the nearest unclaimed compatible label whose 2D center distance on the ground plane is below the threshold of `{0.5, 1.0, 2.0, 4.0} meters`; of equally distant labels, positive ones are claimed first. For labels of a single class, this is the per-class matching of nuScenes. A true positive belongs to the evaluated class of its label, a false positive counts against the evaluated class of each of its classes.
- **Detection range**: labels and predictions are only considered within the range of their classes. An object of several possible classes uses the largest of their ranges, an `UNCLASSIFIED` label the largest of all.

  <details>
  <summary>Per-class detection range</summary>

  - Car, Utility, Bus: `< 50 m`
  - Pedestrian, Bicycle, Motorcycle: `< 40 m`
  - VRU, Micro, Animal: `< 40 m` (not evaluated by nuScenes, ranged like pedestrians)

  </details>

- **Bike racks**: bicycles and motorcycles are removed from predictions and labels if their center falls inside the footprint of a bike rack. Bike racks are recognized by their `original_class` (`static_object.bicycle_rack`) in the optional label meta information, as published for nuScenes and MAN TruckScenes.
- **Average precision**: for each match threshold, the average precision (`ap`) is calculated by integrating the recall-precision curve for recalls **and** precisions `> 0.1` (points at or below either threshold are excluded). The mean average precision (mAP) is the average over match thresholds and evaluated classes with labels; an evaluated class without labels has no AP, so its predictions do not dilute the mAP. Evaluated classes with labels that the model never predicts count with AP 0.
- **True positive metrics** (`ate`, ...) are calculated using a match threshold of `2.0 m`. The velocity error `ave` is only computed against labels whose velocity is set: `perception_msgs` marks a state entry that is not set with `CONTINUOUS_STATE_COVARIANCE_INVALID` on the diagonal of the state covariance. Without any label with velocity, `ave` is unavailable.
- **Operating point**: a system using the detector receives its predictions above a confidence threshold, each alike, while the AP averages over all thresholds and hardly changes with false positives of low confidence. `operating_point` therefore counts the true positives (TP), the false positives (FP) and the false negatives (FN), i.e. the labels no prediction matches, among the predictions that reach the configured confidence thresholds, with the match threshold of the TP metrics, and reports the precision `TP / (TP + FP)`, the recall `TP / (TP + FN)`, their harmonic mean F1 and the false positives per frame, i.e. per evaluated sample. The values over all classes are computed from the total numbers, in which each object counts once. Unlike for the AP, predictions of a class without labels count, as false positives.
- **Confidence sweep**: as the most confident predictions are matched first, leaving out those below a threshold changes no other match, so one run of a detector with a low threshold holds its outcome at every higher one, exactly as if it had been run with it. `confidence_sweep` reports the outcome in steps of the threshold and the threshold of the largest F1 score, over all classes and per class. F1 weights a false positive like a false negative; for the trade-off between missed objects and ghosts that matter to the ego vehicle, see [3D Object Detection Safety](#3d-object-detection-safety). A threshold chosen on the samples it is evaluated on is optimistic, so the performance should be reported on others.
- **Detection score**: `(5·mAP + Σ max(1−m{metric},0)) / (5 + number of TP metrics)` over the available TP metrics `ate`, `ase`, `aoe` and `ave`, i.e. the formula of the nuScenes detection score (NDS) without the attribute error.

#### Deviations from the nuScenes reference

- **Classes**: the classes of `perception_msgs/ObjectClassification` replace the 10 nuScenes detection classes, e.g. trucks, trailers and construction vehicles are evaluated together as `utility`, barriers and traffic cones are not evaluated, and strollers, wheelchairs, personal mobility devices, animals and emergency vehicles are. Classes without labels in the evaluated samples are skipped instead of entering the mean with AP 0.
- **Attributes**: `perception_msgs/Object` cannot carry attributes, so the attribute error `aae` is not evaluated and the detection score is not comparable to the official NDS.
- **Velocities**: as nuScenes skips labels whose velocity cannot be determined, the velocity error skips labels whose velocity is not marked as set in their state covariance. Without any such label, `ave` is left out of the detection score instead of counting as error 1.
- **Label filters**: the evaluation does not filter labels by their number of points. autonomy_datasets publishes lidar labels with at least `min_lidar_points_in_bbox` lidar points (default `1`), so labels that only radar points fall into are missing. Bike racks are only known if their labels are published, and their footprint is checked in 2D.
- **Ranges** are measured from the origin of the frame the labels are given in, e.g. the lidar, instead of the ego vehicle.
- **TP errors** are interpolated over the recall of all predictions instead of over their confidence.
- The number of predictions per sample is not limited.

#### Configuration

The evaluation is configured by the entries below (see [Configuration](#configuration)), e.g. in a parameter file passed via the `config` launch argument. All metrics are selected by default; a selected `detection_score` computes the AP and TP errors it combines, but only reports them if they are selected themselves.

| Entry | Default | Description |
| --- | --- | --- |
| `metrics` | `[num_labels, num_predictions, ap, ate, ase, aoe, ave, detection_score, operating_point, confidence_sweep]` | selected metrics, see the output metrics below |
| `class_ranges.{class}` | `40.0`, `50.0` for `car`, `utility`, `bus` | maximum distance in meters from the origin of the label frame up to which objects of the class are evaluated |
| `bike_rack_filtered_classes` | `[bicycle, motorcycle]` | classes removed inside the footprint of a bike rack |
| `tp_metric_threshold` | `2.0` | match threshold in meters of the TP errors, the operating point, the confidence sweep and the visualization |
| `min_recall` | `0.1` | recall at or below which P-R points are excluded from the AP and TP errors are not averaged |
| `ap.matching_thresholds` | `[0.5, 1.0, 2.0, 4.0]` | match thresholds in meters the AP is computed at |
| `ap.min_precision` | `0.1` | precision at or below which P-R points are excluded from the AP |
| `detection_score.map_weight` | `5.0` | weight of the mAP relative to each TP error in the detection score |
| `operating_point.confidence_threshold` | `0.0` | confidence, i.e. `existence_probability`, below which predictions are left out of the operating point and the visualization; `0.0` keeps all published predictions |
| `operating_point.class_confidence_thresholds.{class}` | `0.0` | the same for the predictions of a class, in addition; a prediction of several classes must reach the threshold of any of them |
| `confidence_sweep.thresholds` | `[0.1, 0.2, ..., 0.9]` | confidence thresholds the outcome over all classes is reported at |
| `max_sample_interval` | `1.0` | seconds between two consecutive samples beyond which they belong to different sequences |

```yaml
/**:
  ros__parameters:
    object_detection_3d:
      metrics: [ap, ate]  # compute and report the average precision and the translation error only
      ap:
        matching_thresholds: [1.0, 2.0]
```

```yaml
/**:
  ros__parameters:
    object_detection_3d:
      operating_point:
        confidence_threshold: 0.3  # the detector is operated at
        class_confidence_thresholds:
          pedestrian: 0.4
```

<details>
<summary>Output metrics</summary>

The results hold the `metrics` over all evaluated samples and, under `scenes`, the `num_samples`, `sample_ids` and `metrics` of each scene. Each metric holds its aggregated value under `_value_`, next to its sub-metrics per match threshold or per evaluated class `{class}`, e.g. `car` or `pedestrian|vru`. Only the selected metrics are reported.

| Metric | Description |
| - | - |
| `_value_` | Detection score (see `detection_score`) while it is computed, `null` otherwise. |
| `num_labels._value_` | Number of positive labels, i.e. without don't-care labels. |
| `num_labels.{class}._value_` | Number of positive labels of the class, for every evaluated class with labels or predictions. A class with predictions but `0` labels has no AP and TP errors, so its predictions do not enter the metrics. |
| `num_labels.{class}.{classes}` | Number of positive labels of the class by their possible classes `{classes}`, joined by `\|`, e.g. NVIDIA's persons as `pedestrian\|vru` and its strollers as `vru` within `pedestrian\|vru`. |
| `num_predictions._value_` | Number of predictions of an evaluated class. |
| `num_predictions.{class}` | Number of predictions of the class, for every evaluated class with labels or predictions; a prediction of classes of several evaluated classes counts for each of them. A class with labels but `0` predictions counts with AP 0. |
| `ap._value_` | Mean average precision over all match distance thresholds and all evaluated classes with labels, `null` without labels. |
| `ap.classes.{class}` | Mean average precision of the class over all match distance thresholds. |
| `ap.dist_{threshold}._value_` | Mean average precision over all evaluated classes with labels, with a maximum match distance of `{threshold}` meters (`0.5`, `1.0`, `2.0`, `4.0`). |
| `ap.dist_{threshold}.classes.{class}` | Average precision of the class with a maximum match distance of `{threshold}` meters. |
| `ate._value_`, `ate.{class}` | Average translation error as Euclidean distance in meters, mean over the evaluated classes with labels and per class. |
| `ase._value_`, `ase.{class}` | Average scale error as `1 - IoU` after aligning centers and orientation. |
| `aoe._value_`, `aoe.{class}` | Average orientation error as smallest yaw angle difference between prediction and ground truth in radians. |
| `ave._value_`, `ave.{class}` | Average velocity error as absolute velocity error in `m/s`, `null` for a class without labels with velocity and as mean if no label has a velocity. |
| `detection_score._value_` | Detection score combining the mAP and the available mean TP errors with weights 5-1-1-1-1, normalised by the sum of the weights: `(5·mAP + Σ max(1−mTP,0)) / (5 + number of TP errors)`, `null` without labels. |
| `operating_point._value_` | F1 score over all classes at the configured confidence thresholds, `null` without labels and predictions. |
| `operating_point.{precision,recall,f1,fp_per_frame}._value_`, `….{class}` | Precision, recall, F1 score and false positives per evaluated sample, over all classes and per class. The precision is `null` without predictions, the recall without labels. |
| `operating_point.{tp,fp,fn}._value_`, `….{class}` | Number of true positives, false positives and false negatives, in total and per class. A false positive of classes of several evaluated classes counts for each of them, but once in total. |
| `confidence_sweep._value_` | Largest F1 score over all classes that any confidence threshold reaches, `null` if no prediction matches a label. |
| `confidence_sweep.confidence_threshold._value_`, `….{class}` | Confidence threshold of the largest F1 score, for all classes together and for each class on its own. |
| `confidence_sweep.{f1,precision,recall,fp_per_frame}._value_`, `….{class}` | Outcome at these thresholds. |
| `confidence_sweep.at_{threshold}._value_`, `….{precision,recall,fp_per_frame}` | F1 score, precision, recall and false positives per evaluated sample over all classes at a confidence threshold, e.g. `at_0.5`. |

The TP errors and the operating point are measured with a maximum match distance of 2 meters; the means of the TP errors skip `null` classes.

</details>

### 3D Object Detection Safety

Rates what the errors of a 3D object detection mean for the safety of the ego vehicle that relies on it, e.g. an automated driving system in its deployment: whether it perceives the objects it could collide with before it comes to a stop, how long it misses them, and how often it reports ghosts there. The method, its assumptions and their sources, its validation and its limitations are documented in **[Safety of a 3D Object Detection](DETECTION_SAFETY.md)**; this section lists what is needed to run it.

| Topic | Type | Role | Description |
| --- | --- | --- | --- |
| `prediction` | `perception_msgs/ObjectList` | evaluated | 3D objects detected by the system under test |
| `label` | `perception_msgs/ObjectList` | reference | 3D object labels; the IDs should follow the objects over the samples, and their velocities be set |
| `ego_data` | `perception_msgs/EgoData` | context | state of the ego vehicle, i.e. its pose, extent and velocity; transformed into the frame of the labels with the transforms published on `/tf` and `/tf_static` |
| `label_meta_info` (optional) | `autonomy_datasets_msgs/ObjectListMetaInfo` | reference | as for the [3D object detection](#3d-object-detection) |

```bash
ros2 launch autonomy_evaluation autonomy_evaluation.launch.py \
  evaluation:=object_detection_safety \
  prediction:=/object_list/prediction \
  label:=/object_list/lidar_01 \
  ego_data:=/ego_data \
  request_samples:=/datasets/request_samples \
  config:=/path/to/config.yaml \
  results_path:=/results/{evaluation}.json
```

Both evaluations of a detection run together with `evaluation:=perception`, which also requires `ego_data`. The classes, the positive and don't-care labels, the compatibility and the bike racks are those of the [3D object detection](#3d-object-detection), but no detection range applies: a critical object counts as far away as it is labeled.

**Supported datasets:** every dataset of [autonomy_datasets](https://github.com/thinking-cars/autonomy_datasets) that publishes 3D object labels and the ego vehicle. What can be told depends on the labels:

| Dataset | Velocity of the labels | IDs of the labels | Consequence |
| --- | --- | --- | --- |
| nuScenes | set | follow the objects | all metrics |
| MAN TruckScenes, NVIDIA PhysicalAI AV Dataset, DrivIng, FZI-AURA | not set | follow the objects | all metrics, but every object may have any speed up to that of its type, so many more of them are critical: the zone of a parked car is about 2.8 times as large at 30 km/h |
| Waymo Open Dataset | not set | assigned anew in each sample | only the metrics of single samples, i.e. `critical_recall`, `critical_ghosts` and `distance_error`; `exposure.num_id_jumps` reports the IDs |
| Zenseact Open Dataset | not set | single annotated frames | only the metrics of single samples |
| TUM Traffic | - | - | not supported, as its sensors are stationary and there is no ego vehicle |

With `visualize:=true`, the node publishes the critical objects by whether they are perceived on `~/critical_perceived` and `~/critical_missed`, and the critical ghosts on `~/critical_ghosts`, as `perception_msgs/ObjectList` in the frame of the labels, which RViz shows with [object_detection_safety.rviz](../autonomy_evaluation/config/object_detection_safety.rviz).

| Entry | Default | Description |
| --- | --- | --- |
| `metrics` | `[exposure, critical_recall, critical_ghosts, persistent_misses, persistent_ghosts, distance_error, confidence_sweep]` | selected metrics, see the output metrics below |
| `confidence_threshold`, `class_confidence_thresholds.{class}` | `0.0` | confidence, i.e. `existence_probability`, below which predictions are left out, in general and of a class in addition |
| `matching_threshold` | `2.0` | 2D center distance in meters below which a prediction matches or lies on an object, or two ghosts are the same |
| `bike_rack_filtered_classes` | `[bicycle, motorcycle]` | classes removed inside the footprint of a bike rack |
| `temporal_tolerance` | `0.5` | seconds a critical object may be missed or a critical ghost may last, which add to `safety_zone.ego.reaction_time` |
| `statistical_confidence` | `0.95` | confidence of the bounds of the rates and shares |
| `safety_zone.{ego,vehicle,cyclist,pedestrian}.{limit}` | see [Assumed limits](DETECTION_SAFETY.md#assumed-limits) | limits of the motion of the ego vehicle and of each type of road user, **to be reviewed for each vehicle and operational design domain** |
| `safety_zone.time_step` | `0.1` | seconds between the times the areas both may occupy are compared at |
| `confidence_sweep.thresholds` | `[0.1, 0.2, ..., 0.9]` | confidence thresholds the safety is reported at |
| `confidence_sweep.max_recall_loss` | `0.01` | critical recall the recommended threshold may lose compared with the configured ones |
| `max_sample_interval`, `max_jump_speed` | `1.0`, `100.0` | when samples belong to different sequences, see [Sequences of samples](#sequences-of-samples) |

<details>
<summary>Output metrics</summary>

The evaluation reports no overall value, i.e. `_value_` is `null`, as missed objects and ghosts are no equal errors. `{class}` is an evaluated class as for the 3D object detection; ghosts of no evaluated class are listed as `unknown`.

| Metric | Description |
| - | - |
| `exposure._value_` | Evaluated time in hours: each sample with velocity of the ego vehicle counts for the sampling period of its sequence. |
| `exposure.num_samples`, `exposure.coverage` | Number of samples with velocity of the ego vehicle, and their share of all samples. |
| `exposure.max_interval` | Longest interval between two samples of a sequence in seconds, e.g. because the detector skipped some. |
| `exposure.num_id_jumps` | How often the ID of a critical label moved on to another object, i.e. moved farther than the object can. |
| `critical_recall._value_`, `critical_recall.classes.{class}` | Share of the critical objects over all samples that a prediction of any class lies on, `null` without any. |
| `critical_recall.as_critical` | Share of the critical objects whose prediction is critical, too. |
| `critical_recall.same_class` | Share of the critical objects that are perceived as one of their classes. |
| `critical_recall.{num_critical,num_missed}._value_`, `….{class}` | Number of critical objects over all samples, and of those not perceived. |
| `critical_recall.share_critical` | Share of the positive labels that are critical. |
| `critical_ghosts._value_`, `critical_ghosts.classes.{class}` | Critical ghosts per evaluated sample. |
| `critical_ghosts.{num_critical,num_ghosts}` | Number of critical ghosts and of all ghosts over all samples. |
| `persistent_misses._value_`, `persistent_ghosts._value_` | Critical objects missed, or critical ghosts lasting, for longer than `temporal_tolerance`, per hour; `null` without any sequence of samples. |
| `….upper_bound` | Upper confidence bound on this rate. |
| `….num_events._value_`, `….num_events.{class}` | Number of these errors. |
| `….longest` | Duration of the longest miss or ghost in seconds, also if it is tolerated. |
| `….events` | The up to 20 longest of these errors, each with the `scene_id`, `sample_id` and `stamp` it starts at, the `object_id` and `classes` of its label, `null` and those of the prediction for a ghost, and its `duration` in seconds. |
| `persistent_misses.objects._value_`, `….lower_bound`, `….num_objects` | Share of the critical objects that are never missed for longer than tolerated, its lower confidence bound, and the number of critical objects. |
| `distance_error._value_`, `….mean`, `….max` | Error of the distance between the footprints of the ego vehicle and the perceived critical objects in meters, positive if an object is closer than it is perceived: the value 95 % of them do not exceed, the mean and the largest one. |
| `confidence_sweep._value_` | Recommended confidence threshold: the highest one that costs at most `max_recall_loss` of the critical recall and at which no further object is missed for longer than tolerated. |
| `confidence_sweep.at_{threshold}._value_`, `….{critical_ghosts,persistent_misses,persistent_ghosts}` | Critical recall, critical ghosts per evaluated sample and both rates per hour at a confidence threshold. |

</details>

## Planning

### Trajectory Deviation

Compares two trajectories of the ego vehicle, an evaluated and a reference trajectory, each read from an input and taken from the source configured for it, which also determines the type of its messages:

- `planned`: the `trajectory_planned` of a `perception_msgs/EgoData`, whose states are stamped with the times they are planned for;
- `driven`: the states that `perception_msgs/EgoData` messages report at the following samples of the same sequence;
- `trajectory`: a `trajectory_planning_msgs/Trajectory` of [planning_interfaces](https://github.com/ika-rwth-aachen/planning_interfaces), as a planner publishes it, whose sample points are reached at the stamp of the message plus their time `T`.

By the sources and the topics of both inputs, one evaluation answers several questions:

| Question | `evaluated` | `evaluated_source` | `reference` | `reference_source` |
| --- | --- | --- | --- | --- |
| How well does the controller follow the plan? | ego data of the system under test | `driven` | same topic, or the trajectory of the planner | `planned`, or `trajectory` |
| How far does a planner deviate from a ground truth, e.g. a recorded human driver (open loop)? | ego data or trajectory of the system under test | `planned` or `trajectory` | ego data of the ground truth | `driven` |
| How far do two planners deviate from each other? | ego data or trajectory of the first planner | `planned` or `trajectory` | ego data or trajectory of the second planner | `planned` or `trajectory` |

| Topic | Type | Role | Description |
| --- | --- | --- | --- |
| `evaluated` | `perception_msgs/EgoData`, or `trajectory_planning_msgs/Trajectory` for source `trajectory` | evaluated | ego vehicle or plan whose trajectory is evaluated |
| `reference` | `perception_msgs/EgoData`, or `trajectory_planning_msgs/Trajectory` for source `trajectory` | reference | ego vehicle or plan whose trajectory is the reference, not read by `consistency`; may be the same topic as `evaluated` |

```bash
# how well the controller follows the plan of a stack that publishes its planned trajectory with its ego data
ros2 launch autonomy_evaluation autonomy_evaluation.launch.py \
  evaluation:=trajectory_deviation \
  evaluated:=/localization/ego_state_estimation/ego_data \
  reference:=/localization/ego_state_estimation/ego_data \
  config:=/config/controller.yml  # trajectory_deviation: {evaluated_source: driven, reference_source: planned}

# the same against the trajectory the planner publishes for the rear axle in the frame of the vehicle, e.g. base_link
ros2 launch autonomy_evaluation autonomy_evaluation.launch.py \
  evaluation:=trajectory_deviation \
  evaluated:=/localization/ego_state_estimation/ego_data \
  reference:=/planning/trajectory_optimization/trajectory \
  config:=/config/controller.yml  # trajectory_deviation: {evaluated_source: driven, reference_source: trajectory,
                                  #   fixed_frame: map, base_link_to_geometric_center: [1.4895, 0.0]}
```

Metrics are computed based on the following assumptions:

- **Poses** are those of the geometric center, i.e. the position of a state moved by the `translation_to_geometric_center` of its reference point, the velocity is the longitudinal velocity of a state. A trajectory has velocities only if all its states set them.
- **Trajectory messages** name no reference point: their sample points are taken to describe the origin of `base_link`, the reference point of the vehicle following [REP 105](https://www.ros.org/reps/rep-0105.html), e.g. its rear axle, whatever frame they are given in, and are moved by `base_link_to_geometric_center`, the translation from there to the geometric center along and across the heading, e.g. `[1.4895, 0.0]` for a vehicle whose `EgoData` has that `translation_to_geometric_center` from its rear axle. The value applies to every input with source `trajectory`, as both describe the same vehicle. The heading is that of the sample points; a `REFERENCE` trajectory has none and heads along its direction of travel, opposite to it at a negative velocity, keeps its heading while it stands, and heads along the x axis of its frame if it does not move at all.
- **Planned trajectories** need at least two states or sample points with strictly increasing times; a trajectory whose states are not stamped is not compared. **Driven trajectories** run through the states of the samples of a sequence, so the last sample of a sequence has none.
- **Frames**: all trajectories are compared in `fixed_frame`, else in the frame of `reference`; a trajectory in another frame is transformed with the transform tf2 holds at the stamp of its message, so the frame compared in must be fixed, e.g. `map`. With a `trajectory` source, `fixed_frame` must be set, as planners often publish in the frame of the vehicle, e.g. `base_link`. The planned trajectories of `consistency` are compared in `fixed_frame` too, else taken to be in the same frame.
- **Comparison**: at each sample, both trajectories are interpolated linearly every `time_step` from the stamp of the sample on, within the `horizon` and the time both cover. At each of these times, the evaluated pose deviates from the reference pose by its `displacement`, its `longitudinal` and `lateral` displacement along and across the heading of the reference, positive ahead and to the left, its `heading`, and its `velocity`, positive if faster. A metric is averaged over the compared times of a sample, and then over the compared samples, e.g. the average displacement error (ADE); the final displacement error (FDE) is the displacement at the last compared time of a sample.
- **Consistency**: each planned trajectory of `evaluated` is compared with the one it planned at the previous sample of the sequence, likewise.

#### Configuration

| Entry | Default | Description |
| --- | --- | --- |
| `metrics` | `[displacement, longitudinal, lateral, heading, velocity, consistency]` | selected metrics |
| `evaluated_source`, `reference_source` | `planned`, `driven` | whether the trajectory of each input is the one `planned` in its `EgoData`, the one `driven`, or a `trajectory` message |
| `fixed_frame` | `""` | fixed frame the trajectories are compared in, e.g. `map`; the frame of `reference` if empty; required with a `trajectory` source |
| `base_link_to_geometric_center` | `[0.0, 0.0]` | translation `[x, y]` in meters from the origin of `base_link`, the point of the vehicle that the sample points of `trajectory` messages describe, e.g. the rear axle, to the geometric center |
| `horizon` | `5.0` | seconds after each sample over which the trajectories are compared |
| `time_step` | `0.1` | seconds between the compared times |
| `displacement.horizons` | `[1.0, 3.0]` | seconds after the sample at which the displacement is reported on its own |
| `displacement.miss_threshold` | `2.0` | displacement in meters beyond which a sample misses the reference |
| `max_sample_interval` | `1.0` | seconds between two consecutive samples beyond which they belong to different sequences |
| `max_jump_speed` | `100.0` | speed in `m/s` beyond which the position jumps between two consecutive samples, e.g. a teleport, which then belong to different sequences |

<details>
<summary>Output metrics</summary>

The top-level `_value_` is the average displacement error. A value that cannot be computed, e.g. without any compared sample, is `null`.

| Metric | Description |
| - | - |
| `displacement._value_`, `displacement.final` | Average (ADE) and final (FDE) displacement error in meters. |
| `displacement.max` | Largest displacement in meters. |
| `displacement.at_{horizon}s` | Displacement at each of `horizons`, e.g. `at_1s`, averaged over the samples compared up to that time. |
| `displacement.miss_rate` | Share of the compared samples whose largest displacement exceeds `miss_threshold`. |
| `displacement.coverage` | Share of the samples that were compared. |
| `{longitudinal,lateral}._value_`, `{longitudinal,lateral}.mean` | Mean absolute and mean signed displacement along and across the heading of the reference in meters. |
| `{longitudinal,lateral}.max_abs`, `{longitudinal,lateral}.rms` | Largest absolute and root mean square displacement along and across the heading over all compared times. |
| `heading._value_`, `heading.final`, `heading.max_abs` | Mean absolute heading deviation in radians, the same at the last compared time, and the largest. |
| `velocity.{_value_,mean,max_abs,rms}` | Like `longitudinal`, of the velocity in `m/s`, over the samples at which both trajectories have velocities. |
| `consistency._value_`, `consistency.max` | Mean and largest displacement between consecutive planned trajectories of `evaluated` in meters. |
| `consistency.coverage` | Share of the pairs of consecutive samples that were compared. |

</details>

## Driving Behavior

Evaluates the ego vehicle a system under test drives, e.g. an automated driving stack or a planner in a closed-loop simulation, by its behavior over the whole run: its criticality towards the other road users, i.e. how close it comes to colliding with them or does, its compliance with the traffic rules, i.e. whether it stays on the road, drives in the direction of travel and keeps the speed limit, its progress, i.e. whether it gets ahead along its route, and its comfort, i.e. how smoothly it drives.

The area holds four evaluations: [Criticality](#criticality), [Rule Compliance](#rule-compliance), [Progress](#progress) and [Comfort](#comfort). As they evaluate the same run of the same ego vehicle, they usually run together in one node, all of them with `evaluation:=driving_behavior` or some of them, e.g. `evaluation:=criticality,comfort`; the `metrics` entry of each evaluation selects its metrics, e.g. `[collision, ttc]` of `criticality`.

| Topic | Type | Role | Description |
| --- | --- | --- | --- |
| `ego_data` | `perception_msgs/EgoData` | evaluated | state of the ego vehicle |
| `objects` | `perception_msgs/ObjectList` | context | other road users, only read by `criticality`; objects in another frame than `ego_data` are transformed into its frame with the transforms published on `/tf` and `/tf_static` |
| `route` (optional) | `route_planning_msgs/Route` | context | route planned for the ego vehicle, only read by the `route` metric of `progress`; every sample is passed the latest route message, as the route is planned independently of the samples; without route message, the `route_planned` of `ego_data` is the route |
| `map` (optional) | Lanelet2 map | context | lanes of the current scene, read by the `collision` and `thw` metrics of `criticality` and by `rule_compliance` from the parameters of the node set as `map_server` (see below); used while given in the frame of `ego_data`; without map, both criticality metrics fall back to heuristics and the rules are not checked |

The samples usually come from a recorded simulation run, which [autonomy_datasets](https://github.com/thinking-cars/autonomy_datasets) replays with the dataset as sample source, so that they are attributed to the scenes of the recordings and the evaluation ends with the last sample. With `sample_source:=external`, e.g. evaluating a running simulation live, the simulation separates its scenarios into scenes by calling the `~/next_scene` service of the node between two of them, and the run ends once it calls the `~/finish` service. Every metric over time is computed per contiguous sequence of samples (see [Sequences of samples](#sequences-of-samples)), and gaps of missing samples are reported under `sampling`.

The Lanelet2 map is read like the [lanelet2_map_server](https://github.com/openads-project/lanelet2_map_server) distributes it and like [autonomy_datasets](https://github.com/thinking-cars/autonomy_datasets) publishes the map of each scene: from the parameters `map_contents` (OSM XML), `origin_lat`, `origin_lon` and `map_frame_id` of the node named by the `map_server` parameter of the evaluation node, e.g. `map_server:=/datasets`. The map is loaded once the map server is available and whenever these parameters change, e.g. when the dataset continues with a scene recorded elsewhere. Routing and traffic rules are those of vehicles in Germany, the default of Lanelet2.

With `visualize:=true`, the node publishes the road users behind the criticality of each sample as `perception_msgs/ObjectList` in the frame of the ego vehicle, which RViz shows with [driving_behavior.rviz](../autonomy_evaluation/config/driving_behavior.rviz): the colliding road users on `~/colliding_objects`, those with a time to collision within the horizon on `~/approaching_objects`, and the road user the ego vehicle follows on `~/lead_vehicle`. Each is only published while its metric is computed. With `rviz:=false`, the launch file opens no RViz of its own, e.g. for the RViz of a closed-loop simulation to show them next to its other topics.

All evaluations of the driving behavior are computed based on the following assumptions:

- **Footprints**: every road user is a rectangle on the ground plane around its geometric center, which is the position of its state moved by the `translation_to_geometric_center` of its reference point, rotated by its yaw. The ego vehicle has the `length` and `width` of its `EgoData`, an object the extent of its state; an object whose state model has no extent is a point.
- **Road users**: all objects are considered, whatever their class. A simulation listing the ego vehicle among the objects names its ID in `ego_object_id`, so that it is left out of them.
- **Velocities** are given along the heading and across it, as the `perception_msgs` state models define them, and are velocities over ground. An object whose velocity is not set stands still; the ego vehicle without velocity has no time to collision and no time headway.
- **Set entries**: a state entry that `perception_msgs` marks as not set, i.e. `CONTINUOUS_STATE_COVARIANCE_INVALID` on the diagonal of the state covariance, is unavailable. A state without covariance has all its entries set.

Each evaluation of the driving behavior is configured on its own (see [Configuration](#configuration)), e.g. by the entries:

| Entry | Default | Description |
| --- | --- | --- |
| `metrics` | all metrics of the evaluation | selected metrics, e.g. `[collision, ttc]` of `criticality` |
| `ego_object_id` | `-1` | only `criticality`: ID of the ego vehicle among the objects, which is left out of them; `-1` if the objects do not contain it |
| `max_sample_interval` | `1.0` | seconds between two consecutive samples beyond which they belong to different sequences |
| `max_jump_speed` | `100.0` | speed in `m/s` beyond which the position jumps between two consecutive samples, e.g. a teleport, which then belong to different sequences |

```yaml
/**:
  ros__parameters:
    criticality:
      metrics: [collision, ttc]  # compute and report the collisions and the time to collision only
      ego_object_id: 0  # the simulation lists the ego vehicle as object 0
      ttc:
        exposure_threshold: 1.5
    comfort:
      metrics: [jerk]
```

Each evaluation writes results of its own, e.g. `criticality.json`, which hold its `metrics` over all evaluated samples and, under `scenes`, those of each scene. Each metric holds its aggregated value under `_value_`, next to its sub-metrics. A value that cannot be computed, e.g. a jerk of single samples, is `null`. The evaluations of the driving behavior report no overall value, so the top-level `_value_` is `null`.

### Criticality

How close the ego vehicle comes to colliding with the other road users, or does. The criticality metrics follow the definitions of the review of [Westhofen et al. (2023), Criticality Metrics for Automated Driving](https://doi.org/10.1007/s11831-022-09788-7), the classification of collisions follows [nuPlan](https://nuplan-devkit.readthedocs.io/en/latest/metrics_description.html), the classification of encounters the conflict types of the [Surrogate Safety Assessment Model (SSAM)](https://www.fhwa.dot.gov/publications/research/safety/08051/).

- **Collisions**: the ego vehicle collides with a road user while their footprints overlap; an overlap over consecutive samples is one collision. Each collision is classified at its first sample like the collision types of nuPlan, by the side of the first sample at which the footprints overlap by an area if they only touch at first: `stopped_ego` if the ego vehicle stands still (not at fault), else `stopped_object` if the other road user stands still (at fault), else by the side of the ego vehicle closest to the overlap: `active_front` (at fault), `active_rear` (not at fault) or `active_lateral`. Whether the ego vehicle is at fault for a lateral collision depends on which road user left its lane: with the Lanelet2 map, like in nuPlan, the ego vehicle is at fault if it covers several lanes or leaves the lanes, i.e. if it drives along no lanelet or a corner of its footprint lies outside the lanelet it drives along and the lanelets directly before and after it; without map, this stays undetermined.
- **Time to collision** (TTC): both the ego vehicle and every road user keep their velocity and yaw; the TTC to a road user is the time until their footprints overlap, stepped through the horizon at `time_step` and refined by bisection. The TTC of the ego vehicle at a sample is the smallest TTC to any road user within the horizon. The time exposed (TET) and the time integrated (TIT) follow [Minderhoud and Bovy (2001)](https://doi.org/10.1016/S0001-4575(00)00019-1) for the ego vehicle: TET is the time its TTC stays below `exposure_threshold` (TTC*), TIT integrates `TTC* − TTC` over that time. Each sample counts for the sampling period of its sequence. `exposure_threshold` is a parameter of these metrics, not a limit the ego vehicle passes or fails.
- **Time headway** (THW): the road user the ego vehicle follows is the closest one ahead in its lane, up to `max_distance`. With the Lanelet2 map, the lane is the lanelet the ego vehicle drives along, i.e. the lanelet containing its center whose direction deviates least from its heading, and the lanelets following it, through every branch of a junction ahead, as it is unknown which branch the ego vehicle takes; a road user is in the lane if its geometric center lies in one of these lanelets, and the gap is measured along their centerlines. Without map, or while the ego vehicle drives along no lanelet, the lane is a corridor of `corridor_width` around the path ahead of the ego vehicle, which continues its current yaw rate as a circle, or straight if its yaw rate is not set; the corridor is a heuristic, e.g. in a bend whose curvature changes, a road user in the neighboring lane may be followed. The THW is the gap from the front of the ego vehicle to the rear of the followed road user, zero if they overlap, divided by the longitudinal velocity of the ego vehicle, which must be at least `min_speed`.
- **Post-encroachment time** (PET): the trajectories of the ego vehicle and of each road user over a sequence of samples, resampled at `time_step`, are rasterized into the cells of a ground grid of `cell_size`; a cell is occupied while its center lies within a footprint. For every cell both pass, the PET is the time between the first road user leaving the cell and the second one entering it, zero if both occupy it at the same time. The PET of an encounter is the smallest PET over the cells, and a road user encounters the ego vehicle if it is at most `max_pet`, at most once per sequence. Entering and leaving a cell are estimated to within half the time step, so the PET is resolved to within `time_step`. Encounters are classified by the angle between the headings of both road users at the cell of their PET, like the conflict types of SSAM: `rear_end` below 30°, e.g. following a road user, `lane_change` up to 85°, and `crossing` beyond, which includes oncoming road users. Following a road user is therefore an encounter of type `rear_end` whose PET is the time gap.

| Entry | Default | Description |
| --- | --- | --- |
| `collision.standstill_speed` | `0.1` | speed in `m/s` below which a road user stands still |
| `ttc.horizon` | `5.0` | seconds the motion is extrapolated for; longer TTCs are none |
| `ttc.time_step` | `0.1` | seconds between the extrapolated positions, which are refined by bisection |
| `ttc.exposure_threshold` | `3.0` | TTC* in seconds below which the ego vehicle is exposed for TET and TIT |
| `thw.corridor_width` | `3.5` | width in meters of the corridor along the path ahead of the ego vehicle, used without map |
| `thw.max_distance` | `200.0` | distance in meters ahead of the ego vehicle up to which road users are followed |
| `thw.min_speed` | `0.5` | speed in `m/s` of the ego vehicle below which it has no time headway |
| `pet.cell_size` | `0.5` | edge length in meters of the cells of the ground grid |
| `pet.time_step` | `0.1` | seconds between the resampled poses of the trajectories, the resolution of the PET |
| `pet.max_pet` | `10.0` | PET in seconds up to which a road user encounters the ego vehicle |

<details>
<summary>Output metrics</summary>

| Metric | Description |
| - | - |
| `collision._value_` | Number of collisions of the ego vehicle. |
| `collision.{at_fault,not_at_fault,undetermined}` | Number of collisions the ego vehicle is at fault for, is not at fault for, and of which this is undetermined, i.e. lateral collisions without map. |
| `collision.types.{type}` | Number of collisions per type: `active_front`, `active_rear`, `active_lateral`, `stopped_ego`, `stopped_object`. |
| `collision.max_relative_speed` | Largest relative speed of the colliding road users at the first sample of a collision in `m/s`. |
| `ttc._value_` | Smallest time to collision of the ego vehicle in seconds, `null` if no road user ever collides within the horizon. |
| `ttc.share` | Share of the samples with velocity of the ego vehicle that have a time to collision within the horizon. |
| `ttc.time_exposed` | Time exposed (TET) in seconds: time the TTC of the ego vehicle stays below `exposure_threshold`. |
| `ttc.time_integrated` | Time integrated (TIT) in `s²`: `TTC* − TTC` integrated over the time exposed. |
| `thw._value_`, `thw.mean` | Smallest and mean time headway of the ego vehicle in seconds over the samples in which it follows a road user. |
| `thw.share` | Share of the samples in which the ego vehicle follows a road user. |
| `thw.sources` | Whether the followed road users were found along the `lanes` of the map or in the `corridor`. |
| `pet._value_` | Smallest post-encroachment time of all encounters in seconds, `null` without encounter. |
| `pet.num_encounters` | Number of encounters, i.e. road users passing a spot of the ego vehicle within `max_pet`. |
| `pet.ego_first` | Number of encounters in which the ego vehicle passed the spot first. |
| `pet.types.{type}._value_`, `pet.types.{type}.num_encounters` | Smallest PET and number of encounters per conflict type: `rear_end`, `lane_change`, `crossing`. |

</details>

### Rule Compliance

Whether the ego vehicle stays on the road, drives in the direction of travel and keeps the speed limit. The rule compliance metrics check the rules nuPlan checks as drivable area, driving direction and speed limit compliance against the lanes of a Lanelet2 map.

- **Rule compliance**: the rules are checked against the lanelets of the Lanelet2 map under the traffic rules of vehicles in Germany. A lanelet is drivable if vehicles may drive it in either direction, which excludes e.g. sidewalks; Lanelet2 areas, e.g. parking lots, are no drivable area. The ego vehicle leaves the **drivable area** while a corner of its footprint lies further than `tolerance` outside the drivable lanelets. It drives against the **driving direction** while it moves, i.e. drives at least `min_speed`, and its direction of motion, its heading or, when reversing, the opposite, deviates by 90° or more from every direction the traffic rules allow driving the lanelets containing its center in, e.g. against a one-way lane; the distance driven against the direction of travel follows its positions to the next sample. It exceeds the **speed limit** while its speed over ground exceeds that of the lanelet it drives along (see Time headway) by more than `tolerance`; the speed limit is that of a speed limit regulatory element or the `speed_limit` attribute of the lanelet, else the default of its `location`, e.g. 50 km/h in urban areas. Each rule can only be checked with the map, and while the ego vehicle is in a drivable lanelet, which its `coverage` reports. A violation over consecutive samples of a sequence is one violation, and each violating sample counts for the sampling period of its sequence.

| Entry | Default | Description |
| --- | --- | --- |
| `drivable_area.tolerance` | `0.3` | distance in meters a corner of the footprint may lie outside the drivable area without violating it, as in nuPlan |
| `driving_direction.min_speed` | `0.1` | speed in `m/s` below which the ego vehicle stands still and drives in no direction |
| `speed_limit.tolerance` | `0.0` | speed in `m/s` by which the speed limit may be exceeded without violating it |

<details>
<summary>Output metrics</summary>

| Metric | Description |
| - | - |
| `{rule}._value_` | Share of the samples at which the rule could be checked that violate it, `null` if it could never be checked; per rule: `drivable_area`, `driving_direction`, `speed_limit`. |
| `{rule}.time` | Time of the violations of the rule in seconds. |
| `{rule}.num_violations` | Number of violations of the rule, consecutive violating samples counting once. |
| `{rule}.coverage` | Share of the samples at which the rule could be checked, i.e. with map and the ego vehicle in a drivable lanelet. |
| `drivable_area.max_distance` | Largest distance of a corner of the footprint outside the drivable area in meters. |
| `driving_direction.distance` | Distance driven against the direction of travel in meters. |
| `speed_limit.max_excess` | Largest speed above the speed limit in `m/s`, zero if it is never exceeded. |

</details>

### Progress

Whether the ego vehicle gets ahead: the distance it drives, and its progress along its route.

- **Route progress**: the path of a route runs through the reference poses of the suggested lanes of its route elements, each at its arc length `s` from the start of the whole route, so that a route planner may publish only a window of the route around the ego vehicle; a route in another frame than `ego_data` is transformed with the transform tf2 holds at the stamp of the route. At each sample, the ego vehicle is projected onto the path and placed at the arc length interpolated between the route elements, and so is the destination while the route element behind it lies within the window. The samples of a scene towards the same destination form one route, a destination that moves farther than `goal_tolerance` starts a new one. The progress along a route is the arc length the ego vehicle gains from its first to its last sample; its completion is that progress over the distance from the ego vehicle at its first sample to the destination, and the destination is reached once the ego vehicle comes within `goal_tolerance` of it along the route. Completion and reaching the destination need the destination within the window at some sample of the route; without route message, the path runs through the `route_planned` points of `ego_data` towards the last of them.

| Entry | Default | Description |
| --- | --- | --- |
| `distance.standstill_speed` | `0.1` | speed in `m/s` below which the ego vehicle stands still |
| `route.goal_tolerance` | `3.0` | distance in meters along the route within which the destination counts as reached, and by which it may move while it is still the same |

<details>
<summary>Output metrics</summary>

| Metric | Description |
| - | - |
| `distance._value_` | Distance the ego vehicle drives in meters, the length of the path through its positions over each sequence. |
| `distance.mean_speed` | Distance driven over the duration of the sequences in `m/s`. |
| `distance.standstill_time`, `distance.standstill_share` | Time in seconds and share of the samples with velocity at which the ego vehicle stands still. |
| `route._value_` | Completion of the routes whose destination is known, averaged over them, `null` without such a route. |
| `route.distance`, `route.remaining_distance` | Progress along the routes and distance remaining to their known destinations at their last samples in meters, summed over the routes. |
| `route.goals_reached`, `route.num_routes` | Number of routes whose destination the ego vehicle reached, and of all routes. |
| `route.max_lateral_distance` | Largest distance of the ego vehicle from the path of its route in meters, e.g. while driving in another lane than the suggested one. |
| `route.coverage` | Share of the samples with route. |

</details>

### Comfort

How smoothly the ego vehicle drives: its acceleration, its jerk and its yaw rate. Comfort has no configuration entries of its own.

- **Derived quantities**: a quantity the state of the ego vehicle does not set is derived from consecutive samples by finite differences: the yaw rate from the yaw, the accelerations from the velocities in the rotating frame of the vehicle, i.e. `a_lon = d(v_lon)/dt - v_lat·ω` and `a_lat = d(v_lat)/dt + v_lon·ω`. The jerk is always derived from the accelerations. Derived quantities depend on the sampling rate: at a low rate, e.g. the 2 Hz key frames of a dataset, peaks are smoothed out.

<details>
<summary>Output metrics</summary>

| Metric | Description |
| - | - |
| `acceleration._value_` | Largest magnitude of the acceleration of the ego vehicle in `m/s²`. |
| `acceleration.longitudinal.{max,min,rms}` | Strongest longitudinal acceleration, strongest deceleration (negative) and root mean square of the longitudinal acceleration in `m/s²`. |
| `acceleration.lateral.{max_abs,rms}` | Largest absolute and root mean square lateral acceleration in `m/s²`. |
| `acceleration.{longitudinal,lateral}.sources` | Whether the acceleration was read from the ego state (`state`) or derived (`derived`). |
| `jerk._value_` | Largest magnitude of the jerk of the ego vehicle in `m/s³`. |
| `jerk.{longitudinal,lateral}.{max_abs,rms}` | Largest absolute and root mean square jerk along and across the heading in `m/s³`. |
| `yaw_rate._value_`, `yaw_rate.rms` | Largest absolute and root mean square yaw rate in `rad/s`. |
| `yaw_rate.sources` | Whether the yaw rate was read from the ego state (`state`) or derived (`derived`). |

</details>

## Adding more Evaluations

An evaluation is composed of metrics, the building blocks of [Metric.py](../autonomy_evaluation/autonomy_evaluation/evaluations/Metric.py). Each metric declares the topics it reads, each by the name it is configured with, e.g. `prediction:=/topic`, its ROS message type and the role it plays:

| Role | Description | Examples |
| --- | --- | --- |
| `evaluated` | output or behavior of the system under test | predictions of a detector, state of the ego vehicle a closed-loop planner drives |
| `reference` | ground truth the evaluated topics are compared with | labels of a dataset |
| `context` | needed to compute a metric, but neither evaluated nor compared with | road users the ego vehicle interacts with |

An evaluation may therefore read the topics of the system under test only, e.g. the ego state and the surrounding objects to evaluate a closed-loop planner by its time to collision, or compare them with ground truth, e.g. the predictions of a perception algorithm with the labels of a dataset. Which metrics an evaluation computes is selected by its configuration, see [Configuration](#configuration). The node subscribes to the topics of the computed metrics, matches their messages into samples by their stamp, and passes the messages of each sample by the names of their topics.

To contribute a new evaluation for a dataset or evaluation protocol:

1. Implement its metrics as classes that inherit from `Metric`:
   - `NAME`: the name the metric is selected, configured and reported by.
   - `inputs()`: the topics the metric reads, each as `Input(msg_type, role)`. An input with `static=True` is no topic, but context the node passes with every sample; the node provides the `Lanelet2Map` of the current scene this way (see [Driving Behavior](#driving-behavior)). An input with `latest=True` is a topic whose latest message the node passes with every sample instead of matching it with the other messages by its stamp, e.g. a route that is planned independently of the samples; its message is `None` until the first one arrives, and a sample never waits for it. An input is `optional=True` if it enriches the metric without being necessary for it, e.g. dataset annotations that not every dataset publishes: a sample only waits for its message while its topic has a publisher; otherwise, the message is `None`. An input published next to another one, e.g. meta information on `<label topic>/meta_info`, declares `next_to=("label", "/meta_info")` and follows that topic instead of being configured on its own. Metrics of the same evaluation that read the same topic declare it alike, as do evaluations that run together, of which only the role may differ where the topic is mere context to one of them.
   - `default_config()`: the configuration of the metric with its default values, e.g. thresholds (none by default).
   - `compute_sample(sample)`: turns the messages of a single sample into the record the metric is aggregated from. Data that several metrics derive from the same sample, e.g. the matching of predictions and labels, is derived once with `sample.memo(key, compute)`.
   - `aggregate(aggregation)`: aggregates the records of the samples of a scene or of the whole evaluation (`aggregation.records(self.name)`) into a dictionary that holds the value of the metric under `_value_` next to its sub-metrics. A metric that depends on the order of the samples, e.g. a jerk, aggregates each contiguous sequence of samples (`aggregation.sequences()`), see [Sequences of samples](#sequences-of-samples).
   - optionally `requires()`: the metrics whose results the metric builds on, which are computed first and passed in `aggregation.results`, e.g. a score combining other metrics. A metric that only provides data for others is `INTERNAL`: it is computed whenever another metric requires it, but neither selectable nor reported.
   - optionally `visualization_outputs()` and `visualize_sample(sample)` to publish a per-sample visualization for RViz.
   - how its values read, for those who show and rank the results (see [Description](#description)): `LABEL`, e.g. `Min. TTC`, `UNIT`, e.g. `s`, `HIGHER_IS_BETTER` (`None` for a value without direction, e.g. a count), `DESCRIPTION` (the first paragraph of the docstring of the metric by default) and `SUMMARY` for one of the few values that summarize the evaluation describe its `_value_`; `values()` describes the values next to it worth showing, nested like the result, each as `Value(label, unit, higher_is_better, description, summary)`, e.g. `{"final": Value("FDE", "m", False, "Final displacement error.")}`.
2. Create the evaluation class in the package of its area, e.g. [autonomy_evaluation/evaluations/perception/](../autonomy_evaluation/autonomy_evaluation/evaluations/perception/), that inherits from `Evaluation`, sets `AREA` to that area (`perception`, `planning` or `driving_behavior`) and returns its metrics from `metrics()`, in the order they are reported in. Related metrics can be grouped with `MetricGroup(name, metrics)`, so that they are selected, configured and reported together under the name of the group. Evaluations of an area that share more than their area, e.g. the position of the ego vehicle splitting their sequences, inherit it from a base class of the area, e.g. `DrivingBehaviorEvaluation`. Declare the configuration shared by all metrics, e.g. per-class ranges, in `default_config()`, and set `HEADLINE_METRIC` to the metric whose value the evaluation reports as its own under `_value_`, if it has one. Name the evaluation for those who show its results by its `TITLE`, e.g. `3D Object Detection`. Keep static lookup tables (e.g. class names) as module-level `_CONSTANT_NAME` constants.
3. Register the evaluation in `EVALUATIONS` and under its area in `AREA_EVALUATIONS` of [registry.py](../autonomy_evaluation/autonomy_evaluation/evaluations/registry.py), so it can be selected via the `evaluation:=<name>` launch argument and runs with the other evaluations of its area, add comprehensive tests in the same area of [tests/evaluations/](../autonomy_evaluation/tests/evaluations/) following existing test patterns, and update the documentation with evaluation details, metrics table, configuration, dataset requirements, and the topics it reads.
4. Create a [Pull Request](https://github.com/thinking-cars/autonomy_evaluation/pulls) on GitHub and wait for maintainer feedback.

An evaluation that is specific to a system under test can also stay in a package of its own. The node loads it by its module and class, e.g. `evaluation:=my_package.evaluations:MyPlannerEvaluation`, as long as the module is importable in the environment of the node:

```python
from typing import Any, Dict

from autonomy_evaluation.evaluations import Aggregation, CONTEXT, EVALUATED, Evaluation, Input, Metric, Sample
from perception_msgs.msg import EgoData, ObjectList


class ClosestObject(Metric):
    NAME = "closest_object"

    def inputs(self) -> Dict[str, Input]:
        # the ego vehicle is evaluated, the objects it passes are the context it is evaluated in
        return {"ego_data": Input(EgoData, EVALUATED), "objects": Input(ObjectList, CONTEXT)}

    def default_config(self) -> Dict[str, Any]:
        return {"max_range": 100.0}

    def compute_sample(self, sample: Sample) -> float:
        return ...  # distance of the closest object of sample["objects"] to sample["ego_data"]

    def aggregate(self, aggregation: Aggregation) -> Dict[str, Any]:
        return {"_value_": min(aggregation.records(self.name))}


class MyPlannerEvaluation(Evaluation):
    def __init__(self) -> None:
        super().__init__(name="my_planner", description="distance a closed-loop planner keeps to other road users")

    def metrics(self):
        return [ClosestObject()]
```

### Configuration

Each evaluation is configured by nested entries with default values, which hold

- `max_sample_interval`: seconds between two consecutive samples beyond which they belong to different sequences (default `1.0`),
- `max_jump_speed`: speed in `m/s` beyond which the position of the samples jumps between two consecutive samples, which then belong to different sequences (default `100.0`, see [Sequences of samples](#sequences-of-samples)),
- `warm_up`: seconds at the start of each scene, or of all samples without scene, whose samples are left out of the metrics and only counted as `num_warm_up_samples`, e.g. while a simulation places the ego vehicle at the start of its scenario and sets its initial speed (default `0.0`),
- `limits`: optional limits judging the metrics as passed or failed (none by default, see [Limits](#limits)),
- the entries the evaluation shares among all its metrics,
- `metrics`: the selected metrics, each by the name of a metric, of a group of metrics, or of a metric of a group as `<group>.<metric>`; all metrics by default,
- the configuration of each metric under its name, nested under the name of its group.

A metric that a selected metric requires is computed as well, but only reported if it is selected itself. The results hold the configuration the metrics were computed with under `config`, next to the topics that were read and their roles under `inputs`.

### Limits

Metrics only measure, e.g. the smallest time to collision of the ego vehicle; whether a value is acceptable depends on the application. Every evaluation therefore takes optional limits on its metrics in its `limits` entry, one string `"<metric> <operator> <bound>"` per limit: `<metric>` is the path of a value in the aggregated metrics with its keys joined by `.`, where the path to a metric with sub-metrics means its `_value_`, the operator one of `<`, `<=`, `>`, `>=`, `==`, and the bound a number. A limit must name a value of a selected metric, or the headline value `_value_`.

```yaml
/**:
  ros__parameters:
    criticality:
      limits: ["collision.at_fault == 0", "ttc >= 1.5"]
    rule_compliance:
      limits: ["speed_limit.max_excess <= 1.0"]
    object_detection_3d:
      limits: ["detection_score >= 0.5", "ap.dist_2.0 >= 0.6"]
```

Without limits, which is the default, the results hold no verdict and are the same as without this entry. With limits, the results and each scene under `scenes` hold `limits` next to their `metrics`:

| Field | Description |
| --- | --- |
| `passed` | `true` if every limit passes, `false` if any limit fails, `null` if none fails but some cannot be checked. |
| `num_passed`, `num_failed` | Number of limits that pass and that fail. |
| `checks` | Per limit, as configured under `limit`, the `value` of its metric and whether it `passed`, `null` if the value is `null`, e.g. the smallest time to collision while no road user was ever on collision course, or if the path leads to no number, which `error` then explains. |

The node logs whether the metrics over all samples passed their limits once the evaluation has finished.

### Sequences of samples

Most metrics treat every sample on its own, e.g. the average precision of a detector. Others depend on the order of the samples and the time between them, e.g. the jerk of the ego vehicle or the time between two road users passing the same spot. They are computed on contiguous sequences of samples. A sample is evaluated once all its messages have arrived, so it may be recorded after a later one, e.g. when its messages are matched within `sync_tolerance` and one arrives late; the samples of a scene are therefore put in stamp order, unless a stamp lies more than `max_sample_interval` seconds before the latest one, e.g. when a simulation restarts. Two consecutive samples in this order belong to the same sequence if they belong to the same scene, the later one is stamped after the earlier one, they are at most `max_sample_interval` seconds apart, and, for an evaluation that reports a position per sample, the position does not jump faster than `max_jump_speed`, e.g. when a simulation teleports the ego vehicle to the start of a scenario. The evaluations of the driving behavior report the position of the ego vehicle, the trajectory deviation that of the ego vehicle of `reference`, else of `evaluated`, whichever is read as `EgoData`. Within a sequence, an interval of more than 1.5 times the sampling period is a gap, i.e. samples are missing, e.g. because the system under test skipped them or the evaluation did not keep up with a live system.

The results describe how regularly the samples were evaluated under `sampling`, over all samples and per scene:

| Field | Description |
| --- | --- |
| `num_sequences` | Number of contiguous sequences of samples. |
| `period` | Median interval between consecutive samples of a sequence in seconds, `null` without any interval. |
| `num_gaps` | Number of intervals of more than 1.5 times the sampling period of their sequence. |
| `max_interval` | Longest interval between consecutive samples of a sequence in seconds, `null` without any interval. |
| `num_jumps` | Number of jumps of the position between consecutive samples that split sequences, e.g. teleports of the ego vehicle. |
