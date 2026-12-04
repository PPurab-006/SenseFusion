/** Exact TypeScript mirrors of SenseFusion backend/core/contracts.py & backend/api/schemas.py */

export type ModalityName =
  | "vision"
  | "audio"
  | "vibration_imu"
  | "proximity_env";

export type SensorStatus =
  | "OBSERVED"
  | "DEGRADED"
  | "MISSING"
  | "RECALIBRATING";

export type FaultType =
  | "NONE"
  | "HARD_DROPOUT"
  | "FROZEN_STALE"
  | "SNR_DEGRADED"
  | "BIAS_DRIFT"
  | "CONTRADICTION_SPIKE";

export type OperationalGate =
  | "AUTONOMOUS"
  | "INFERRED_ADVISORY"
  | "SAFE_DEFER";

export type DataOrigin =
  | "OBSERVED"
  | "AI_INFERRED"
  | "BLENDED_RECALIBRATING";

export type RecalibrationStage =
  | "NONE"
  | "QUARANTINE"
  | "BIAS_AUDIT"
  | "TRUST_RAMP";

export type StreamMode = "REPLAY" | "LIVE_EDGE";

export type EventSeverity = "INFO" | "WARNING" | "CRITICAL" | "SUCCESS";

export interface FaultSpec {
  modality: ModalityName;
  fault_type: FaultType;
  severity: number;
  start_step: number;
  end_step: number | null;
  post_recovery_bias: number;
}

export interface ModalityReconstruction {
  modality: ModalityName;
  origin: DataOrigin;
  values: number[];
  raw_values: number[];
  uncertainty_std: number[];
  reliability: number;
  source_modalities: string[];
  recalibration_stage: RecalibrationStage;
  recalibration_progress: number;
  estimated_bias_norm: number;
}

export interface DECFInferenceResult {
  step: number;
  timestamp_ms: number;
  modality_mask: number[];
  reliability_weights: Record<ModalityName, number>;
  sensor_statuses: Record<ModalityName, SensorStatus>;
  detected_faults: Record<ModalityName, FaultType>;
  reconstructions: Record<ModalityName, ModalityReconstruction>;
  predicted_class: number;
  predicted_label: string;
  class_probabilities: number[];
  conformal_prediction_set: number[];
  conformal_labels: string[];
  conformal_set_size: number;
  combined_vacuity: number;
  dempster_conflict: number;
  per_modality_vacuity: Record<ModalityName, number>;
  epistemic_integrity: number;
  operational_gate: OperationalGate;
  gate_reason: string;
  inference_latency_ms: number;
  true_label: number | null;
  oracle_clean_features: Record<ModalityName, number[]> | null;
}

export interface SystemEvent {
  id: string;
  step: number;
  timestamp_ms: number;
  category: string;
  severity: EventSeverity;
  modality: string | null;
  message: string;
}

export interface StreamState {
  mode: StreamMode;
  scenario: string;
  running: boolean;
  speed: number;
  oracle_peek: boolean;
  step: number;
  fps_actual: number;
  live_calibrated: boolean;
  live_calibration_progress: number;
  active_source?: string;
  source_label?: string;
  active_model_domain?: string;
  modality_origins?: Partial<Record<ModalityName, string>>;
  class_names?: string[];
  coverage_floor_pct?: number;
  coverage_nominal_pct?: number;
  gazebo_connected?: boolean;
}

export interface StreamPacket {
  type: string;
  inference: DECFInferenceResult;
  stream_state: StreamState;
  active_faults: FaultSpec[];
  new_events: SystemEvent[];
}

export interface StreamControlRequest {
  action:
    | "start"
    | "pause"
    | "resume"
    | "reset"
    | "set_scenario"
    | "set_speed"
    | "set_oracle_peek"
    | "set_mode";
  scenario?: string;
  speed?: number;
  oracle_peek?: boolean;
  mode?: StreamMode;
}

export interface InjectFaultRequest {
  modality: ModalityName;
  fault_type: FaultType;
  severity?: number;
  duration_steps?: number;
  post_recovery_bias?: number;
}

export interface RecoverFaultRequest {
  modality: ModalityName;
  post_recovery_bias?: number;
}

export interface LiveEdgeInput {
  vision?: number[] | null;
  audio?: number[] | null;
  vibration_imu?: number[] | null;
  proximity_env?: number[] | null;
  camera_occluded_hint?: boolean;
  timestamp_ms?: number;
  source_id?: string;
  source_label?: string;
  modality_origins?: Record<string, string>;
  passthrough_raw?: boolean;
}

export interface NarratorTelemetry {
  provider: string;
  model: string;
  mode: string;
  prompt_tokens: number;
  output_tokens: number;
  total_tokens: number;
  latency_ms: number;
  timestamp_ms: number;
}

export interface IncidentBrief {
  scenario_label: string;
  headline: string;
  epistemic_summary: string;
  observed_facts: string[];
  inferred_estimates: string[];
  recommended_action: string;
  active_gate: OperationalGate;
  dominant_uncertainty_source: string;
  telemetry: NarratorTelemetry;
}

export interface ScenarioMetadata {
  id: string;
  name: string;
  description: string;
  fault_timeline: Record<string, unknown>[];
  demo_talking_points: string[];
}

export interface StreamHistoryResponse {
  stream_state: StreamState;
  active_faults: FaultSpec[];
  frames: DECFInferenceResult[];
  events: SystemEvent[];
}

export interface HealthResponse {
  status: string;
  device: string;
  param_count: number;
  stream_state: StreamState;
  artifacts: Record<string, boolean>;
}

export const MODALITIES: ModalityName[] = [
  "vision",
  "audio",
  "vibration_imu",
  "proximity_env",
];

export const SCENE_CLASSES: string[] = [
  "SAFE_CLEAR",
  "APPROACHING_VEHICLE",
  "CROWD_CONGESTION",
  "OBSTACLE_IMPACT_RISK",
  "EMERGENCY_SIREN_HAZARD",
];

export const MODALITY_FEATURES: Record<ModalityName, string[]> = {
  vision: [
    "optical_flow_mag",
    "edge_density",
    "luminance_mean",
    "luminance_mod",
    "loom_rate",
    "scene_entropy",
  ],
  audio: [
    "rms_db",
    "low_band_energy",
    "mid_speech_energy",
    "high_siren_energy",
    "spectral_centroid",
    "zero_crossing_rate",
  ],
  vibration_imu: [
    "accel_mag",
    "jerk_norm",
    "gyro_yaw_rate",
    "ground_vib_rms",
    "stride_cadence",
    "pitch_tilt",
  ],
  proximity_env: [
    "min_range_m",
    "closing_velocity",
    "radial_spread",
    "thermal_ambient_c",
    "baro_delta",
    "rf_density",
  ],
};

export const MODALITY_META: Record<
  ModalityName,
  {
    label: string;
    shortLabel: string;
    defaultChannelIdx: number;
    subtitle: string;
  }
> = {
  vision: {
    label: "Vision (Optical)",
    shortLabel: "VISION",
    defaultChannelIdx: 4, // loom_rate
    subtitle: "Flow · Edges · Loom",
  },
  audio: {
    label: "Audio (Acoustic)",
    shortLabel: "AUDIO",
    defaultChannelIdx: 0, // rms_db
    subtitle: "dB · Siren · Centroid",
  },
  vibration_imu: {
    label: "Vibration / IMU",
    shortLabel: "IMU",
    defaultChannelIdx: 3, // ground_vib_rms
    subtitle: "Accel · Jerk · Ground",
  },
  proximity_env: {
    label: "Proximity / Env",
    shortLabel: "PROX",
    defaultChannelIdx: 0, // min_range_m
    subtitle: "Range · Velocity · RF",
  },
};

export interface SubsetBenchmarkRow {
  mask: number[];
  active_sensors: number;
  decf_accuracy: number;
  naive_accuracy: number;
  moddrop_mlp_accuracy?: number;
  moddrop_mlp_mean_max_prob?: number;
  decf_coverage: number;
  decf_avg_set_size: number;
  marginal_cp_coverage: number;
  marginal_cp_avg_set_size: number;
  mean_vacuity: number;
  per_modality_vacuity: Record<ModalityName, number>;
}

export interface ReconstructionModalityMetrics {
  decf_rmse: number;
  zero_impute_rmse: number;
  rmse_reduction_pct: number;
  interval_90_coverage: number;
  error_sigma_pearson_r: number;
}

export interface BenchmarkResults {
  physics_hash: string;
  domain?: string;
  class_names?: string[];
  split_counts?: Record<string, Record<string, number>>;
  training_telemetry: {
    training_time_sec: number;
    epochs: number;
    param_count: number;
    device: string;
    gpu_name: string;
    pytorch_version: string;
    peak_memory_mb: number;
    best_val_loss: number;
    final_val_acc_full: number;
    final_val_acc_part: number;
  };
  ablation: {
    per_subset: Record<string, SubsetBenchmarkRow>;
    summary: {
      marginal_15subset_coverage: number;
      min_subset_coverage: number;
      decf_full_coverage: number;
      decf_partial_coverage: number;
      decf_full_vs_partial_gap: number;
      marginal_cp_full_coverage: number;
      marginal_cp_partial_coverage: number;
      marginal_cp_full_vs_partial_gap: number;
      conformal_gap_reduction_factor: number;
      decf_full_accuracy: number;
      decf_mean_partial_accuracy: number;
      naive_full_accuracy: number;
      naive_mean_partial_accuracy: number;
      moddrop_mlp_full_accuracy?: number;
      moddrop_mlp_partial_accuracy?: number;
      moddrop_mlp_1sensor_accuracy?: number;
      moddrop_mlp_1sensor_mean_confidence?: number;
      moddrop_mlp_overconfidence_on_missing?: number;
      partial_accuracy_gain_pp: number;
      vacuity_by_sensor_count: Record<string, number>;
      missing_modality_vacuity_max_error: number;
    };
    reconstruction: {
      per_modality: Record<ModalityName, ReconstructionModalityMetrics>;
      mean_decf_rmse: number;
      mean_zero_impute_rmse: number;
      overall_rmse_reduction_pct: number;
      overall_interval_90_coverage: number;
      overall_error_sigma_pearson_r: number;
    };
  };
  recalibration: {
    stage_sequence: string[];
    naive_post_recovery_rmse: number;
    decf_post_recovery_rmse: number;
    post_recovery_bias_reduction_pct: number;
    naive_max_reentry_jump: number;
    decf_max_reentry_jump: number;
    step_jump_reduction_pct: number;
  };
  latency: {
    p50_latency_ms: number;
    p95_latency_ms: number;
    mean_latency_ms: number;
  };
}

export interface LlmTokenTelemetry {
  architecture_note: string;
  live_api_key_configured: boolean;
  execution_mode: string;
  scenarios: IncidentBrief[];
  aggregate_telemetry: {
    total_scenarios: number;
    mean_prompt_tokens: number;
    mean_output_tokens: number;
    mean_total_tokens: number;
    mean_latency_ms: number;
    realtime_perception_tokens_per_frame: number;
  };
}
