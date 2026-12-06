//! Brain Construction Kit — substrate per [`ARCHITECTURE.md`].
//!
//! Phase 1 (per spec §11) lives here.  Crates/core's existing neural fabric
//! is left running in place until later phases migrate over.  This crate
//! is the substrate that compounds toward AGI; crates/core's drift-laden
//! fabric is what we are migrating away from.
//!
//! What's implemented in Phase 1:
//! - Unified [`Neuron`] struct with [`NeuronKind`], [`NeuronRef`]-based
//!   members, and per-neuron [`Terminal`]s that can cross pool boundaries.
//! - [`Pool`] with pluggable [`AtomEncoding`] contract and automatic
//!   concept emergence from recurring sequences in `recent_atoms`.
//! - [`Fabric`] with a tick-aligned moment buffer that auto-wires
//!   cross-pool axon terminals between any pair of neurons in different
//!   pools that fire in the same tick.
//! - [`GroundingReport`] + [`AnswerWithGrounding`] — the answer contract
//!   from spec §2.  EEM and annealer fields are present and reported as
//!   `None` until those subsystems come online in later phases.
//!
//! What's deliberately absent (per spec §9):
//! - No position-augmented atoms.  Atoms are raw bits via base64
//!   transport.
//! - No precomputed bigrams/trigrams as atoms.  Sequences emerge as
//!   concepts.
//! - No kwta / sparsity gate.  Sparsity emerges from decay + prune.
//! - No Jaccard ranker in the API surface.  Caller reads activation.
//! - No confidence threshold gate.  Caller reads the GroundingReport.
//! - No `MultiPoolFabric.cross` map.  Cross-pool wiring is per-neuron.
//! - No `paired_text` / `session_id` semantics in observe.

pub mod answer_path;
pub mod neuron;
pub mod pool;
pub mod fabric;
pub mod grounding;
pub mod brain;
pub mod action;
pub mod eem;
pub mod annealer;
pub mod persistence;
pub mod identity;
pub mod network;
pub mod store;
pub mod tier_orchestrator;
pub mod workspace;
pub mod crystallizer;
pub mod code_repair;
pub mod relation_transfer;
pub mod foundational_seed;
pub mod multisensory;
pub mod hugging_knowns;
pub mod meditation;
pub mod sleep_dream;
pub mod morphology;
pub mod sensory_manifold;

pub use answer_path::{
    ANSWER_BINDING_MATCH_THRESHOLD, ANSWER_CHAIN_MAX_DEPTH, ANSWER_CHAIN_MAX_VISIT,
    ANSWER_FABRIC_CONFIDENCE_THRESHOLD, RESEARCH_LOOP_CHAIN_MAX_VISIT,
    RESEARCH_LOOP_FABRIC_CONFIDENCE_THRESHOLD,
};
pub use neuron::{Neuron, NeuronId, NeuronKind, NeuronRef, PoolId, Terminal};
pub use pool::{AtomEncoding, BytePassthroughEncoding, CodeStructureEncoding, InstructionIntentEncoding, ControlMode, ControlSignal, ControlState, Pool, PoolConfig, PretrainFrameProfile, PretrainReport};
pub use fabric::{Fabric, FabricConfig, Moment, SettleResult, TickProfile, TickProfileSnapshot};
pub use grounding::{
    AnswerWithGrounding, ConfidenceTier, GroundingReport, RequestObservation,
};
pub use brain::{
    Brain, BrainConfig, BrainStats, BindingMatch, MatchTier, PretrainEpisodeProfile,
    FeatureRoutePressure, RankedFeatureBinding,
    DecodedConcept, DerivationStats, EvictionParams, EvictionStats, PoolExtrusion,
    ResonantExtrusion,
    FederatedBundle, FederatedMergeReport, FederatedPoolDelta,
    DEFAULT_DERIVATION_PROBE_BUDGET, DERIVATION_CUT_HINTS, DERIVATION_SPLICE_HINTS,
};
pub use action::{ActionEvent, ActionId, ActionRouter, NullRouter, RouteResult};
pub use eem::{
    ChainResult, Discipline, DisciplineId, Eem, EemConfig, Equation,
    EquationApplication, EquationId, FactId, GroundedFact, Motif, MotifId,
    Variable, VariableId,
};
pub use annealer::{Annealer, AnnealerConfig, Frame, PredictionResult};
pub use persistence::{
    AnnealerSnapshot, BrainSnapshot, EemSnapshot, FabricSnapshot, PoolSnapshot,
    SerializableFingerprint, load_snapshot, save_snapshot,
};
pub use identity::{
    BrainDeploymentSpec, BrainIdentitySpec, DeploymentValidationError, EncodingFactory,
    FeedbackLoopSpec, IdentityBuildError, PoolKind, PoolPrototypeRegistry, PoolSpec,
    ResourceBudget,
};
pub use network::{
    BrainId, GossipEquation, GossipMotif, NetworkState, PeerAccuracy,
    PeerContribution,
};
pub use workspace::{CompositionRule, GroundedRelation, PatternValue, RelationPattern,
                    TransientWorkspace, TypedValue};
pub use crystallizer::{SemanticCrystallizer, SemanticFrame};
pub use code_repair::{apply_code_repair_relation, apply_relation, CodeRepairError, CodeRepairRelation};
pub use relation_transfer::{
    answer_with_relation_transfer, candidate_rewrites, derive_by_relation_transfer,
};
pub use store::{
    MmapWalStore, NoopStore, RecoveryStats, Store, TerminalDelta, WalEvent,
    replay_into_brain,
};
pub use foundational_seed::{
    CorePrerogativeEvaluation, FoundationalSeedPair, GoalPathway, PrerogativePathwayDecision,
    SeedConstraintReport, FOUNDATIONAL_SEED_PAIRS, TEN_COMMANDMENTS_INTRO, THE_LORD_FRAMING,
    evaluate_core_prerogatives, evaluate_core_prerogatives_contextual,
    resolve_goal_pathways, resolve_goal_pathways_contextual, seed_commandments_prior_to_training,
};
pub use multisensory::{
    Audio16BitQuantizer, CorticalVisualEncoder, CorticalVisualFeatures,
    KinematicProprioceptionEncoder, MultisensoryAtomEncoding, MultisensoryChannelRouter,
    MultisensoryExperience, OrientationEdge, SenseModality,
};
pub use hugging_knowns::{
    ArchivalExperimenter, DistantDerivationProof, GroundedKnown, HuggingKnownsPipeline,
    HypothesisCandidate, MemoryArchivalExperimenter, VerificationMethod, VerificationResult,
};
pub use meditation::{CrossSensoryAnalogy, MeditationCycle, MeditationReport};
pub use sleep_dream::{
    ColorDreamScenario, ColorRGB, SleepDreamConfig, SleepDreamEngine, SleepDreamReport,
};
pub use morphology::{
    JointDescriptor, MorphologyType, RobotBodyModel,
};
pub use sensory_manifold::{
    ConceptInvariantEnvelope, CrossPlatformWbrainManifest, CrossPoolTemporalPredictor,
    CuriosityJournalPrompt, DecisionTrace, JournalPreLabel, NativeWbrainSaveReport,
    NativeWbrainVerifyReport, NextStatePrediction, PaceAnomalyReport, PartCollection,
    PartVariables, SensoryContextMetadata, SensoryManifold, SensoryObservationOutput,
    SensoryTokenAtomEncoding, SilhouetteDescriptor, StoredSilhouetteObservation, StructuralPart,
    TemporalTransitionRule, VariableRange, POOL_SENSORY_CONTEXT, POOL_SENSORY_KINEMATICS,
    POOL_SENSORY_PARTS, POOL_SENSORY_SEMANTIC, POOL_SENSORY_SILHOUETTE,
    SILHOUETTE_COORDINATE_SPACE, atomize_silhouette_and_parts, decompose_silhouette_parts,
    default_brain_and_sensory_encodings, ensure_sensory_pools, extract_manifold_coordinates,
    is_valid_silhouette_svg_path, isolate_foreground_mask, sha256_bytes, sha256_hex,
    trace_mask_to_silhouette,
};
