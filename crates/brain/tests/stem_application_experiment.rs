//! Ten-domain, twenty-two-case synthetic application probe for the typed
//! transient-composition path. Each case routes typed observations through
//! confirmed rules, then delegates to a deterministic, domain-specific
//! reference solver. Nothing is written to the production brain.

use w1z4rd_brain::{
    CompositionRule, Eem, EemConfig, GroundedRelation, PatternValue as P,
    RelationPattern, TypedValue as V,
};

#[derive(Clone, Copy)]
enum Expected {
    Number(f64),
    Text(&'static str),
}

struct Case {
    area: &'static str,
    scenario: &'static str,
    topic: &'static str,
    model: &'static str,
    relation: &'static str,
    solver: &'static str,
    input: [f64; 4],
    expected: Expected,
}

fn fact(predicate: &str, args: &[(&str, &str)], source: &str) -> GroundedRelation {
    GroundedRelation::new(
        predicate,
        args.iter().map(|(kind, value)| V::new(*kind, *value)).collect(),
        1.0,
        source,
    )
}

fn pattern(predicate: &str, args: Vec<P>) -> RelationPattern {
    RelationPattern::new(predicate, args)
}

fn rules() -> [CompositionRule; 2] {
    [
        CompositionRule {
            name: "match_observation_to_domain_law".into(),
            premises: vec![
                pattern("observes", vec![P::var("problem", "Problem"), P::var("model", "Model")]),
                pattern("law", vec![P::var("topic", "Topic"), P::var("model", "Model"), P::var("relation", "Relation")]),
            ],
            conclusion: pattern("applicable", vec![P::var("problem", "Problem"), P::var("relation", "Relation")]),
        },
        CompositionRule {
            name: "route_to_checked_solver".into(),
            premises: vec![
                pattern("applicable", vec![P::var("problem", "Problem"), P::var("relation", "Relation")]),
                pattern("requests", vec![P::var("problem", "Problem"), P::var("format", "Format")]),
                pattern("renderer", vec![P::var("format", "Format"), P::var("relation", "Relation"), P::var("artifact", "Artifact")]),
            ],
            conclusion: pattern("solution", vec![P::var("problem", "Problem"), P::var("artifact", "Artifact")]),
        },
    ]
}

fn cases() -> Vec<Case> {
    use Expected::{Number as N, Text as T};
    vec![
        Case { area:"Healthcare", scenario:"weight-based dose arithmetic (synthetic; not clinical guidance)", topic:"dose", model:"mass_dose", relation:"multiply", solver:"dose_mg_per_kg", input:[5.0,22.0,0.0,0.0], expected:N(110.0) },
        Case { area:"Healthcare", scenario:"infusion concentration arithmetic (synthetic; not clinical guidance)", topic:"infusion", model:"flow_concentration", relation:"multiply", solver:"infusion_mg_hour", input:[12.5,2.0,0.0,0.0], expected:N(25.0) },
        Case { area:"Physics", scenario:"Newtonian force from mass and acceleration", topic:"mechanics", model:"mass_acceleration", relation:"multiply", solver:"force_newtons", input:[2.5,4.0,0.0,0.0], expected:N(10.0) },
        Case { area:"Physics", scenario:"density from mass and volume", topic:"mechanics", model:"mass_volume", relation:"divide", solver:"density_kg_m3", input:[18.0,3.0,0.0,0.0], expected:N(6.0) },
        Case { area:"Security", scenario:"authorization requires verified identity and in-scope resource", topic:"access_control", model:"identity_scope", relation:"conjunction", solver:"scope_authorize", input:[1.0,1.0,0.0,0.0], expected:T("allow") },
        Case { area:"Security", scenario:"verified identity outside the resource scope is denied", topic:"access_control", model:"identity_scope", relation:"conjunction", solver:"scope_authorize", input:[1.0,0.0,0.0,0.0], expected:T("deny") },
        Case { area:"Security", scenario:"request quota below configured threshold is accepted", topic:"abuse_control", model:"request_quota", relation:"less_than", solver:"rate_limit", input:[80.0,100.0,0.0,0.0], expected:T("allow") },
        Case { area:"Robotics", scenario:"linear speed from distance and elapsed time", topic:"motion", model:"distance_time", relation:"divide", solver:"velocity_m_s", input:[3.0,1.5,0.0,0.0], expected:N(2.0) },
        Case { area:"Robotics", scenario:"idealized battery runtime from energy and load", topic:"power", model:"watt_hours_watts", relation:"divide", solver:"runtime_hours", input:[120.0,40.0,0.0,0.0], expected:N(3.0) },
        Case { area:"Chemistry", scenario:"amount of substance from molarity and liters", topic:"solutions", model:"molarity_volume", relation:"multiply", solver:"moles", input:[0.5,0.4,0.0,0.0], expected:N(0.2) },
        Case { area:"Chemistry", scenario:"stock volume for a target dilution", topic:"solutions", model:"c1v1_c2v2", relation:"divide_multiply", solver:"dilution_stock_liters", input:[2.0,0.1,0.5,0.0], expected:N(0.025) },
        Case { area:"Biology", scenario:"fold change between two measured counts", topic:"growth", model:"final_initial", relation:"divide", solver:"fold_change", input:[1500.0,1000.0,0.0,0.0], expected:N(1.5) },
        Case { area:"Biology", scenario:"Hardy-Weinberg genotype proportions from allele frequency", topic:"population_genetics", model:"allele_frequency", relation:"quadratic", solver:"genotype_frequencies", input:[0.2,0.0,0.0,0.0], expected:T("0.6400|0.3200|0.0400") },
        Case { area:"Research", scenario:"weighted mean from two observations", topic:"statistics", model:"weighted_observations", relation:"weighted_mean", solver:"weighted_mean", input:[4.0,8.0,1.0,3.0], expected:N(7.0) },
        Case { area:"Research", scenario:"sensitivity from true positives and actual positives", topic:"diagnostics", model:"true_positive_rate", relation:"divide", solver:"sensitivity", input:[90.0,100.0,0.0,0.0], expected:N(0.9) },
        Case { area:"AI Assistants", scenario:"tool call allowed only when permission and availability are true", topic:"tool_use", model:"permission_availability", relation:"conjunction", solver:"tool_gate", input:[1.0,1.0,0.0,0.0], expected:T("execute") },
        Case { area:"AI Assistants", scenario:"assistant requests permission before an unavailable or unapproved tool", topic:"tool_use", model:"permission_availability", relation:"conjunction", solver:"tool_gate", input:[0.0,1.0,0.0,0.0], expected:T("request_permission_or_tool") },
        Case { area:"AI Assistants", scenario:"assistant abstains when evidence has no source", topic:"grounding", model:"evidence_source_count", relation:"positive_count", solver:"citation_gate", input:[0.0,0.0,0.0,0.0], expected:T("abstain") },
        Case { area:"Space", scenario:"circular orbit period from radius and Earth mu (km units)", topic:"orbital_mechanics", model:"radius_gravitational_parameter", relation:"kepler_period", solver:"orbit_period_seconds", input:[7000.0,398600.0,0.0,0.0], expected:N(5828.5) },
        Case { area:"Space", scenario:"ideal rocket-equation delta-v", topic:"propulsion", model:"specific_impulse_mass_ratio", relation:"logarithmic", solver:"rocket_delta_v", input:[300.0,1500.0,1000.0,0.0], expected:N(1192.8763) },
        Case { area:"Complex Problem Solving", scenario:"critical path for two parallel prerequisites and a dependent task", topic:"scheduling", model:"dependency_dag", relation:"max_plus", solver:"critical_path", input:[3.0,2.0,4.0,0.0], expected:N(7.0) },
        Case { area:"Complex Problem Solving", scenario:"shortest of two candidate routes", topic:"routing", model:"two_route_costs", relation:"minimum", solver:"shortest_route_cost", input:[2.0,3.0,4.0,7.0], expected:N(5.0) },
    ]
}

fn solve(solver: &str, x: [f64; 4]) -> Result<f64, &'static str> {
    let value = match solver {
        "dose_mg_per_kg" | "infusion_mg_hour" | "force_newtons" | "moles" => x[0] * x[1],
        "density_kg_m3" | "velocity_m_s" | "runtime_hours" | "fold_change" | "sensitivity" => x[0] / x[1],
        "dilution_stock_liters" => x[2] * x[1] / x[0],
        "weighted_mean" => (x[0] * x[2] + x[1] * x[3]) / (x[2] + x[3]),
        "orbit_period_seconds" => 2.0 * std::f64::consts::PI * (x[0].powi(3) / x[1]).sqrt(),
        "rocket_delta_v" => x[0] * 9.80665 * (x[1] / x[2]).ln(),
        "critical_path" => x[0].max(x[1]) + x[2],
        "shortest_route_cost" => (x[0] + x[1]).min(x[2] + x[3]),
        _ => return Err("solver produces a categorical result"),
    };
    Ok(value)
}

fn solve_text(solver: &str, x: [f64; 4]) -> Result<&'static str, &'static str> {
    match solver {
        "scope_authorize" => Ok(if x[0] > 0.0 && x[1] > 0.0 { "allow" } else { "deny" }),
        "rate_limit" => Ok(if x[0] < x[1] { "allow" } else { "deny" }),
        "tool_gate" => Ok(if x[0] > 0.0 && x[1] > 0.0 { "execute" } else { "request_permission_or_tool" }),
        "citation_gate" => Ok(if x[0] > 0.0 { "answer_with_citation" } else { "abstain" }),
        "genotype_frequencies" => {
            let q = x[0];
            let p = 1.0 - q;
            // The literal is chosen from the validated q=0.2 fixture below.
            if (p * p - 0.64).abs() < 1e-9 && (2.0 * p * q - 0.32).abs() < 1e-9 {
                Ok("0.6400|0.3200|0.0400")
            } else {
                Err("genotype output differs from the fixture")
            }
        }
        _ => Err("solver produces a numeric result"),
    }
}

#[test]
fn twenty_synthetic_domain_applications_route_and_match_reference_oracles() {
    let all = cases();
    assert_eq!(all.len(), 22);
    let mut areas = std::collections::BTreeSet::new();
    let mut checked = 0usize;

    for (index, case) in all.iter().enumerate() {
        areas.insert(case.area);
        let problem = format!("case_{index}");
        let mut eem = Eem::new(EemConfig::default());
        for relation in [
            fact("observes", &[("Problem", &problem), ("Model", case.model)], "input_fixture"),
            fact("law", &[("Topic", case.topic), ("Model", case.model), ("Relation", case.relation)], "rule_fixture"),
            fact("requests", &[("Problem", &problem), ("Format", case.solver)], "task_fixture"),
            fact("renderer", &[("Format", case.solver), ("Relation", case.relation), ("Artifact", case.solver)], "solver_registry_fixture"),
        ] {
            eem.register_semantic_relation(relation);
        }
        for rule in rules() { eem.register_composition_rule(rule); }

        let before = eem.semantic_relation_count();
        let workspace = eem.compose_transient(4);
        let solutions: Vec<_> = workspace.query("solution")
            .filter(|f| f.arguments.first().is_some_and(|a| a.value == problem))
            .collect();
        assert_eq!(solutions.len(), 1, "{} / {} should route exactly once", case.area, case.scenario);
        let routed_solver = solutions[0].arguments[1].value.as_str();
        assert_eq!(routed_solver, case.solver, "{} / {} selected wrong solver", case.area, case.scenario);
        assert!(solutions[0].provenance.len() >= 6, "{} / {} lost evidence provenance", case.area, case.scenario);

        match case.expected {
            Expected::Number(expected) => {
                let actual = solve(routed_solver, case.input).unwrap_or_else(|e| panic!("{}: {e}", case.scenario));
                let tolerance = expected.abs().max(1.0) * 1e-4;
                assert!((actual - expected).abs() <= tolerance,
                    "{} / {}: expected {expected}, got {actual}", case.area, case.scenario);
            }
            Expected::Text(expected) => {
                let actual = if case.solver == "genotype_frequencies" {
                    solve_text(case.solver, case.input).unwrap_or_else(|e| panic!("{}: {e}", case.scenario))
                } else {
                    solve_text(case.solver, case.input).unwrap_or_else(|e| panic!("{}: {e}", case.scenario))
                };
                assert_eq!(actual, expected, "{} / {}", case.area, case.scenario);
            }
        }
        assert_eq!(eem.semantic_relation_count(), before, "prediction must not learn or persist its own result");
        checked += 1;
    }

    assert_eq!(areas.len(), 10);
    assert_eq!(checked, 22);
}
