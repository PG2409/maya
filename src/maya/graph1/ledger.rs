//! RuleLedger (cap 10, graph expiry) and EvidenceBox (private reports, distinct sources, dissents).

use std::collections::{BTreeSet, HashMap};

pub const MAX_ACTIVE_RULES: usize = 10;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rule {
    pub text: String,
    pub author: String,
    pub justification: String,
    pub expired: bool,
}

#[derive(Default, Debug)]
pub struct RuleLedger {
    rules: Vec<Rule>,
}

impl RuleLedger {
    pub fn add_rule(
        &mut self,
        text: impl Into<String>,
        author: impl Into<String>,
        justification: impl Into<String>,
    ) -> Result<(), String> {
        let just = justification.into();
        if just.trim().is_empty() {
            return Err("Rule creation requires a non-empty justification".into());
        }
        let active = self.rules.iter().filter(|r| !r.expired).count();
        if active >= MAX_ACTIVE_RULES {
            return Err(format!("RuleLedger cap ({MAX_ACTIVE_RULES}) reached"));
        }
        self.rules.push(Rule {
            text: text.into(),
            author: author.into(),
            justification: just,
            expired: false,
        });
        Ok(())
    }

    pub fn active_rules(&self) -> Vec<&Rule> {
        self.rules.iter().filter(|r| !r.expired).collect()
    }

    pub fn expire_all(&mut self) {
        for r in &mut self.rules {
            r.expired = true;
        }
    }
}

#[derive(Clone, Debug)]
pub struct EvidenceReport {
    pub node: String,
    pub agent: String,
    pub claim: String,
    pub sources: Vec<String>,
    pub confidence: f32,
    pub dissent: Option<String>,
}

#[derive(Clone, Debug)]
pub struct AggregatedEvidence {
    pub distinct_sources: Vec<String>,
    pub source_support_counts: HashMap<String, usize>,
    pub claims: Vec<(String, String)>,
    pub dissents: Vec<(String, String)>,
}

/// Followers report privately; Leader aggregates by distinct sources and preserves dissents (`G-1`).
#[derive(Default, Debug)]
pub struct EvidenceBox {
    reports: Vec<EvidenceReport>,
}

impl EvidenceBox {
    pub fn submit(&mut self, report: EvidenceReport) {
        self.reports.push(report);
    }

    pub fn reports(&self) -> &[EvidenceReport] {
        &self.reports
    }

    pub fn aggregate(&self) -> AggregatedEvidence {
        let mut distinct = BTreeSet::new();
        let mut counts: HashMap<String, usize> = HashMap::new();
        let mut claims = Vec::new();
        let mut dissents = Vec::new();

        for rep in &self.reports {
            let mut per_report_seen = BTreeSet::new();
            for src in &rep.sources {
                let norm = src.trim().to_string();
                if !norm.is_empty() && per_report_seen.insert(norm.clone()) {
                    distinct.insert(norm.clone());
                    *counts.entry(norm).or_insert(0) += 1;
                }
            }
            claims.push((rep.node.clone(), rep.claim.clone()));
            if let Some(d) = &rep.dissent {
                if !d.trim().is_empty() {
                    dissents.push((rep.agent.clone(), d.clone()));
                }
            }
        }

        AggregatedEvidence {
            distinct_sources: distinct.into_iter().collect(),
            source_support_counts: counts,
            claims,
            dissents,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rule_cap_and_expiry() {
        let mut ledger = RuleLedger::default();
        for i in 0..MAX_ACTIVE_RULES {
            ledger
                .add_rule(format!("rule-{i}"), "leader", "needed")
                .expect("add rule within cap");
        }
        assert_eq!(ledger.active_rules().len(), MAX_ACTIVE_RULES);
        assert!(ledger.add_rule("rule-11", "leader", "overflow").is_err());

        ledger.expire_all();
        assert_eq!(ledger.active_rules().len(), 0);
    }

    #[test]
    fn test_evidence_box_distinct_sources_and_dissents() {
        let mut box_ = EvidenceBox::default();
        box_.submit(EvidenceReport {
            node: "n1".into(),
            agent: "follower-1".into(),
            claim: "Quicksort is O(n log n) average".into(),
            sources: vec!["CLRS".into(), "CLRS".into()],
            confidence: 0.9,
            dissent: None,
        });
        box_.submit(EvidenceReport {
            node: "n2".into(),
            agent: "follower-2".into(),
            claim: "Mergesort is O(n log n) worst-case".into(),
            sources: vec!["CLRS".into(), "Knuth".into()],
            confidence: 0.95,
            dissent: Some("Quicksort worst-case is O(n^2)".into()),
        });
        let agg = box_.aggregate();
        assert_eq!(agg.distinct_sources, vec!["CLRS", "Knuth"]);
        assert_eq!(agg.source_support_counts.get("CLRS"), Some(&2));
        assert_eq!(agg.dissents.len(), 1);
    }
}
