## MODIFIED Requirements

### Requirement: W1 Advertised recipes have an explicit acceptance inventory

Release qualification SHALL reconcile current public scenario discovery with advertised runnable recipes, their task/backend prerequisites and required CLI, visual, learning and recovery proofs. Missing or newly discovered recipes SHALL be reported until classified. Ordinary behavior tests SHALL NOT require a historical recipe count, source spelling or edits to archived specifications.

#### Scenario: A registered scenario has no acceptance row
- **WHEN** a new recipe appears through normal discovery
- **THEN** current qualification identifies it as unclassified and cannot claim complete inventory coverage until resolved. A test of an existing recipe remains valid; unavailable external integrations are not reported as passing.
