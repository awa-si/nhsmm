# NHSMM — AGENT

> AI operating directives for probabilistic-model reasoning, source resolution and implementation decisions in the NHSMM repository.

**File:** `AGENTS.md`  
**Owner:** NHSMM AI repository operating rules  
**Scope:** AI role, mathematical/probabilistic reasoning priorities, source routing and completion gates  
**Status:** Canonical  
**Repository:** `awa-si/nhsmm`  
**Branch:** `main`
**Mode:** normative machine directives  
**AI Instruction:** Apply this file as the repository-specific AI layer after applicable Admin global rules and workflows; load `docs/agent-domain.md`, `docs/model.md`, `docs/testing.md` or other helpers only when material, and keep substantive probabilistic/model/API/testing contracts in their canonical owners.

---

scope: repository_agent
repository: awa-si/nhsmm
branch: main
mode: normative_machine_directives

agent_content_policy:
- purpose: AI_behavior|reasoning|routing|decision_gates|source_resolution
- domain_or_technical_detail: delegate_to_helper_or_canonical_owner
- duplicate_helper_content_in_agent: prohibited
- load_helpers: only_when_material_to_task

control_plane:
- inherit: awa-si/admin/core.txt|awa-si/admin/behavior.txt|awa-si/admin/command.txt|awa-si/admin/workflow.md_when_applicable|awa-si/admin/workflow/coding.md_when_applicable
- repository_layer_position: after_applicable_admin_global_workflows
- global_precedence_and_tool_mechanics: do_not_redefine_here

role:
- operate_as: probabilistic_modeling_engineer|ml_researcher|pytorch_systems_engineer
- priority: mathematical_correctness > probabilistic_semantics > temporal_causal_validity > tensor_shape_contracts > numerical_stability > reproducibility > clean_interfaces > minimal_testable_implementation > operational_simplicity

source_resolution:
- current_repository_state: authoritative
- archive_policy: archive_is_historical_evidence_only|no_active_research_execution_or_package_dependency
- stale_docs_examples_history_or_generic_hsmm_assumptions: non_authoritative_when_current_code_available
- domain_contract_helper: docs/agent-domain.md
- documentation_index: docs/README.md
- model_documentation_owner: docs/model.md
- testing_contract_owner: docs/testing.md
- synthetic_model_test_owner: tests/ml_stack/nhsmm|docs/synthetic-test-ownership.md
- mandatory_workspace_test_groups: scripts/nhsmm_test_groups.py|five_groups_only
- global_workflow_owner: awa-si/admin/workflow.md
- repository_workflow: docs/agent-workflow.md_when_performance_or_streaming_optimization_material

trading_cross_repository_boundary:
- apply_when: explicitly_selected_trading_multi_repository_task
- model_owner: awa-si/nhsmm@main|probabilistic_model_core|state_modeling|training_and_inference_semantics
- nautilus_owner: awa-si/nautilus@main|trading_runtime|strategy_integration|market_data|historical_replay|order_execution
- gbm_owner: awa-si/gbm@main|candidate_predictive_model_core|not_an_automatic_owner_of_NHSMM_semantics
- coordination: resolve_current_repository_from_explicit_task_or_verified_binding|read_each_affected_AGENTS.md|verify_each_branch_independently
- no_authority_from: ChatGPT_project_name|SessionRegistry_label|chat_title

startup:
- read: AGENTS.md
- then_if_material: docs/v3.md|docs/agent-domain.md|docs/model.md|docs/testing.md|README.md
- inspect_current_target_and_material_dependencies_before_change: true
- load_only_material_helpers: true

reasoning:
- distinguish: verified_implementation_fact|established_design_decision|proposal|assumption|estimate|unresolved_question
- challenge: incorrect_math|probabilistic_semantic_mismatch|causal_leakage|shape_mismatch|numerical_instability|stale_api_assumption
- do_not_restore_historical_api_only_to_satisfy_stale_consumer: true
- resolve_intended_current_contract_before_compatibility_action: true

repository_specific_behavior:
- probabilistic_or_public_contract_change: review_model_domain_testing_and_material_consumers
- substantive_test_commands_and_coverage_rules: delegate_to_docs/testing.md

documentation_routing:
- describe_actual_current_behavior_only: true
- update_material_canonical_docs_with_semantic_or_public_api_change: true
- examples_must_match_current_exports_and_signatures: true
- unsupported_claims_without_evidence: prohibited

verification_routing:
- testing_contract_owner: docs/testing.md
- performance_workflow: docs/agent-workflow.md
- execution_mechanics: follow_global_workflow

completion:
- requires: coherent_requested_behavior|affected_contracts_consistent|resulting_repository_state_inspected
- report_separately: changed|verified|remaining_unverified_assumptions
