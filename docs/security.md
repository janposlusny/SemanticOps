# Access and data handling

[Workflow services](../src/semanticops/services/workflow.py) enforce permissions using
`ActorContext`. The Streamlit identity selector supplies local fixtures. Anyone with direct
access to the checkout or databases can read the sample data.

## Local example contract

| Role | Authority |
| --- | --- |
| Stakeholder | Edit bounded drafts, evaluate and submit. See gate outcomes only. |
| Reviewer | Inspect aggregate evidence, approve or reject, extend budgets, publish and roll back. |
| Operator | Register contracts, manage execution and recovery, extend budgets, publish and roll back. |
| Governance | Register contracts, evaluate acceptance and inspect restricted record-level failures. |
| Execution | Evaluate acceptance, materialise, publish and converge production results. |

The [contract](../src/semanticops/demo/customer_sentiment.yaml) forbids approving one's own
submission even when the submitter has both roles. Stakeholders cannot supply SQL or arbitrary
endpoints.
Rate limits constrain repeated probing of the acceptance set. Rotate the dataset and audit
submissions because even pass/fail outcomes reveal information.

Keep raw conversation text out of audit events, failure records and MLflow tags. Results can
contain excerpts. Erasure must remove results and failures and prevent stale attempts from
writing them back. See [ADR-0005](../DECISIONS.md#adr-0005).

## Deployment requirements

Resolve identity and roles on the server from trusted workspace identity and group membership.
Audit the human actor and acting principal separately. Restrict acceptance data to governance
and execution identities. Grant publication history writes only to the publisher. A blind insert
can bypass publication checks. See [workspace evidence and outstanding checks](../STATUS.md).
