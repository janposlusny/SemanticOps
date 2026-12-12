SELECT authorisation_id FROM authorisations
WHERE execution_plan_id = ? AND kind = 'PUBLISH_NEW_RELEASE';
