-- FAIL leaves earlier writes intact so the service must roll back the transaction.
CREATE TEMP TRIGGER fail_approval {fault}
BEGIN
    SELECT RAISE(FAIL, 'injected approval failure');
END;
