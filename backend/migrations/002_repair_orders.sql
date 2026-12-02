-- Doubtful ballots investigated by a run and the repair-bench order ledger.

ALTER TABLE runs
    ADD COLUMN IF NOT EXISTS doubtful_observation_ids jsonb
    CHECK (doubtful_observation_ids IS NULL OR jsonb_typeof(doubtful_observation_ids) = 'array');

CREATE TABLE IF NOT EXISTS repair_orders (
    id uuid PRIMARY KEY,
    run_id uuid NOT NULL REFERENCES runs(id),
    slot_index integer NOT NULL CHECK (slot_index BETWEEN 0 AND 499),
    stand_id text NOT NULL,
    section text NOT NULL,
    sequence_no bigint GENERATED ALWAYS AS IDENTITY UNIQUE,
    source_run_id uuid REFERENCES runs(id),
    reservation_key text,
    basis jsonb NOT NULL CHECK (jsonb_typeof(basis) = 'object'),
    created_by uuid NOT NULL REFERENCES users(id),
    created_at timestamptz NOT NULL DEFAULT now(),
    -- A stand is booked once per run and one seat holds at most one stand.
    UNIQUE (run_id, stand_id),
    UNIQUE (run_id, slot_index)
);

CREATE INDEX IF NOT EXISTS repair_orders_run ON repair_orders (run_id, slot_index);
