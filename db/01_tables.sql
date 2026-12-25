-- Payment data -------------------------------------------------------------

CREATE TABLE customers (
    customer_id integer PRIMARY KEY,
    first_name  text NOT NULL,
    last_name   text NOT NULL,
    birth_date  date NOT NULL,
    job         text NOT NULL,
    city        text NOT NULL,
    state       text NOT NULL,
    city_pop    integer NOT NULL,
    lat         double precision NOT NULL,
    long        double precision NOT NULL
);

CREATE TABLE merchants (
    merchant_id integer PRIMARY KEY,
    name        text NOT NULL UNIQUE
);

-- category is here, not in merchants, because a few merchants use more than one.
CREATE TABLE payments (
    payment_id    integer PRIMARY KEY,
    paid_at       timestamp NOT NULL,
    customer_id   integer NOT NULL REFERENCES customers,
    merchant_id   integer NOT NULL REFERENCES merchants,
    category      text NOT NULL,
    amount        numeric(10, 2) NOT NULL CHECK (amount > 0),
    merchant_lat  double precision NOT NULL,
    merchant_long double precision NOT NULL
);
CREATE INDEX ON payments (customer_id, paid_at);
CREATE INDEX ON payments (merchant_id, paid_at);
CREATE INDEX ON payments (paid_at);

-- The answers are kept apart so that the agent can be blocked from reading them.
CREATE TABLE payment_labels (
    payment_id integer PRIMARY KEY REFERENCES payments,
    is_fraud   boolean NOT NULL
);

-- Filled in later stages ---------------------------------------------------

CREATE TABLE model_scores (
    payment_id    integer NOT NULL REFERENCES payments,
    model_version text NOT NULL,
    score         double precision NOT NULL CHECK (score BETWEEN 0 AND 1),
    scored_at     timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (payment_id, model_version)
);

CREATE TABLE investigations (
    investigation_id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    payment_id       integer NOT NULL REFERENCES payments,
    status           text NOT NULL DEFAULT 'running'
                     CHECK (status IN ('running', 'waiting_for_approval', 'approved', 'rejected', 'failed')),
    saved_state      jsonb NOT NULL DEFAULT '{}', -- what a stopped run needs to continue
    created_at       timestamptz NOT NULL DEFAULT now(),
    updated_at       timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE agent_steps (
    investigation_id integer NOT NULL REFERENCES investigations,
    step_number      integer NOT NULL,
    kind             text NOT NULL,
    details          jsonb NOT NULL,
    tokens           integer NOT NULL DEFAULT 0,
    created_at       timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (investigation_id, step_number)
);

-- approved_by and approved_at are required: a report without approval cannot be saved.
CREATE TABLE case_reports (
    investigation_id integer PRIMARY KEY REFERENCES investigations,
    recommendation   text NOT NULL CHECK (recommendation IN ('fraud', 'not_fraud')),
    report           text NOT NULL,
    approved_by      text NOT NULL,
    approved_at      timestamptz NOT NULL
);
