-- SQLite schema for a personal ARV / precognitive free-response experiment.
-- trials_flat (view) has exactly the columns arv_analysis.py reads from CSV.
PRAGMA foreign_keys = ON;

CREATE TABLE targets (
  target_id   TEXT PRIMARY KEY,          -- P0001
  file        TEXT NOT NULL,
  sha256      TEXT NOT NULL,
  category    TEXT,                       -- water / building / animal ... (distinctness)
  added_utc   TEXT
);

CREATE TABLE trials (
  trial_id        TEXT PRIMARY KEY,       -- T0001
  protocol        TEXT CHECK (protocol IN ('arv_binary','arv_multi','rng_precog')),
  viewer_id       TEXT,
  n_candidates    INTEGER NOT NULL CHECK (n_candidates BETWEEN 2 AND 8),
  event           TEXT,                   -- exact, pre-registered outcome definition
  outcome_set     TEXT,                   -- JSON list, e.g. ["up","down"]
  pass_margin     REAL DEFAULT 0,
  tasked_utc      TEXT NOT NULL,
  block_id        INTEGER,                -- randomisation block (factorial design)
  cond_meditation INTEGER CHECK (cond_meditation IN (0,1)),
  cond_breathing  INTEGER CHECK (cond_breathing IN (0,1)),
  cond_caffeine   INTEGER CHECK (cond_caffeine IN (0,1)),   -- blinded capsule code resolved after study
  capsule_code    TEXT
);

CREATE TABLE sessions (
  trial_id          TEXT PRIMARY KEY REFERENCES trials(trial_id),
  session_start_utc TEXT, session_end_utc TEXT,
  session_locked_utc TEXT NOT NULL,
  files_sha256      TEXT NOT NULL,        -- JSON {filename: sha256}
  transcript        TEXT,                 -- typed descriptors (for text judging)
  confidence        INTEGER,              -- viewer 0-100, rated before draw
  sleep_hours REAL, hrv_rmssd_ms REAL, resting_hr REAL, kp_index REAL,
  notes TEXT
);

CREATE TABLE judgments (
  trial_id        TEXT PRIMARY KEY REFERENCES trials(trial_id),
  candidates      TEXT NOT NULL,          -- JSON {A: target_id, ...}
  judge_method    TEXT,                   -- human_blind | clip | vlm | consensus
  judge_id        TEXT,
  ranks           TEXT NOT NULL,          -- JSON {A:1, B:3, ...}
  scores_json     TEXT,                   -- JSON {A:0.31, ...} continuous scores
  judge_top_label TEXT NOT NULL,
  pass            INTEGER DEFAULT 0,
  judged_utc      TEXT NOT NULL
);

CREATE TABLE outcomes (
  trial_id           TEXT PRIMARY KEY REFERENCES trials(trial_id),
  mapping            TEXT,                -- JSON {outcome: label}; NULL for rng_precog
  assigned_utc       TEXT,
  predicted_outcome  TEXT,
  actual_outcome     TEXT NOT NULL,
  outcome_source     TEXT,                -- URL / data vendor / RNG
  feedback_label     TEXT NOT NULL,
  rank_of_feedback_target INTEGER NOT NULL,
  hit                INTEGER NOT NULL CHECK (hit IN (0,1)),
  resolved_utc       TEXT NOT NULL,
  -- money layer (paper trading only until the decision rule allows otherwise)
  stake REAL, decimal_odds_net REAL, pnl REAL
);

CREATE VIEW trials_flat AS
SELECT t.trial_id, t.protocol, t.viewer_id, j.judge_method, t.n_candidates, t.event,
       t.tasked_utc, s.session_locked_utc, j.judged_utc, o.resolved_utc,
       o.feedback_label, j.judge_top_label, o.rank_of_feedback_target, j.scores_json,
       o.predicted_outcome, o.actual_outcome, j.pass, o.hit, s.confidence,
       t.cond_meditation, t.cond_breathing, t.cond_caffeine, t.block_id,
       s.sleep_hours, s.hrv_rmssd_ms, s.kp_index
FROM trials t JOIN sessions s USING (trial_id) JOIN judgments j USING (trial_id)
JOIN outcomes o USING (trial_id);
