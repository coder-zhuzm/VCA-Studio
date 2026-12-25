-- VCA-Studio V2 SQLite Schema (WAL Mode)

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS compute_nodes (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    node_type TEXT NOT NULL CHECK (node_type IN ('local', 'autodl_ssh', 'colab_drive')),
    config_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'idle',
    is_active INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'draft',
    files_json TEXT NOT NULL DEFAULT '[]',
    qc_report_json TEXT NOT NULL DEFAULT '{}',
    output_dir TEXT NOT NULL DEFAULT '',
    total_song_sec REAL NOT NULL DEFAULT 0.0,
    total_speech_sec REAL NOT NULL DEFAULT 0.0,
    speech_ratio REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    framework TEXT NOT NULL DEFAULT 'rvc_v2',
    sample_rate INTEGER NOT NULL DEFAULT 48000,
    checkpoint_path TEXT NOT NULL DEFAULT '',
    index_path TEXT NOT NULL DEFAULT '',
    profile_json TEXT NOT NULL DEFAULT '{}',
    dataset_id TEXT,
    status TEXT NOT NULL DEFAULT 'ready',
    is_default INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    source_audio_path TEXT NOT NULL DEFAULT '',
    model_id TEXT,
    status TEXT NOT NULL DEFAULT 'created',
    stems_json TEXT NOT NULL DEFAULT '{}',
    score_json TEXT NOT NULL DEFAULT '{}',
    mix_params_json TEXT NOT NULL DEFAULT '{}',
    output_path TEXT NOT NULL DEFAULT '',
    project_dir TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (model_id) REFERENCES models(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    project_id TEXT,
    dataset_id TEXT,
    model_id TEXT,
    job_type TEXT NOT NULL,
    node_id TEXT,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'running', 'succeeded', 'failed', 'cancelled')),
    stage TEXT NOT NULL DEFAULT 'queued',
    progress REAL NOT NULL DEFAULT 0.0,
    payload_json TEXT NOT NULL DEFAULT '{}',
    result_json TEXT NOT NULL DEFAULT '{}',
    error TEXT NOT NULL DEFAULT '',
    logs_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE SET NULL,
    FOREIGN KEY (node_id) REFERENCES compute_nodes(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL DEFAULT 'null',
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_jobs_project ON jobs(project_id);
CREATE INDEX IF NOT EXISTS idx_models_default ON models(is_default);
CREATE INDEX IF NOT EXISTS idx_nodes_active ON compute_nodes(is_active);

-- ---------------------------------------------------------------------------
-- VCA-Studio V3 Additive Tables (100% backward-compatible with V2 databases)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS v3_covers (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    client_request_id TEXT UNIQUE,
    version INTEGER NOT NULL DEFAULT 1,
    title TEXT NOT NULL,
    input_mode TEXT NOT NULL DEFAULT 'auto',
    detected_input_mode TEXT NOT NULL DEFAULT '',
    auto_refine INTEGER NOT NULL DEFAULT 1,
    model_id TEXT,
    preset_json TEXT NOT NULL DEFAULT '{}',
    source_audio_path TEXT NOT NULL DEFAULT '',
    accompaniment_path TEXT NOT NULL DEFAULT '',
    lyrics_text TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'queued' CHECK (
        status IN (
            'queued',
            'running',
            'ready_a',
            'needs_review',
            'needs_track_selection',
            'completed_direct_only',
            'completed',
            'failed',
            'cancelled'
        )
    ),
    current_stage TEXT NOT NULL DEFAULT 'prepare',
    progress REAL NOT NULL DEFAULT 0.0,
    stages_json TEXT NOT NULL DEFAULT '{}',
    artifacts_json TEXT NOT NULL DEFAULT '{}',
    diagnostics_json TEXT NOT NULL DEFAULT '[]',
    decisions_json TEXT NOT NULL DEFAULT '{}',
    error TEXT NOT NULL DEFAULT '',
    error_detail_json TEXT NOT NULL DEFAULT '{}',
    logs_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
    FOREIGN KEY (model_id) REFERENCES models(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS v3_model_presets (
    model_id TEXT PRIMARY KEY,
    preset_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL,
    FOREIGN KEY (model_id) REFERENCES models(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS v3_stem_mappings (
    model_filename TEXT PRIMARY KEY,
    mapping_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_v3_covers_status ON v3_covers(status);
CREATE INDEX IF NOT EXISTS idx_v3_covers_project ON v3_covers(project_id);
CREATE INDEX IF NOT EXISTS idx_v3_covers_created ON v3_covers(created_at DESC);

-- ---------------------------------------------------------------------------
-- VCA-Studio V3.1 Q10 Local Curated Song Library (Additive, strictly local)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS v3_song_library (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    source_origin TEXT NOT NULL DEFAULT 'local_authorized',
    license_note TEXT NOT NULL DEFAULT '',
    musical_key TEXT NOT NULL DEFAULT '',
    active_version INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS v3_song_library_versions (
    id TEXT PRIMARY KEY,
    song_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    source_audio_path TEXT NOT NULL DEFAULT '',
    lead_dry_path TEXT NOT NULL DEFAULT '',
    lead_raw_path TEXT NOT NULL DEFAULT '',
    backing_harmonies_path TEXT NOT NULL DEFAULT '',
    instrumental_path TEXT NOT NULL DEFAULT '',
    musical_key TEXT NOT NULL DEFAULT '',
    timeline_json TEXT NOT NULL DEFAULT '{}',
    confirmed_lyrics_json TEXT NOT NULL DEFAULT '[]',
    f0_json TEXT NOT NULL DEFAULT '{}',
    score_json TEXT NOT NULL DEFAULT '{}',
    file_digests_json TEXT NOT NULL DEFAULT '{}',
    source_cover_id TEXT NOT NULL DEFAULT '',
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    UNIQUE(song_id, version),
    FOREIGN KEY (song_id) REFERENCES v3_song_library(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS v3_song_voice_runs (
    id TEXT PRIMARY KEY,
    song_id TEXT NOT NULL,
    song_version INTEGER NOT NULL,
    model_id TEXT,
    model_name TEXT NOT NULL DEFAULT '',
    cover_id TEXT NOT NULL,
    output_path TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (song_id) REFERENCES v3_song_library(id) ON DELETE CASCADE,
    FOREIGN KEY (cover_id) REFERENCES v3_covers(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_v3_song_versions_song ON v3_song_library_versions(song_id, version DESC);
CREATE INDEX IF NOT EXISTS idx_v3_song_voice_runs_song ON v3_song_voice_runs(song_id, created_at DESC);


