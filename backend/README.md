# Bahir Dar Traffic Intelligence & Enforcement — Production Backend (Stage 1)

This directory is the production-oriented backend foundation for the **Bahir Dar Traffic Intelligence & Enforcement** camera registry.

Stage 1 provides:

- FastAPI application and modular package layout
- PostgreSQL persistence through SQLAlchemy 2.x and Psycopg 3
- Alembic database migrations
- Camera registry CRUD with pagination, status/junction filtering and name search
- Database health checks
- Encrypted-at-rest RTSP credentials with response redaction
- Isolated PostgreSQL tests using Pytest and HTTPX

It deliberately does **not** implement RTSP ingestion, MediaMTX, DeepStream, YOLO/RF-DETR, ANPR, tracking, NATS, evidence generation, a dashboard or deployment orchestration. Those belong to later stages.

The repository directory retains its historical internal name `umojee-vision-lab`; the active product is Bahir Dar Traffic Intelligence & Enforcement. The older Vision Assistant and Mock Meta Glasses Toolkit remain in the top-level `app/`, `static/`, `tests/` and `docs/` directories and are unchanged in behavior.

---

## 1. Architecture

```text
backend/
├── alembic.ini
├── requirements.txt
├── .env.example              # safe template; backend/.env is gitignored
├── app/
│   ├── main.py               # FastAPI factory, error handlers, lifespan
│   ├── core/
│   │   ├── config.py         # Pydantic Settings from backend/.env
│   │   ├── database.py       # async engine, sessions, DeclarativeBase
│   │   ├── exceptions.py     # domain error types
│   │   └── security.py       # RTSP parsing and Fernet credential cipher
│   ├── models/
│   │   └── camera.py         # Camera ORM model, constraints and indexes
│   ├── schemas/
│   │   ├── camera.py         # request/response contracts + validation
│   │   ├── health.py
│   │   └── common.py         # consistent error response model
│   ├── api/
│   │   ├── deps.py
│   │   ├── cameras.py        # /api/v1/cameras
│   │   └── health.py         # /api/v1/health
│   └── services/
│       └── camera_service.py # transactional camera operations
├── migrations/
│   ├── env.py
│   └── versions/20261217_0001_create_cameras.py
└── tests/
    ├── conftest.py
    ├── helpers.py
    ├── test_health.py
    ├── test_cameras.py
    └── test_credentials.py
```

### Request flow

```text
HTTP request
  → FastAPI route
  → request-scoped AsyncSession
  → camera_service
  → SQLAlchemy ORM
  → PostgreSQL 16
  → Pydantic response model
```

The service layer owns transactions and business rules. Routes perform HTTP validation and dependency wiring only. Domain exceptions are converted to one consistent JSON error format.

---

## 2. Requirements

- Python 3.11+ (tested on Python 3.12)
- PostgreSQL 14+ (tested on PostgreSQL 16.16)
- Psycopg 3 SQLAlchemy dialect
- A project virtual environment at `.venv`

Install backend dependencies from the repository root:

```bash
cd ~/Documents/deepseek-harness/default-workspace/umojee-vision-lab
source .venv/bin/activate
pip install -r backend/requirements.txt
```

The top-level `requirements.txt` also includes `-r backend/requirements.txt`, so installing the repository requirements brings in both the older Vision Assistant and this backend.

---

## 3. PostgreSQL setup

The backend requires a dedicated database and a separate test database. Do not use SQLite and do not run tests against the development or production database.

Example using a local PostgreSQL superuser:

```bash
sudo -u postgres psql <<'SQL'
CREATE ROLE bahir_dar LOGIN PASSWORD 'replace-with-a-strong-password';
ALTER ROLE bahir_dar NOSUPERUSER NOCREATEDB NOCREATEROLE;

CREATE DATABASE bahir_dar_traffic OWNER bahir_dar;
CREATE DATABASE bahir_dar_traffic_test OWNER bahir_dar;
SQL
```

The migration creates the `pg_trgm` extension for the name-search index. `pg_trgm` is a trusted PostgreSQL extension, so the database owner can normally create it. If your PostgreSQL installation requires superuser extension management, create it once as an administrator:

```bash
sudo -u postgres psql -d bahir_dar_traffic -c 'CREATE EXTENSION IF NOT EXISTS pg_trgm;'
sudo -u postgres psql -d bahir_dar_traffic_test -c 'CREATE EXTENSION IF NOT EXISTS pg_trgm;'
```

### Connection environment

Copy the template and edit `backend/.env`:

```bash
cp backend/.env.example backend/.env
```

Required values:

```dotenv
DATABASE_URL=postgresql+psycopg://bahir_dar:replace-me@127.0.0.1:5432/bahir_dar_traffic
TEST_DATABASE_URL=postgresql+psycopg://bahir_dar:replace-me@127.0.0.1:5432/bahir_dar_traffic_test
CREDENTIAL_ENCRYPTION_KEY=replace-with-a-fernet-key
```

Generate a Fernet key:

```bash
python -c "import base64, os; print(base64.urlsafe_b64encode(os.urandom(32)).decode())"
```

`backend/.env` is gitignored and should have restrictive permissions:

```bash
chmod 600 backend/.env
```

The backend loads `backend/.env` explicitly. The older Vision Assistant continues to use the top-level `.env`.

### Configuration reference

| Variable | Default | Purpose |
|---|---|---|
| `APP_NAME` | `Bahir Dar Traffic Intelligence & Enforcement API` | OpenAPI title and health service name |
| `APP_VERSION` | `0.1.0` | Application version |
| `ENVIRONMENT` | `development` | `development`, `test` or `production` |
| `API_V1_PREFIX` | `/api/v1` | API prefix |
| `HOST` / `PORT` | `127.0.0.1` / `8010` | Runtime bind settings |
| `DATABASE_URL` | required | PostgreSQL URL using `postgresql+psycopg://` |
| `TEST_DATABASE_URL` | optional | Isolated test database; name must end in `_test` |
| `DATABASE_POOL_SIZE` | `10` | SQLAlchemy pool size |
| `DATABASE_MAX_OVERFLOW` | `20` | Pool overflow |
| `DATABASE_ECHO` | `false` | SQL echo for local debugging only |
| `DATABASE_CONNECT_TIMEOUT_SECONDS` | `5` | Psycopg connection timeout |
| `DATABASE_CHECK_ON_STARTUP` | `true` | Perform `SELECT 1` during application lifespan; failure is logged and the liveness endpoint remains available |
| `CREDENTIAL_ENCRYPTION_KEY` | required | Fernet key for the encrypted RTSP credential payload |
| `CORS_ORIGINS` | empty | Optional comma-separated allow-list |

SQLite URLs, non-PostgreSQL URLs and drivers other than `postgresql+psycopg` are rejected at settings validation time.

---

## 4. Database migrations

Run commands from the repository root:

```bash
alembic -c backend/alembic.ini upgrade head
alembic -c backend/alembic.ini current
alembic -c backend/alembic.ini history
alembic -c backend/alembic.ini check
```

The initial revision is `20261217_0001` (`create_cameras`). It creates:

- `cameras` table
- status, coordinate, frame-rate and non-empty checks
- unique case-insensitive camera name index
- status, junction, created-at and status+junction indexes
- trigram GIN index for name search
- `pg_trgm` extension

To inspect or roll back a local development database:

```bash
alembic -c backend/alembic.ini downgrade base
alembic -c backend/alembic.ini upgrade head
```

The test suite builds the isolated test database from the Alembic migrations, so schema drift and upgrade failures are caught in tests.

---

## 5. Run the FastAPI application

From the repository root:

```bash
source .venv/bin/activate
uvicorn backend.app.main:app --host 127.0.0.1 --port 8010 --reload
```

Endpoints:

- API: `http://127.0.0.1:8010/api/v1`
- Swagger UI: `http://127.0.0.1:8010/docs`
- ReDoc: `http://127.0.0.1:8010/redoc`
- OpenAPI JSON: `http://127.0.0.1:8010/openapi.json`

The legacy Vision Assistant still starts separately with `python run.py` and uses port 8000.

### Startup and health behavior

- `/api/v1/health` is liveness and does not depend on the database.
- `/api/v1/health/database` executes `SELECT 1`.
- At startup, a failed database check is logged while liveness remains available for diagnosis. The database health endpoint returns `503` while PostgreSQL is unavailable.

---

## 6. API reference

All endpoints are under `/api/v1`.

| Method | Endpoint | Success | Purpose |
|---|---|---:|---|
| `POST` | `/cameras` | `201` | Register a camera |
| `GET` | `/cameras` | `200` | Paginated camera list |
| `GET` | `/cameras/{camera_id}` | `200` | Retrieve one camera |
| `PATCH` | `/cameras/{camera_id}` | `200` | Partial update |
| `DELETE` | `/cameras/{camera_id}` | `200` | Soft-delete/deactivate camera |
| `GET` | `/health` | `200` | Application liveness |
| `GET` | `/health/database` | `200` / `503` | PostgreSQL connectivity |

### List query parameters

- `page` — default `1`, minimum `1`
- `page_size` — default `20`, maximum `100`
- `status` — `active`, `inactive`, `maintenance`, `offline`, `unknown`
- `junction` — exact junction/installation location
- `search` — case-insensitive partial camera-name search

### Error format

Errors use one consistent shape:

```json
{
  "status": "error",
  "code": "camera_not_found",
  "message": "Camera was not found."
}
```

Validation errors return `422` with a `details` list of field names and messages; submitted values are intentionally not echoed because a malformed request could contain a credential.

### Examples

Register a camera with embedded RTSP credentials:

```bash
curl -X POST http://127.0.0.1:8010/api/v1/cameras \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "North Gate Main",
    "description": "North-bound approach",
    "junction": "Bealegziaber Junction",
    "latitude": 11.5936,
    "longitude": 37.3908,
    "rtsp_main_url": "rtsp://operator:secret@camera.local:554/main",
    "rtsp_sub_url": "rtsp://operator:secret@camera.local:554/sub",
    "manufacturer": "Acme CCTV",
    "model": "AX-9000",
    "resolution": "1920x1080",
    "frame_rate": 25,
    "codec": "H.265",
    "installation_date": "2026-12-17",
    "status": "active"
  }'
```

The stored and returned RTSP URLs are sanitized (`rtsp://camera.local:554/main`), and the response contains no username, password, encrypted payload or external secret reference. `has_rtsp_credentials` is `true`.

List, filter and search:

```bash
curl 'http://127.0.0.1:8010/api/v1/cameras?page=1&page_size=20&status=active'
curl 'http://127.0.0.1:8010/api/v1/cameras?junction=Bealegziaber%20Junction'
curl 'http://127.0.0.1:8010/api/v1/cameras?search=north'
```

Get and update:

```bash
curl http://127.0.0.1:8010/api/v1/cameras/<camera-uuid>
curl -X PATCH http://127.0.0.1:8010/api/v1/cameras/<camera-uuid> \
  -H 'Content-Type: application/json' \
  -d '{"description": "Moved to new pole", "status": "maintenance"}'
```

Deactivate:

```bash
curl -X DELETE http://127.0.0.1:8010/api/v1/cameras/<camera-uuid>
```

`DELETE` is a soft delete: the row is retained, `status` becomes `inactive`, and the camera can be reactivated with `PATCH {"status": "active"}`.

Credential rotation (always supply both fields unless using URL userinfo):

```bash
curl -X PATCH http://127.0.0.1:8010/api/v1/cameras/<camera-uuid> \
  -H 'Content-Type: application/json' \
  -d '{"rtsp_username": "operator", "rtsp_password": "new-secret"}'
```

---

## 7. Database schema

Table: `cameras`

| Column | Type | Notes |
|---|---|---|
| `id` | UUID | Primary key, generated in Python with `uuid4` |
| `name` | varchar(200) | Required; case-insensitive uniqueness via functional index |
| `description` | text | Optional |
| `junction` | varchar(200) | Required, indexed |
| `latitude` | numeric(9,6) | Optional, range check −90..90 |
| `longitude` | numeric(9,6) | Optional, range check −180..180 |
| `rtsp_main_url` | text | Required; sanitized before storage |
| `rtsp_sub_url` | text | Optional; sanitized before storage |
| `manufacturer` | varchar(128) | Optional |
| `model` | varchar(128) | Optional |
| `resolution` | varchar(32) | Optional |
| `frame_rate` | double precision | Optional, check >0 and ≤240 |
| `codec` | varchar(32) | Optional |
| `installation_date` | date | Optional |
| `status` | varchar(16) | One of active/inactive/maintenance/offline/unknown |
| `encrypted_credentials` | text | Fernet-encrypted JSON credential payload; never returned |
| `credential_ref` | varchar(255) | Reserved reference for a future secrets manager; never returned |
| `created_at` | timestamptz | Server default `now()` |
| `updated_at` | timestamptz | Server default `now()`, updated through ORM updates |

Indexes:

- primary key on `id`
- unique `lower(name)` for case-insensitive duplicate prevention
- `status`
- `junction`
- `created_at`
- `(status, junction)`
- GIN trigram index on `name` using `pg_trgm` for partial name search

---

## 8. Security

- **RTSP credentials are never returned.** Response schemas do not contain `rtsp_username`, `rtsp_password`, `encrypted_credentials` or `credential_ref`.
- **Credentials are encrypted at rest.** A camera credential payload is a Fernet-encrypted JSON object containing username and password. The key is supplied through `CREDENTIAL_ENCRYPTION_KEY`; it is never read from or written to the database.
- **Embedded URL userinfo is removed.** `rtsp://user:password@host/path` becomes `rtsp://host/path` before persistence and API output.
- **Credential validation errors do not echo submitted values.** The request-validation handler returns field names and messages only.
- **The application does not log full RTSP URLs.** Routes do not log request bodies; database errors are logged without request credentials.
- **`credential_ref` is reserved** for a later Vault/KMS/secret-manager integration. It is not exposed in responses.
- **Production key management:** the local Fernet path is a Stage 1 implementation detail. Production should wrap the cipher behind a KMS/secret-manager provider, rotate keys with a key-version field, and use a managed envelope-encryption workflow.
- **Least privilege:** the application role is a database owner for the local development deployment; production should restrict database account privileges to the schemas/objects required by the service.
- **No authentication in Stage 1:** the camera API has no user authentication, authorization or rate limiting yet. Do not expose it to an untrusted network. Authentication and role-based access belong to a later stage.
- **TLS termination** should be provided by the deployment ingress/reverse proxy before any shared use.
- **No plaintext credentials in source control.** `backend/.env` is gitignored; commit only `backend/.env.example` with placeholders.

---

## 9. Tests

The test suite uses a dedicated PostgreSQL database, builds the schema through Alembic, and rejects destructive runs unless the test database name ends in `_test` and differs from the development database.

Run from the repository root:

```bash
source .venv/bin/activate
pytest
```

Run only the Stage 1 backend tests:

```bash
pytest backend/tests
```

You can also run from `backend/`:

```bash
cd backend
../.venv/bin/pytest
```

Coverage includes:

- application startup and route registration
- liveness and database health
- camera registration, listing, retrieval, update and deactivation
- invalid input and malformed UUIDs
- duplicate camera names (including case differences)
- missing cameras
- pagination, status/junction filters and name search
- RTSP credential redaction and encrypted-at-rest storage
- credential rotation and sanitization of conflicting URL/field credentials

The test database is built from the Alembic migration; it is not the production database.

---

## 10. Known limitations and next stage

Stage 1 deliberately stops at the camera registry. Not yet implemented:

- Authentication / RBAC / API keys
- RTSP ingestion, camera reachability checks or stream testing
- MediaMTX / DeepStream / object detection / ANPR / tracking
- NATS or any event streaming
- Evidence storage or clip generation
- Background workers, rate limiting, audit log store or operational dashboards
- Kubernetes/deployment manifests
- Secrets-manager integration beyond the reserved `credential_ref` field

The next stage should add camera connectivity/stream test endpoints and authentication before exposing the API outside a trusted environment.
