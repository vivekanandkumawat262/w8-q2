from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

import hashlib
import json
import math
import re
import unicodedata
from datetime import datetime, timezone, timedelta


app = FastAPI()


# ============================================================
# STATE
# ============================================================

# runId -> {
#     "input": canonical selection input,
#     "response": complete selection response,
#     "success": bool
# }
RUNS = {}


# ============================================================
# CONSTANTS
# ============================================================

SAFE_INT_MAX = 9007199254740991

SELECT_CODES = {
    "INVALID_INPUT",
    "TRIAL_LIMIT_EXCEEDED",
    "NO_SUCCESSFUL_TRIAL",
}

EVAL_CODES = {
    "INVALID_INPUT",
    "INVALID_LINEAGE",
    "INVALID_TEST_ROW",
    "AGGREGATE_FLOOR",
    "BYTE_LIMIT",
}


# ============================================================
# UTF-8 HELPERS
# ============================================================

def utf8(value):
    return value.encode("utf-8")


def compact(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":")
    )


def compact_bytes(value):
    return compact(value).encode("utf-8")


# ============================================================
# SAFE INTEGER
# ============================================================

def safe_int(value):
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value <= SAFE_INT_MAX
    )


# ============================================================
# TIMESTAMP
# ============================================================

TIME_RE = re.compile(
    r"^"
    r"\d{4}-\d{2}-\d{2}"
    r"T"
    r"\d{2}:\d{2}:\d{2}"
    r"(?:\.(\d{1,3}))?"
    r"(Z|[+-]\d{2}:\d{2})"
    r"$"
)


def parse_timestamp(value):

    if not isinstance(value, str):
        return None

    match = TIME_RE.fullmatch(value)

    if not match:
        return None

    fraction = match.group(1)
    offset = match.group(2)

    if offset == "Z":
        tz = timezone.utc

    else:
        hours = int(offset[1:3])
        minutes = int(offset[4:6])

        if minutes >= 60:
            return None

        if hours > 14:
            return None

        if hours == 14 and minutes != 0:
            return None

        total_minutes = hours * 60 + minutes

        if offset[0] == "-":
            total_minutes = -total_minutes

        tz = timezone(
            timedelta(minutes=total_minutes)
        )

    if fraction is None:
        microseconds = 0
    else:
        microseconds = int(
            fraction.ljust(3, "0")
        ) * 1000

    try:
        dt = datetime(
            int(value[0:4]),
            int(value[5:7]),
            int(value[8:10]),
            int(value[11:13]),
            int(value[14:16]),
            int(value[17:19]),
            microseconds,
            tzinfo=tz
        )
    except ValueError:
        return None

    return dt.astimezone(timezone.utc)


def timestamp_key(value):
    dt = parse_timestamp(value)

    if dt is None:
        return None

    return dt


# ============================================================
# JSON CANONICALIZATION
# ============================================================

def canonical_input(value):
    """
    Used only for comparing replayed selection requests.

    JSON itself is serialized deterministically.
    """

    return compact(value)


# ============================================================
# FEATURE VALIDATION
# ============================================================

def valid_feature_value(feature):

    if not isinstance(feature, dict):
        return False

    if "value" not in feature:
        return False

    if "availableAt" not in feature:
        return False

    if not isinstance(feature["value"], str):
        return False

    if not isinstance(feature["availableAt"], str):
        return False

    if parse_timestamp(feature["availableAt"]) is None:
        return False

    return True


# ============================================================
# ROW VALIDATION
# ============================================================

def validate_selection_row(row):

    if not isinstance(row, dict):
        return False

    required = {
        "id",
        "entity",
        "eventTime",
        "predictionTime",
        "version",
        "split",
        "features",
    }

    if set(row.keys()) != required:
        return False

    if not isinstance(row["id"], str):
        return False

    if not row["id"]:
        return False

    if not isinstance(row["entity"], str):
        return False

    if not row["entity"]:
        return False

    if parse_timestamp(row["eventTime"]) is None:
        return False

    if parse_timestamp(row["predictionTime"]) is None:
        return False

    if not safe_int(row["version"]):
        return False

    if row["split"] not in ("TRAIN", "EVAL"):
        return False

    if not isinstance(row["features"], dict):
        return False

    for name, feature in row["features"].items():

        if not isinstance(name, str):
            return False

        if not name:
            return False

        if not valid_feature_value(feature):
            return False

        available = parse_timestamp(
            feature["availableAt"]
        )

        prediction = parse_timestamp(
            row["predictionTime"]
        )

        if available > prediction:
            return False

    return True


# ============================================================
# ROW DEDUPLICATION
# ============================================================

def deduplicate_rows(rows):

    groups = {}

    for row in rows:

        event = timestamp_key(row["eventTime"])

        key = (
            row["entity"],
            event
        )

        groups.setdefault(key, []).append(row)

    winners = []

    for group in groups.values():

        max_version = max(
            row["version"]
            for row in group
        )

        candidates = [
            row
            for row in group
            if row["version"] == max_version
        ]

        winner = min(
            candidates,
            key=lambda row: utf8(row["id"])
        )

        winners.append(winner)

    return winners


# ============================================================
# FEATURE ELIGIBILITY
# ============================================================

def eligible_features(rows, forbidden):

    if not rows:
        return []

    common = set(rows[0]["features"].keys())

    for row in rows[1:]:
        common &= set(row["features"].keys())

    eligible = []

    for name in common:

        if name in forbidden:
            continue

        valid = True

        for row in rows:

            available = parse_timestamp(
                row["features"][name]["availableAt"]
            )

            prediction = parse_timestamp(
                row["predictionTime"]
            )

            if available > prediction:
                valid = False
                break

        if valid:
            eligible.append(name)

    eligible.sort(key=utf8)

    return eligible


# ============================================================
# TRIAL VALIDATION
# ============================================================

def validate_trial(trial):

    if not isinstance(trial, dict):
        return False

    required = {
        "trialId",
        "status",
        "evalMetric"
    }

    if set(trial.keys()) != required:
        return False

    if not safe_int(trial["trialId"]):
        return False

    if trial["status"] not in (
        "SUCCEEDED",
        "FAILED"
    ):
        return False

    metric = trial["evalMetric"]

    if not isinstance(metric, (int, float)):
        return False

    if isinstance(metric, bool):
        return False

    return True


# ============================================================
# SELECTION INPUT VALIDATION
# ============================================================

def validate_selection(body):

    if not isinstance(body, dict):
        return False

    required = {
        "phase",
        "runId",
        "forbiddenFeatures",
        "numTrialsLimit",
        "rows",
        "trials",
    }

    if set(body.keys()) != required:
        return False

    if body["phase"] != "select":
        return False

    run_id = body["runId"]

    if (
        not isinstance(run_id, str)
        or not run_id
        or len(run_id) > 128
    ):
        return False

    forbidden = body["forbiddenFeatures"]

    if not isinstance(forbidden, list):
        return False

    if len(set(forbidden)) != len(forbidden):
        return False

    for name in forbidden:
        if not isinstance(name, str):
            return False

    limit = body["numTrialsLimit"]

    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or limit <= 0
        or limit > SAFE_INT_MAX
    ):
        return False

    rows = body["rows"]

    if not isinstance(rows, list) or not rows:
        return False

    row_ids = []

    for row in rows:

        if not validate_selection_row(row):
            return False

        row_ids.append(row["id"])

    if len(set(row_ids)) != len(row_ids):
        return False

    trials = body["trials"]

    if not isinstance(trials, list):
        return False

    trial_ids = []

    for trial in trials:

        if not validate_trial(trial):
            return False

        trial_ids.append(
            trial["trialId"]
        )

    if len(set(trial_ids)) != len(trial_ids):
        return False

    return True


# ============================================================
# DATASET DIGEST
# ============================================================

def dataset_digest(
    train_ids,
    eval_ids,
    feature_names
):

    value = {
        "trainRowIds": train_ids,
        "evalRowIds": eval_ids,
        "featureNames": feature_names,
    }

    return hashlib.sha256(
        compact_bytes(value)
    ).hexdigest()


# ============================================================
# SELECT
# ============================================================

def perform_selection(body):

    reasons = []

    if not validate_selection(body):

        return {
            "runId": (
                body.get("runId")
                if isinstance(body, dict)
                and isinstance(body.get("runId"), str)
                else None
            ),
            "selectedTrialId": None,
            "trainRowIds": [],
            "evalRowIds": [],
            "featureNames": [],
            "datasetDigest": None,
            "reasonCodes": ["INVALID_INPUT"],
        }

    run_id = body["runId"]

    # --------------------------------------------------------
    # Trial limit
    # --------------------------------------------------------

    if len(body["trials"]) > body["numTrialsLimit"]:

        reasons.append(
            "TRIAL_LIMIT_EXCEEDED"
        )

    # --------------------------------------------------------
    # Rows
    # --------------------------------------------------------

    retained = deduplicate_rows(
        body["rows"]
    )

    train_rows = [
        row
        for row in retained
        if row["split"] == "TRAIN"
    ]

    eval_rows = [
        row
        for row in retained
        if row["split"] == "EVAL"
    ]

    train_rows.sort(
        key=lambda row: utf8(row["id"])
    )

    eval_rows.sort(
        key=lambda row: utf8(row["id"])
    )

    feature_names = eligible_features(
        retained,
        set(body["forbiddenFeatures"])
    )

    train_ids = [
        row["id"]
        for row in train_rows
    ]

    eval_ids = [
        row["id"]
        for row in eval_rows
    ]

    digest = dataset_digest(
        train_ids,
        eval_ids,
        feature_names
    )

    # --------------------------------------------------------
    # Trials
    # --------------------------------------------------------

    eligible_trials = []

    for trial in body["trials"]:

        if trial["status"] != "SUCCEEDED":
            continue

        metric = trial["evalMetric"]

        if not math.isfinite(float(metric)):
            continue

        eligible_trials.append(trial)

    if not eligible_trials:

        reasons.append(
            "NO_SUCCESSFUL_TRIAL"
        )

    selected_trial = None

    if not reasons:

        selected_trial = max(
            eligible_trials,
            key=lambda trial: (
                float(trial["evalMetric"]),
                -trial["trialId"]
            )
        )

    # --------------------------------------------------------
    # Any reason => null trial
    # --------------------------------------------------------

    if reasons:

        selected_id = None

        # Malformed selection => null digest.
        if "INVALID_INPUT" in reasons:
            digest = None

    else:
        selected_id = selected_trial["trialId"]

    reasons = sorted(
        set(reasons),
        key=utf8
    )

    return {
        "runId": run_id,
        "selectedTrialId": selected_id,
        "trainRowIds": train_ids,
        "evalRowIds": eval_ids,
        "featureNames": feature_names,
        "datasetDigest": digest,
        "reasonCodes": reasons,
    }


# ============================================================
# EVALUATION VALIDATION
# ============================================================

def validate_evaluation(body):

    if not isinstance(body, dict):
        return False

    required = {
        "phase",
        "runId",
        "selectedTrialId",
        "datasetDigest",
        "metricFloor",
        "requiredSlices",
        "rows",
        "bytesProcessed",
        "maxBytes",
    }

    if set(body.keys()) != required:
        return False

    if body["phase"] != "evaluate":
        return False

    if (
        not isinstance(body["runId"], str)
        or not body["runId"]
        or len(body["runId"]) > 128
    ):
        return False

    if not safe_int(body["selectedTrialId"]):
        return False

    digest = body["datasetDigest"]

    if (
        not isinstance(digest, str)
        or not re.fullmatch(
            r"[0-9a-f]{64}",
            digest
        )
    ):
        return False

    floor = body["metricFloor"]

    if (
        not isinstance(floor, (int, float))
        or isinstance(floor, bool)
        or not math.isfinite(float(floor))
        or not 0 <= float(floor) <= 1
    ):
        return False

    required_slices = body["requiredSlices"]

    if not isinstance(required_slices, dict):
        return False

    for name, value in required_slices.items():

        if (
            not isinstance(name, str)
            or not name
        ):
            return False

        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or not 0 <= float(value) <= 1
        ):
            return False

    if not isinstance(body["rows"], list):
        return False

    if not safe_int(body["bytesProcessed"]):
        return False

    if not safe_int(body["maxBytes"]):
        return False

    return True


# ============================================================
# TEST ROW
# ============================================================

def validate_test_row(row):

    if not isinstance(row, dict):
        return False

    required = {
        "label",
        "prediction",
        "slice"
    }

    if set(row.keys()) != required:
        return False

    if (
        row["label"] not in (0, 1)
        or row["prediction"] not in (0, 1)
    ):
        return False

    if not isinstance(row["label"], int):
        return False

    if not isinstance(row["prediction"], int):
        return False

    if (
        not isinstance(row["slice"], str)
        or not row["slice"]
    ):
        return False

    return True


# ============================================================
# EVALUATE
# ============================================================

def perform_evaluation(body):

    if not validate_evaluation(body):

        return {
            "runId": (
                body.get("runId")
                if isinstance(body, dict)
                and isinstance(body.get("runId"), str)
                else None
            ),
            "selectedTrialId": None,
            "datasetDigest": None,
            "testMetric": None,
            "criticalSlicePass": False,
            "decision": "reject",
            "bytesProcessed": (
                body.get("bytesProcessed")
                if isinstance(body, dict)
                and safe_int(body.get("bytesProcessed"))
                else 0
            ),
            "reasonCodes": [
                "INVALID_INPUT"
            ],
        }

    run_id = body["runId"]

    reasons = []

    stored = RUNS.get(run_id)

    # --------------------------------------------------------
    # Lineage
    # --------------------------------------------------------

    if (
        stored is None
        or not stored["success"]
        or stored["response"]["selectedTrialId"]
        != body["selectedTrialId"]
        or stored["response"]["datasetDigest"]
        != body["datasetDigest"]
    ):
        reasons.append(
            "INVALID_LINEAGE"
        )

    # --------------------------------------------------------
    # Test rows
    # --------------------------------------------------------

    rows = body["rows"]

    invalid_test_row = False

    for row in rows:

        if not validate_test_row(row):
            invalid_test_row = True
            break

    if invalid_test_row:
        reasons.append(
            "INVALID_TEST_ROW"
        )

    # --------------------------------------------------------
    # Metric
    # --------------------------------------------------------

    test_metric = None
    critical_slice_pass = False

    if rows and not invalid_test_row:

        correct = sum(
            1
            for row in rows
            if row["label"] == row["prediction"]
        )

        test_metric = round(
            correct / len(rows),
            12
        )

        # Aggregate gate
        if test_metric < body["metricFloor"]:
            reasons.append(
                "AGGREGATE_FLOOR"
            )

        # Required slices
        slice_metrics = {}

        for slice_name in body["requiredSlices"]:

            slice_rows = [
                row
                for row in rows
                if row["slice"] == slice_name
            ]

            if not slice_rows:

                reasons.append(
                    "MISSING_SLICE:" + slice_name
                )

                continue

            correct_slice = sum(
                1
                for row in slice_rows
                if row["label"] == row["prediction"]
            )

            metric = round(
                correct_slice / len(slice_rows),
                12
            )

            slice_metrics[slice_name] = metric

            if metric < body["requiredSlices"][slice_name]:

                reasons.append(
                    "SLICE_FLOOR:" + slice_name
                )

        # Critical slice pass means all required slices pass.
        missing_or_failed = any(
            code.startswith("MISSING_SLICE:")
            or code.startswith("SLICE_FLOOR:")
            for code in reasons
        )

        critical_slice_pass = not missing_or_failed

    # --------------------------------------------------------
    # Empty / invalid rows
    # --------------------------------------------------------

    if not rows or invalid_test_row:
        critical_slice_pass = False

    # --------------------------------------------------------
    # Byte gate
    # --------------------------------------------------------

    if body["bytesProcessed"] > body["maxBytes"]:

        reasons.append(
            "BYTE_LIMIT"
        )

    # --------------------------------------------------------
    # Decision
    # --------------------------------------------------------

    reasons = sorted(
        set(reasons),
        key=utf8
    )

    decision = (
        "admit"
        if not reasons
        else "reject"
    )

    return {
        "runId": run_id,
        "selectedTrialId": body["selectedTrialId"],
        "datasetDigest": body["datasetDigest"],
        "testMetric": test_metric,
        "criticalSlicePass": critical_slice_pass,
        "decision": decision,
        "bytesProcessed": body["bytesProcessed"],
        "reasonCodes": reasons,
    }


# ============================================================
# ENDPOINT
# ============================================================

@app.post("/bqml")
async def bqml(request: Request):

    content_type = (
        request.headers
        .get("content-type", "")
        .lower()
    )

    if not content_type.startswith(
        "application/json"
    ):
        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            }
        )

    try:
        body = await request.json()
    except Exception:

        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            }
        )

    if not isinstance(body, dict):

        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            }
        )

    phase = body.get("phase")

    # ========================================================
    # SELECT
    # ========================================================

    if phase == "select":

        run_id = body.get("runId")

        # Replay / conflict handling
        if isinstance(run_id, str) and run_id in RUNS:

            previous = RUNS[run_id]

            current_input = canonical_input(
                body
            )

            if (
                current_input
                != previous["input"]
            ):

                return JSONResponse(
                    status_code=409,
                    content={
                        "error":
                        "RUN_ID_CONFLICT"
                    }
                )

            return previous["response"]

        response = perform_selection(body)

        # Persist complete response.
        if isinstance(run_id, str):

            RUNS[run_id] = {
                "input": canonical_input(
                    body
                ),
                "response": response,
                "success": (
                    len(response["reasonCodes"]) == 0
                )
            }

        return response

    # ========================================================
    # EVALUATE
    # ========================================================

    if phase == "evaluate":

        return perform_evaluation(body)

    # ========================================================
    # UNKNOWN PHASE
    # ========================================================

    return JSONResponse(
        status_code=400,
        content={
            "error": "INVALID_INPUT"
        }
    )