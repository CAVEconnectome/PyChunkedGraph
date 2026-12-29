# pylint: disable=invalid-name, missing-docstring, unspecified-encoding

import os
import re
import json
import textwrap
import time
import traceback
from datetime import datetime, timezone

from google.api_core.exceptions import GoogleAPIError
from flask import current_app, g, jsonify, request

# `cloudvolume.compression` re-exports these functions; importing that package for
# them costs a worker's first request more than a second.
from cloudfiles import compression

from pychunkedgraph import get_logger
from pychunkedgraph.graph.exceptions import ClientError, LockingError, NoCut
from pychunkedgraph.logging.log_db import get_log_db

#: Beside `pychunkedgraph.app`, whose level a deployment sets: a refusal is told at any.
logger = get_logger("pychunkedgraph.requests")

USER_NOT_FOUND = "-1"

ENABLE_LOGS = os.environ.get("PCG_SERVER_ENABLE_LOGS", "") != ""
LOG_LEAVES_MANY = os.environ.get("PCG_SERVER_LOGS_LEAVES_MANY", "") != ""


def _log_request(response_time):
    try:
        current_app.user_id = g.auth_user["id"]
    except (AttributeError, KeyError):
        current_app.user_id = USER_NOT_FOUND

    if ENABLE_LOGS is False:
        return

    if LOG_LEAVES_MANY is False and "leaves_many" in request.path:
        return

    try:
        if current_app.table_id is not None:
            log_db = get_log_db(current_app.table_id)
            args = dict(request.args)  # request.args is ImmutableMultiDict
            args.pop("middle_auth_token", None)
            log_db.log_endpoint(
                path=request.path,
                endpoint=request.endpoint,
                args=json.dumps(args),
                user_id=current_app.user_id,
                operation_id=current_app.operation_id,
                request_ts=current_app.request_start_date,
                response_time=response_time,
            )
    except GoogleAPIError as e:
        current_app.logger.error(f"LogDB entry not successful: GoogleAPIError {e}")


def before_request():
    current_app.request_start_time = time.time()
    current_app.request_start_date = datetime.now(timezone.utc)
    try:
        current_app.user_id = g.auth_user["id"]
    except (AttributeError, KeyError):
        current_app.user_id = USER_NOT_FOUND
    current_app.table_id = None
    current_app.operation_id = None
    current_app.request_type = None
    content_encoding = request.headers.get("Content-Encoding", "")
    if "gzip" in content_encoding.lower():
        request.data = compression.decompress(request.data, "gzip")


def after_request(response):
    response_time = (time.time() - current_app.request_start_time) * 1000
    accept_encoding = request.headers.get("Accept-Encoding", "")

    _log_request(response_time)

    if "gzip" not in accept_encoding.lower():
        return response

    response.direct_passthrough = False
    if (
        response.status_code < 200
        or response.status_code >= 300
        or "Content-Encoding" in response.headers
    ):
        return response

    # Level 1: at the default 9, gzip took 0.4 s of a 0.5 s million-id answer,
    # for 9% fewer bytes.
    response.data = compression.gzip_compress(response.data, compresslevel=1)
    response.headers["Content-Encoding"] = "gzip"
    response.vary.add("Accept-Encoding")
    response.headers["Content-Length"] = len(response.data)
    return response


def unhandled_exception(e):
    status_code = 500
    response_time = (time.time() - current_app.request_start_time) * 1000
    user_ip = str(request.remote_addr)
    tb = traceback.format_exception(e)

    _log_request(response_time)

    current_app.logger.error(
        {
            "message": str(e),
            "user_id": user_ip,
            "user_ip": user_ip,
            "request_time": current_app.request_start_date,
            "request_url": request.url,
            "request_data": request.data,
            "response_time": response_time,
            "response_code": status_code,
            "traceback": tb,
        }
    )

    resp = {
        "timestamp": current_app.request_start_date,
        "duration": response_time,
        "code": status_code,
        "message": str(e),
        "traceback": tb,
    }

    return jsonify(resp), status_code


def _log_refused(e, response_time):
    """One short line for a request refused for what it asks, a split whose points give no
    cut among them, or for another edit that holds its object: its table, its ID, what was
    asked, why in one sentence, who asked, and its time. The answer tells all of why, and
    the ID's row in the operation log the points; without such a row the line does."""
    user_id = g.get("auth_user", {}).get("id", USER_NOT_FOUND)
    table = (request.view_args or {}).get("table_id")
    asked = request.path.partition(f"/{table}/")[2] or request.path
    operation_id = getattr(e.__context__, "operation_id", None)
    named = " ".join(str(one) for one in (table, operation_id, asked) if one)
    points = "" if operation_id else request.data.decode(errors="replace")
    points = " ".join(points.split())
    # A merge's or a split's are here alone, so whole; others ask of up to a million IDs.
    if not re.match(r"(graph/)?(merge|split)", asked):
        points = points[:300]
    points = f" | {points}" if points else ""
    # A message can open with the code it is from, and end with every ID it is about.
    said = re.sub(r"^\[[^]]*\] ", "", " ".join(str(e.message).split()))
    said = textwrap.shorten(
        said.partition(". ")[0].rstrip("."), 120, placeholder=" ..."
    )
    took = f"{response_time / 1000:.2f}s"
    logger.note(f"{named}: {said} | user {user_id}{points} {took}")


def api_exception(e):
    response_time = (time.time() - current_app.request_start_time) * 1000
    _log_request(response_time)

    if isinstance(e, ClientError) or isinstance(e.__context__, (LockingError, NoCut)):
        _log_refused(e, response_time)
    else:
        user_ip = str(request.remote_addr)
        current_app.logger.error(
            {
                "message": str(e),
                "user_id": user_ip,
                "user_ip": user_ip,
                "request_time": current_app.request_start_date,
                "request_url": request.url,
                "request_data": request.data,
                "response_time": response_time,
                "response_code": e.status_code.value,
                "traceback": traceback.format_exception(e),
            }
        )

    resp = {
        "timestamp": current_app.request_start_date,
        "duration": response_time,
        "code": e.status_code.value,
        "message": str(e),
    }
    return jsonify(resp), e.status_code.value
