import sys

from werkzeug.serving import WSGIRequestHandler
from pychunkedgraph.app import create_app, load_ahead

application = create_app()

# uWSGI's module is there in its own processes alone. A command of `flask` loads this file
# too, and needs none of it at once.
if "uwsgi" in sys.modules:
    load_ahead()

if __name__ == "__main__":

    WSGIRequestHandler.protocol_version = "HTTP/1.1"

    application.run(
        host="0.0.0.0", port=80, debug=False, threaded=True, ssl_context="adhoc"
    )
