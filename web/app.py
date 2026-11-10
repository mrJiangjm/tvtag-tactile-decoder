"""Local Flask service for generating and downloading two-part tactile tags."""

import argparse
import re
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from uuid import uuid4

import yaml
from flask import Flask, abort, jsonify, render_template, request, send_from_directory, url_for

from .generator import Parameters, generate

DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")
FILES = {
    "white.stl",
    "black.stl",
    "marker.png",
    "preview.png",
    "pattern.png",
    "metadata.json",
    "decoder_config.yaml",
    "tag.zip",
}
JOB_PATTERN = re.compile(r"^[0-9a-f]{32}$")


def load_settings(path):
    path = Path(path).expanduser().resolve()
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or set(data) - {"server", "defaults"}:
        raise ValueError("Web configuration must contain server and defaults mappings")
    server = data.get("server", {})
    if not isinstance(server, dict) or set(server) - {
        "host",
        "port",
        "output_dir",
        "retention_hours",
    }:
        raise ValueError("Unknown Web server settings")
    settings = {"host": "127.0.0.1", "port": 5001, "output_dir": "generated", "retention_hours": 24}
    settings.update(server)
    if not isinstance(settings["host"], str) or not settings["host"].strip():
        raise ValueError("Server host must be a nonempty string")
    if type(settings["port"]) is not int or not 1 <= settings["port"] <= 65535:
        raise ValueError("Server port must be an integer from 1 to 65535")
    if (
        type(settings["retention_hours"]) not in (int, float)
        or not 0 < settings["retention_hours"] <= 720
    ):
        raise ValueError("Retention must be greater than 0 and no more than 720 hours")
    if not isinstance(settings["output_dir"], str) or not settings["output_dir"].strip():
        raise ValueError("Output directory must be a nonempty path")
    directory = Path(settings["output_dir"]).expanduser()
    settings["output_dir"] = directory if directory.is_absolute() else path.parent / directory
    return settings, Parameters.parse(data.get("defaults", {}))


def create_app(config_path=DEFAULT_CONFIG, output_dir=None):
    server, defaults = load_settings(config_path)
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
    directory = Path(output_dir) if output_dir is not None else server["output_dir"]
    app.config.update(GENERATOR_OUTPUT=directory, GENERATOR_SERVER=server)
    generation_lock = Lock()

    @app.get("/")
    def index():
        return render_template("index.html", defaults=asdict(defaults))

    @app.post("/generate")
    def create_tag():
        try:
            data = request.get_json(silent=True)
            if not isinstance(data, dict):
                raise ValueError("Send parameters as a JSON object")
            parameters = Parameters.parse({**asdict(defaults), **data})
        except ValueError as exc:
            return jsonify(success=False, error=str(exc)), 400
        if not generation_lock.acquire(blocking=False):
            return jsonify(
                success=False, error="A tag is already being generated. Please try again shortly."
            ), 409
        job = None
        try:
            directory.mkdir(parents=True, exist_ok=True)
            cutoff = time.time() - server["retention_hours"] * 3600
            for previous in directory.iterdir():
                if (
                    previous.is_dir()
                    and JOB_PATTERN.fullmatch(previous.name)
                    and (previous / "tag.zip").is_file()
                    and previous.stat().st_mtime < cutoff
                ):
                    shutil.rmtree(previous)
            job_id = uuid4().hex
            job = directory / job_id
            job.mkdir()
            metadata = generate(parameters, job)
            downloads = {
                name: url_for("download", job_id=job_id, filename=name) for name in sorted(FILES)
            }
            return jsonify(
                success=True,
                files=downloads,
                preview=downloads["preview.png"] + "?view=1",
                summary={
                    "encoding": parameters.encoding,
                    "dots": metadata["dot_count"],
                    "window_size": metadata["window_size"],
                    "plate_mm": metadata["plate_width_mm"],
                    "grid_mm": parameters.grid_size,
                    "geometry": metadata["geometry"],
                },
            )
        except ValueError as exc:
            if job is not None:
                shutil.rmtree(job, ignore_errors=True)
            return jsonify(success=False, error=str(exc)), 400
        except Exception:
            if job is not None:
                shutil.rmtree(job, ignore_errors=True)
            app.logger.exception("Tag generation failed")
            return jsonify(
                success=False, error="Generation failed. See the server log for details."
            ), 500
        finally:
            generation_lock.release()

    @app.get("/download/<job_id>/<filename>")
    def download(job_id, filename):
        if not JOB_PATTERN.fullmatch(job_id) or filename not in FILES:
            abort(404)
        inline = filename.endswith(".png") and request.args.get("view") == "1"
        return send_from_directory(directory / job_id, filename, as_attachment=not inline)

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(success=False, error="Request is too large"), 413

    return app


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate matching tactile tags and printable STL parts"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--host", help="Override the configured bind address")
    parser.add_argument("--port", type=int, help="Override the configured port")
    args = parser.parse_args(argv)
    try:
        app = create_app(args.config)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    server = app.config["GENERATOR_SERVER"]
    port = args.port if args.port is not None else server["port"]
    if not 1 <= port <= 65535:
        parser.error("port must be from 1 to 65535")
    app.run(host=args.host or server["host"], port=port, debug=False, threaded=True)
    return 0
