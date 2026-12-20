"""Command line entry point: ``python -m vision_guard``."""

import argparse
import threading

from .backend import BackendClient
from .config import Camera, load_settings
from .pipeline import CameraPipeline, load_models


def main(argv=None):
    parser = argparse.ArgumentParser(description="Vision Guard PPE violation detection")
    parser.add_argument("--config", help="YAML settings file (see config/)")
    parser.add_argument("--source", help="webcam index or video file path; "
                                         "overrides the configured cameras")
    args = parser.parse_args(argv)

    try:
        settings = load_settings(args.config)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Error: {error}")
    if args.source is not None:
        settings.cameras = [Camera(settings.cameras[0].id, args.source, "Source")]

    backend = BackendClient(settings.api_url, settings.api_token)
    stop = threading.Event()
    try:
        camera = settings.cameras[0]
        pipeline = CameraPipeline(settings, camera, *load_models(settings), backend)
        pipeline.run(stop)
    except KeyboardInterrupt:
        print("Interrupted")
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Error: {error}")
    finally:
        stop.set()
        backend.close()



if __name__ == "__main__":
    main()
