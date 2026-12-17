"""Run the existing Roboflow workflow without embedding credentials in Git."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Local input image")
    parser.add_argument("--api-url", default=os.getenv("ROBOFLOW_API_URL", "http://localhost:9001"))
    parser.add_argument("--workspace", default=os.getenv("ROBOFLOW_WORKSPACE", "eyes-on-inanimate-objects"))
    parser.add_argument("--workflow", default=os.getenv(
        "ROBOFLOW_WORKFLOW",
        "x-arm-vision-1-rfdetr-seg-small-t1-vx-arm-vision-1-rfdetr-seg-small-t1-logic",
    ))
    args = parser.parse_args()
    key = os.getenv("ROBOFLOW_API_KEY")
    if not key:
        parser.error("Set ROBOFLOW_API_KEY in your environment; never commit it.")
    if not args.image.is_file():
        parser.error("Input image does not exist.")
    from inference_sdk import InferenceHTTPClient, InferenceConfiguration
    client = InferenceHTTPClient(
        api_url=args.api_url, api_key=key
    ).configure(InferenceConfiguration(api_key_transport="header"))
    result = client.run_workflow(
        workspace_name=args.workspace,
        workflow_id=args.workflow,
        images={"image": str(args.image)},
        use_cache=True,
    )
    print(result)


if __name__ == "__main__":
    main()
