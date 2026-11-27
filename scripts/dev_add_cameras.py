"""Register a laptop webcam and/or a phone IP camera in one command.

Examples
--------
    python scripts/dev_add_cameras.py
    python scripts/dev_add_cameras.py --phone-ip 192.168.1.70
    python scripts/dev_add_cameras.py --phone-ip 192.168.1.70 --phone-brand DROIDCAM
    python scripts/dev_add_cameras.py --phone-url http://192.168.1.70:8080/video
    python scripts/dev_add_cameras.py --api-key dev-secret --no-webcam

The API server must already be running (uvicorn app.main:app --reload).
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

import httpx


def _headers(api_key: str) -> dict[str, str]:
    return {"X-API-Key": api_key} if api_key else {}


def _request(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    json: dict[str, Any] | None = None,
) -> httpx.Response:
    try:
        return client.request(method, url, headers=headers, json=json)
    except httpx.HTTPError as exc:
        print(f"[ERROR] Cannot reach {url}: {exc}")
        sys.exit(2)


def _existing_keys(client: httpx.Client, base_url: str, headers: dict[str, str]) -> set[tuple]:
    response = _request(client, "GET", f"{base_url}/api/cameras", headers=headers)
    if response.status_code == 401:
        print("[ERROR] Unauthorized. Pass --api-key or leave API_KEY empty on the server.")
        sys.exit(2)
    response.raise_for_status()
    keys = set()
    for camera in response.json()["items"]:
        keys.add((camera["brand"], camera.get("ip_address"), camera.get("device_index")))
    return keys


def _add_camera(
    client: httpx.Client,
    base_url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    *,
    skip_test: bool,
    existing: set[tuple],
) -> None:
    key = (payload["brand"], payload.get("ip_address"), payload.get("device_index"))
    if key in existing:
        print(f"[SKIP] {payload['location_name']} is already registered.")
        return

    if not skip_test:
        test_payload = {
            "brand": payload["brand"],
            "ip_address": payload.get("ip_address"),
            "port": payload.get("port"),
            "username": payload.get("username"),
            "password": payload.get("password"),
            "custom_rtsp_url": payload.get("custom_rtsp_url"),
            "device_index": payload.get("device_index"),
            "timeout_seconds": 8,
        }
        test = _request(
            client,
            "POST",
            f"{base_url}/api/cameras/test-connection",
            headers=headers,
            json=test_payload,
        )
        if test.status_code != 200:
            print(f"[WARN] Connection test failed for {payload['location_name']}: {test.text}")
        else:
            body = test.json()
            status = "OK" if body["success"] else "FAILED"
            print(f"[TEST] {payload['location_name']}: {status} - {body['message']}")
            if not body["success"]:
                print("       Saving the camera anyway; the worker will auto-reconnect.")

    response = _request(
        client,
        "POST",
        f"{base_url}/api/cameras",
        headers=headers,
        json=payload,
    )
    if response.status_code == 201:
        camera = response.json()
        print(
            f"[ADDED] #{camera['id']} {camera['location_name']} "
            f"({camera['brand']}) -> {camera['status']}"
        )
    else:
        print(f"[ERROR] Could not add {payload['location_name']}: {response.text}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key", default=os.environ.get("API_KEY", ""))
    parser.add_argument("--webcam", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--webcam-index", type=int, default=0)
    parser.add_argument("--webcam-location", default="Laptop Camera")
    parser.add_argument("--phone-ip", help="Phone IP address, e.g. 192.168.1.70")
    parser.add_argument(
        "--phone-brand",
        choices=["IP_WEBCAM", "DROIDCAM", "CUSTOM"],
        default="IP_WEBCAM",
    )
    parser.add_argument("--phone-port", type=int, default=None)
    parser.add_argument("--phone-url", help="Full URL, e.g. http://192.168.1.70:8080/video")
    parser.add_argument("--phone-location", default="Mobile IP Camera")
    parser.add_argument("--skip-test", action="store_true", help="Skip the connection probe")
    args = parser.parse_args()

    if not args.webcam and not args.phone_ip and not args.phone_url:
        parser.error("Enable --webcam or provide --phone-ip / --phone-url")

    headers = _headers(args.api_key)
    with httpx.Client(timeout=30.0) as client:
        existing = _existing_keys(client, args.base_url, headers)

        if args.webcam:
            _add_camera(
                client,
                args.base_url,
                headers,
                {
                    "location_name": args.webcam_location,
                    "brand": "WEBCAM",
                    "source_type": "webcam",
                    "device_index": args.webcam_index,
                    "is_active": True,
                },
                skip_test=args.skip_test,
                existing=existing,
            )

        if args.phone_url:
            _add_camera(
                client,
                args.base_url,
                headers,
                {
                    "location_name": args.phone_location,
                    "brand": "CUSTOM",
                    "custom_rtsp_url": args.phone_url,
                    "is_active": True,
                },
                skip_test=args.skip_test,
                existing=existing,
            )
        elif args.phone_ip:
            brand = "CUSTOM" if args.phone_brand == "CUSTOM" else args.phone_brand
            if brand == "CUSTOM":
                parser.error("--phone-brand CUSTOM requires --phone-url")
            _add_camera(
                client,
                args.base_url,
                headers,
                {
                    "location_name": args.phone_location,
                    "brand": brand,
                    "ip_address": args.phone_ip,
                    "port": args.phone_port,
                    "is_active": True,
                },
                skip_test=args.skip_test,
                existing=existing,
            )

    print("\nOpen http://127.0.0.1:8000/docs to manage cameras and users.")


if __name__ == "__main__":
    main()
